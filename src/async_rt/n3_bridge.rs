//! M12-3 (#103): Main `!N3` Frontend Bridge for Zero-`Pin` `async fn` / `await` / LIFO `defer`
//! and `block_on(...)`.
//!
//! Integrates [`super::coro`] directly into [`crate::sys::frontend::n3::lower_n3_to_n2_with_map`]
//! so any `.noe` `!N3` file can freely combine:
//! - Synchronous `fn`s (including full `!N3` syntax and LIFO block-scoped `defer { ... }`)
//! - Zero-`Pin` `async fn`s (calling sibling sync `fn`s, awaiting sibling sync/async `fn`s or
//!   scalar expressions across sequential/branched/looped suspension points, with LIFO `defer`)
//! - `block_on(async_fn(args...))` from synchronous `fn`s
//! - Standalone `async fn main() -> i64`, generating both `poll_main` and a self-contained
//!   pure-`!N2` `fn main -> i64` state-machine driver (`own_alloc` / `own_mut` / `while_lt` /
//!   `own_free`) that passes Octagon verification (0 `unsafe`, 0 `trusted`) and runs natively via
//!   `noesis check`, `noesis run --jit`, and `noesis build --backend llvm --crate-type bin`.

use std::collections::{HashMap, HashSet};

use crate::async_rt::coro::{
    lower_async_fn_in_module, CalleeKind, CoroFrameLayout, LoweredAsyncFnFragment,
};
use crate::sys::frontend::n3::{lower_n3_sync_bridge, N3LowerOutput};
use crate::sys::frontend::{FrontendError, FrontendErrorKind};

// =============================================================================
// Public API
// =============================================================================

/// Returns `true` if `!N3` source `src` uses any `async fn`, `await`, `defer`, or `block_on(...)`
/// syntax outside of comments, string literals, and char literals.
pub fn has_async_or_defer_syntax(src: &str) -> bool {
    let toks = scan_tokens(src);
    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i].kind {
            ScanKind::Ident(id) if id == "defer" || id == "await" => return true,
            ScanKind::Ident(id) if id == "async" => {
                let mut j = i + 1;
                while j < toks.len() && matches!(toks[j].kind, ScanKind::Nl) {
                    j += 1;
                }
                if matches!(toks.get(j).map(|t| &t.kind), Some(ScanKind::Ident(next)) if next == "fn")
                {
                    return true;
                }
            }
            ScanKind::Ident(id) if id == "block_on" => {
                let mut j = i + 1;
                while j < toks.len() && matches!(toks[j].kind, ScanKind::Nl) {
                    j += 1;
                }
                if matches!(toks.get(j).map(|t| &t.kind), Some(ScanKind::Punct('('))) {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Lowers a `!N3` module containing `async fn`, `await`, `defer`, and/or `block_on(...)` into
/// canonical `!N2` IR with a 1:1 `!N2 line -> !N3 line` source map.
pub fn lower_n3_with_async_and_defer(src: &str) -> Result<N3LowerOutput, FrontendError> {
    lower_with_container_writes(src, &HashSet::new())
}

/// Carry diagnostic provenance from the original RAII pass into the ordinary
/// sync composite checker. Coroutine-specific lowering remains unchanged.
pub(crate) fn lower_with_container_writes(
    src: &str,
    container_writes: &HashSet<&'static str>,
) -> Result<N3LowerOutput, FrontendError> {
    let parsed = parse_top_level(src)?;

    // Collect sibling function signatures for cross-calling between sync and async functions.
    let mut callees: HashMap<String, CalleeKind> = HashMap::new();
    let mut async_names: HashSet<String> = HashSet::new();
    let mut seen_names: HashSet<String> = HashSet::new();

    for item in &parsed.items {
        match item {
            TopItem::SyncFn(f) => {
                if !seen_names.insert(f.name.clone()) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        f.start_line,
                        format!("duplicate function `{}` in !N3 module", f.name),
                    ));
                }
                callees.insert(
                    f.name.clone(),
                    CalleeKind::Sync {
                        params: f.params.iter().map(|(_, t)| t.clone()).collect(),
                        ret_ty: f.ret_ty.clone(),
                    },
                );
            }
            TopItem::AsyncFn(af) => {
                if !seen_names.insert(af.name.clone()) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        af.start_line,
                        format!("duplicate function `{}` in !N3 module", af.name),
                    ));
                }
                async_names.insert(af.name.clone());
                callees.insert(
                    af.name.clone(),
                    CalleeKind::Async {
                        driver_name: format!("__noesis_block_on_{}", af.name),
                        param_count: af.params.len(),
                    },
                );
            }
            TopItem::ExternFn(ef) => {
                if !seen_names.insert(ef.name.clone()) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        ef.start_line,
                        format!("duplicate extern function `{}` in !N3 module", ef.name),
                    ));
                }
                callees.insert(
                    ef.name.clone(),
                    CalleeKind::Sync {
                        params: ef.params.iter().map(|(_, t)| t.clone()).collect(),
                        ret_ty: ef.ret_ty.clone(),
                    },
                );
            }
            TopItem::Other(_) => {}
        }
    }

    // 1. Lower every `async fn` into its zero-Pin `poll_<name>` state machine + driver metadata.
    let mut lowered_asyncs: Vec<(&RawAsyncFn, LoweredAsyncFnFragment)> = Vec::new();
    for item in &parsed.items {
        if let TopItem::AsyncFn(af) = item {
            let frag = lower_async_fn_in_module(&af.raw_src, &callees).map_err(|e| {
                FrontendError::at_line(FrontendErrorKind::ParseError, af.start_line, e.message)
            })?;
            lowered_asyncs.push((af, frag));
        }
    }

    // 2. Build a pure-sync `!N3` module (with `defer` desugared and `block_on(...)` rewritten)
    //    plus tiny signature stubs for async drivers/pollers so `n3.rs` infers exact types.
    let mut sync_src_lines: Vec<String> = Vec::new();
    let mut sync_orig_lines: Vec<usize> = Vec::new();

    sync_src_lines.push("!N3".to_string());
    sync_orig_lines.push(parsed.header_line);

    for u in &parsed.uses {
        for raw_line in u.raw_src.lines() {
            sync_src_lines.push(raw_line.to_string());
            sync_orig_lines.push(u.start_line);
        }
    }

    let mut has_sync_items = false;
    for item in &parsed.items {
        match item {
            TopItem::ExternFn(ef) => {
                has_sync_items = true;
                for (off, raw_line) in ef.raw_src.lines().enumerate() {
                    sync_src_lines.push(raw_line.to_string());
                    sync_orig_lines.push(ef.start_line + off);
                }
            }
            TopItem::Other(o) => {
                has_sync_items = true;
                for (off, raw_line) in o.raw_src.lines().enumerate() {
                    sync_src_lines.push(raw_line.to_string());
                    sync_orig_lines.push(o.start_line + off);
                }
            }
            TopItem::SyncFn(sf) => {
                has_sync_items = true;
                let rewritten = rewrite_sync_fn(sf, &async_names)?;
                for (line_txt, orig_line) in rewritten {
                    sync_src_lines.push(line_txt);
                    sync_orig_lines.push(orig_line);
                }
            }
            TopItem::AsyncFn(_) => {}
        }
    }

    let mut stub_names: HashSet<String> = HashSet::new();
    if has_sync_items {
        for (af, frag) in &lowered_asyncs {
            let driver_name = format!("__noesis_block_on_{}", af.name);
            let params_str = af
                .params
                .iter()
                .map(|(n, t)| format!("{n}: {t}"))
                .collect::<Vec<_>>()
                .join(", ");
            sync_src_lines.push(format!("fn {driver_name}({params_str}) -> i64 {{ ret 0 }}"));
            sync_orig_lines.push(af.start_line);
            stub_names.insert(driver_name);

            sync_src_lines.push(format!(
                "fn {}(frame: mut<i64>, resume_val: i64, out_status: mut<i64>) -> i64 {{ ret 0 }}",
                frag.poll_fn_name
            ));
            sync_orig_lines.push(af.start_line);
            stub_names.insert(frag.poll_fn_name.clone());
        }
    }

    // Lower sync portion through the standard `!N3` frontend (guaranteed free of async/defer).
    let mut use_n2_lines: Vec<(String, usize)> = Vec::new();
    let mut sync_n2_fns: Vec<(String, Vec<(String, usize)>)> = Vec::new();

    if has_sync_items || !parsed.uses.is_empty() {
        let mut sync_src = sync_src_lines.join("\n");
        sync_src.push('\n');
        if has_async_or_defer_syntax(&sync_src) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                parsed.header_line,
                "unexpected `async`/`await`/`defer`/`block_on` remained after sync !N3 desugaring",
            ));
        }
        let lowered_sync =
            lower_n3_sync_bridge(&sync_src, container_writes).map_err(|mut err| {
                if let Some(l) = err.line {
                    if l >= 1 && l <= sync_orig_lines.len() {
                        err.line = Some(sync_orig_lines[l - 1]);
                    }
                }
                err
            })?;
        let mapped_lines: Vec<(String, usize)> = lowered_sync
            .n2_source
            .lines()
            .zip(lowered_sync.line_map.iter())
            .map(|(txt, &sync_l)| {
                let orig = if sync_l >= 1 && sync_l <= sync_orig_lines.len() {
                    sync_orig_lines[sync_l - 1]
                } else {
                    parsed.header_line
                };
                (txt.to_string(), orig)
            })
            .collect();

        let (u_lines, fn_blocks) = split_n2_module_blocks(&mapped_lines, &stub_names);
        use_n2_lines = u_lines;
        sync_n2_fns = fn_blocks;
    }

    // 3. Emit `poll_<name>`, `__noesis_block_on_<name>`, and (if `async fn main`) `fn main`.
    let mut async_main_block: Option<Vec<(String, usize)>> = None;
    let mut async_n2_fns: Vec<Vec<(String, usize)>> = Vec::new();

    for (af, frag) in &lowered_asyncs {
        let poll_block: Vec<(String, usize)> = frag
            .poll_n2_body
            .lines()
            .map(|l| (l.to_string(), af.start_line))
            .collect();
        async_n2_fns.push(poll_block);

        let driver_name = format!("__noesis_block_on_{}", af.name);
        let driver_code = emit_async_driver_n2(
            &driver_name,
            false,
            &frag.poll_fn_name,
            &af.params,
            &frag.layout,
        )?;
        async_n2_fns.push(
            driver_code
                .lines()
                .map(|l| (l.to_string(), af.start_line))
                .collect(),
        );

        if af.name == "main" {
            if !af.params.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    af.start_line,
                    "`async fn main` must take 0 parameters",
                ));
            }
            let main_code =
                emit_async_driver_n2("main", af.pub_vis, &frag.poll_fn_name, &[], &frag.layout)?;
            async_main_block = Some(
                main_code
                    .lines()
                    .map(|l| (l.to_string(), af.start_line))
                    .collect(),
            );
        }
    }

    // 4. Assemble final `!N2` module with 1:1 `line_map`.
    //    Place `main` first when present so `noesis run <file> --jit` picks `main` as entry!
    let mut out_lines: Vec<String> = Vec::new();
    let mut line_map: Vec<usize> = Vec::new();

    out_lines.push("!N2".to_string());
    line_map.push(parsed.header_line);

    for (l, orig) in use_n2_lines {
        out_lines.push(l);
        line_map.push(orig);
    }

    if let Some(main_blk) = async_main_block {
        for (l, orig) in main_blk {
            out_lines.push(l);
            line_map.push(orig);
        }
    } else if let Some(pos) = sync_n2_fns.iter().position(|(name, _)| name == "main") {
        let (_, main_blk) = sync_n2_fns.remove(pos);
        for (l, orig) in main_blk {
            out_lines.push(l);
            line_map.push(orig);
        }
    }

    for (_, blk) in sync_n2_fns {
        for (l, orig) in blk {
            out_lines.push(l);
            line_map.push(orig);
        }
    }

    for blk in async_n2_fns {
        for (l, orig) in blk {
            out_lines.push(l);
            line_map.push(orig);
        }
    }

    let mut n2_source = out_lines.join("\n");
    n2_source.push('\n');
    debug_assert_eq!(n2_source.lines().count(), line_map.len());
    Ok(N3LowerOutput {
        n2_source,
        line_map,
    })
}

// =============================================================================
// Pure-`!N2` State-Machine Driver Emitter (`fn main` & `__noesis_block_on_<f>`)
// =============================================================================

fn emit_async_driver_n2(
    driver_name: &str,
    pub_vis: bool,
    poll_fn_name: &str,
    params: &[(String, String)],
    layout: &CoroFrameLayout,
) -> Result<String, FrontendError> {
    let mut out = String::new();
    let vis = if pub_vis { "pub " } else { "" };

    let mut header = format!("{vis}fn {driver_name}");
    for (idx, (_, ty)) in params.iter().enumerate() {
        header.push_str(&format!(" %{idx}:{ty}"));
    }
    header.push_str(" -> i64\n");
    out.push_str(&header);

    let mut next_reg = params.len() as u32;
    let mut fresh = || {
        let r = next_reg;
        next_reg += 1;
        r
    };

    let r_frame_own = fresh();
    let r_frame_mut = fresh();
    out.push_str(&format!(
        "  own_alloc %{r_frame_own}:own<i64> {}\n",
        layout.total_slots
    ));
    out.push_str(&format!(
        "  own_mut %{r_frame_mut}:mut<i64> %{r_frame_own}\n"
    ));

    // Build slot -> param index lookup so every frame slot is explicitly initialized (0 UB).
    let mut slot_param: HashMap<usize, usize> = HashMap::new();
    for (param_idx, (_, slot)) in layout.param_slots.iter().enumerate() {
        slot_param.insert(*slot, param_idx);
    }
    for slot in 0..layout.total_slots {
        if let Some(&param_idx) = slot_param.get(&slot) {
            let pty = params
                .get(param_idx)
                .map(|(_, t)| t.as_str())
                .unwrap_or("i64");
            match pty {
                "i64" => {
                    out.push_str(&format!("  st %{r_frame_mut} {slot} %{param_idx}\n"));
                }
                "bool" => {
                    let r_cast = fresh();
                    out.push_str(&format!("  %{r_cast}:i64 = sel %{param_idx} 1 0\n"));
                    out.push_str(&format!("  st %{r_frame_mut} {slot} %{r_cast}\n"));
                }
                "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "u64" | "usize" => {
                    let r_cast = fresh();
                    out.push_str(&format!("  %{r_cast}:i64 = cast i64 %{param_idx}\n"));
                    out.push_str(&format!("  st %{r_frame_mut} {slot} %{r_cast}\n"));
                }
                other => {
                    return Err(FrontendError::new(
                        FrontendErrorKind::ParseError,
                        format!(
                            "async fn `{driver_name}` parameter type `{other}` is not a supported scalar type"
                        ),
                    ));
                }
            }
        } else {
            out.push_str(&format!("  st %{r_frame_mut} {slot} 0\n"));
        }
    }

    let r_status_own = fresh();
    let r_status_mut = fresh();
    out.push_str(&format!("  own_alloc %{r_status_own}:own<i64> 2\n"));
    out.push_str(&format!(
        "  own_mut %{r_status_mut}:mut<i64> %{r_status_own}\n"
    ));
    out.push_str(&format!("  st %{r_status_mut} 0 0\n"));
    out.push_str(&format!("  st %{r_status_mut} 1 0\n"));

    let r_resume = fresh();
    let r_ret = fresh();
    let r_step = fresh();
    out.push_str(&format!("  var %{r_resume}:i64 = 0\n"));
    out.push_str(&format!("  var %{r_ret}:i64 = 0\n"));
    out.push_str(&format!("  var %{r_step}:usize = 0\n"));

    out.push_str(&format!("  while_lt %{r_step} 1000000\n"));
    let r_next_step = fresh();
    let r_polled = fresh();
    let r_st0 = fresh();
    let r_pending = fresh();
    let r_next_resume = fresh();
    out.push_str(&format!("    %{r_next_step}:usize = add %{r_step} 1\n"));
    out.push_str(&format!("    set %{r_step} = %{r_next_step}\n"));
    out.push_str(&format!(
        "    %{r_polled}:i64 = call {poll_fn_name} %{r_frame_mut} %{r_resume} %{r_status_mut}\n"
    ));
    out.push_str(&format!("    %{r_st0}:i64 = ld %{r_status_mut} 0\n"));
    out.push_str(&format!("    %{r_pending}:bool = eq %{r_st0} 0\n"));
    out.push_str(&format!("    if_cond %{r_pending}\n"));
    out.push_str(&format!(
        "      %{r_next_resume}:i64 = ld %{r_status_mut} 1\n"
    ));
    out.push_str(&format!("      set %{r_resume} = %{r_next_resume}\n"));
    out.push_str("    else_br\n");
    out.push_str(&format!("      set %{r_ret} = %{r_polled}\n"));
    out.push_str("      break_loop\n");
    out.push_str("    end\n");
    out.push_str("  end\n");

    out.push_str(&format!("  own_free %{r_status_own}\n"));
    out.push_str(&format!("  own_free %{r_frame_own}\n"));
    out.push_str(&format!("  ret %{r_ret}\n"));
    out.push_str("end\n");

    Ok(out)
}

// =============================================================================
// Span-Preserving Lightweight Lexer for `!N3`
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum ScanKind {
    Ident(String),
    Punct(char),
    Other,
    Nl,
}

#[derive(Debug, Clone)]
struct ScanTok {
    kind: ScanKind,
    start: usize,
    end: usize,
    line: usize,
}

fn scan_tokens(src: &str) -> Vec<ScanTok> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                out.push(ScanTok {
                    kind: ScanKind::Nl,
                    start: i,
                    end: i + 1,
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
                while i + 1 < bytes.len() {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
            }
            b'"' => {
                let start = i;
                let start_line = line;
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
                out.push(ScanTok {
                    kind: ScanKind::Other,
                    start,
                    end: i,
                    line: start_line,
                });
            }
            b'\'' => {
                let start = i;
                let start_line = line;
                i += 1;
                if i < bytes.len() && bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if i < bytes.len() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'\'' {
                    i += 1;
                }
                out.push(ScanTok {
                    kind: ScanKind::Other,
                    start,
                    end: i,
                    line: start_line,
                });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(ScanTok {
                    kind: ScanKind::Ident(src[start..i].to_string()),
                    start,
                    end: i,
                    line,
                });
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0'
                    && i + 1 < bytes.len()
                    && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
                {
                    i += 2;
                    while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                        i += 1;
                    }
                } else {
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
                out.push(ScanTok {
                    kind: ScanKind::Other,
                    start,
                    end: i,
                    line,
                });
            }
            b'(' | b')' | b'{' | b'}' | b'[' | b']' | b',' | b':' | b';' | b'!' | b'<' | b'>' => {
                out.push(ScanTok {
                    kind: ScanKind::Punct(b as char),
                    start: i,
                    end: i + 1,
                    line,
                });
                i += 1;
            }
            _ => {
                let start = i;
                let ch = src[i..].chars().next().unwrap();
                i += ch.len_utf8();
                out.push(ScanTok {
                    kind: ScanKind::Other,
                    start,
                    end: i,
                    line,
                });
            }
        }
    }
    out
}

// =============================================================================
// Top-Level `!N3` Module Splitter
// =============================================================================

struct ParsedTopLevel {
    header_line: usize,
    uses: Vec<RawItem>,
    items: Vec<TopItem>,
}

struct RawItem {
    raw_src: String,
    start_line: usize,
}

struct RawSyncFn {
    name: String,
    params: Vec<(String, String)>,
    ret_ty: String,
    header_src: String,
    body_src: String,
    start_line: usize,
    body_start_line: usize,
}

struct RawAsyncFn {
    pub_vis: bool,
    name: String,
    params: Vec<(String, String)>,
    raw_src: String,
    start_line: usize,
}

struct RawExternFn {
    name: String,
    params: Vec<(String, String)>,
    ret_ty: String,
    raw_src: String,
    start_line: usize,
}

enum TopItem {
    SyncFn(RawSyncFn),
    AsyncFn(RawAsyncFn),
    ExternFn(RawExternFn),
    Other(RawItem),
}

fn is_ident_tok(tok: Option<&ScanTok>, expected: &str) -> bool {
    matches!(tok.map(|t| &t.kind), Some(ScanKind::Ident(s)) if s == expected)
}

fn is_punct_tok(tok: Option<&ScanTok>, expected: char) -> bool {
    matches!(tok.map(|t| &t.kind), Some(ScanKind::Punct(c)) if *c == expected)
}

fn skip_nl_idx(toks: &[ScanTok], mut pos: usize) -> usize {
    while pos < toks.len() && matches!(toks[pos].kind, ScanKind::Nl) {
        pos += 1;
    }
    pos
}

fn find_matching_delim(
    toks: &[ScanTok],
    open_idx: usize,
    open_ch: char,
    close_ch: char,
) -> Result<usize, FrontendError> {
    let mut depth = 0usize;
    let open_line = toks[open_idx].line;
    for (i, tok) in toks.iter().enumerate().skip(open_idx) {
        if let ScanKind::Punct(c) = tok.kind {
            if c == open_ch {
                depth += 1;
            } else if c == close_ch {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
        }
    }
    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        open_line,
        format!("unclosed `{open_ch}` delimiter"),
    ))
}

fn parse_type_span(
    src: &str,
    toks: &[ScanTok],
    pos: usize,
) -> Result<(String, usize), FrontendError> {
    let start_tok = toks.get(pos).ok_or_else(|| {
        FrontendError::new(
            FrontendErrorKind::ParseError,
            "unexpected end of file while parsing type",
        )
    })?;
    let mut i = pos + 1;
    if is_punct_tok(toks.get(i), '<') {
        let mut depth = 0usize;
        while i < toks.len() {
            if is_punct_tok(toks.get(i), '<') {
                depth += 1;
            } else if is_punct_tok(toks.get(i), '>') {
                depth -= 1;
                if depth == 0 {
                    i += 1;
                    break;
                }
            }
            i += 1;
        }
    }
    let end_byte = toks[i - 1].end;
    let ty = src[start_tok.start..end_byte].trim().to_string();
    Ok((ty, i))
}

struct ParsedFnSig {
    name: String,
    params: Vec<(String, String)>,
    ret_ty: String,
    lbrace_idx: usize,
}

fn parse_fn_signature(
    src: &str,
    toks: &[ScanTok],
    fn_kw_idx: usize,
) -> Result<ParsedFnSig, FrontendError> {
    let name_idx = skip_nl_idx(toks, fn_kw_idx + 1);
    let name = match toks.get(name_idx).map(|t| &t.kind) {
        Some(ScanKind::Ident(s)) => s.clone(),
        _ => {
            let line = toks.get(fn_kw_idx).map(|t| t.line).unwrap_or(1);
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "expected function name after `fn`",
            ));
        }
    };
    let lparen_idx = skip_nl_idx(toks, name_idx + 1);
    if !is_punct_tok(toks.get(lparen_idx), '(') {
        let line = toks.get(name_idx).map(|t| t.line).unwrap_or(1);
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line,
            format!("expected `(` after function name `{name}`"),
        ));
    }
    let rparen_idx = find_matching_delim(toks, lparen_idx, '(', ')')?;

    let mut params = Vec::new();
    let mut p = skip_nl_idx(toks, lparen_idx + 1);
    while p < rparen_idx {
        let pname = match &toks[p].kind {
            ScanKind::Ident(s) => s.clone(),
            _ => {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    toks[p].line,
                    format!("expected parameter name in `{name}`"),
                ));
            }
        };
        p = skip_nl_idx(toks, p + 1);
        if !is_punct_tok(toks.get(p), ':') {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                toks.get(p).map(|t| t.line).unwrap_or(toks[fn_kw_idx].line),
                format!("expected `:` after parameter `{pname}` in `{name}`"),
            ));
        }
        p = skip_nl_idx(toks, p + 1);
        let (pty, next_p) = parse_type_span(src, toks, p)?;
        params.push((pname, pty));
        p = skip_nl_idx(toks, next_p);
        if is_punct_tok(toks.get(p), ',') {
            p = skip_nl_idx(toks, p + 1);
        }
    }

    let mut cur = skip_nl_idx(toks, rparen_idx + 1);
    // Check for `-> <ret_ty>` (scanned as `-` Other followed by `>` Punct).
    let ret_ty = if cur + 1 < toks.len()
        && &src[toks[cur].start..toks[cur].end] == "-"
        && is_punct_tok(toks.get(cur + 1), '>')
        && toks[cur].end == toks[cur + 1].start
    {
        cur = skip_nl_idx(toks, cur + 2);
        let (rty, next_cur) = parse_type_span(src, toks, cur)?;
        cur = skip_nl_idx(toks, next_cur);
        rty
    } else {
        "void".to_string()
    };

    if !is_punct_tok(toks.get(cur), '{') {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            toks.get(cur)
                .map(|t| t.line)
                .unwrap_or(toks[fn_kw_idx].line),
            format!("expected `{{` to start body of `{name}`"),
        ));
    }

    Ok(ParsedFnSig {
        name,
        params,
        ret_ty,
        lbrace_idx: cur,
    })
}

fn parse_top_level(src: &str) -> Result<ParsedTopLevel, FrontendError> {
    let toks = scan_tokens(src);
    let mut pos = skip_nl_idx(&toks, 0);
    let mut header_line = 1usize;

    if is_punct_tok(toks.get(pos), '!') && is_ident_tok(toks.get(pos + 1), "N3") {
        header_line = toks[pos].line;
        pos = skip_nl_idx(&toks, pos + 2);
    }

    let mut uses = Vec::new();
    let mut items = Vec::new();

    while pos < toks.len() {
        pos = skip_nl_idx(&toks, pos);
        if pos >= toks.len() {
            break;
        }
        let item_start_idx = pos;
        let start_line = toks[pos].line;

        let mut pub_vis = false;
        if is_ident_tok(toks.get(pos), "pub") {
            pub_vis = true;
            pos = skip_nl_idx(&toks, pos + 1);
        }

        if is_ident_tok(toks.get(pos), "use") {
            let mut end_idx = pos;
            while end_idx < toks.len()
                && !matches!(toks[end_idx].kind, ScanKind::Nl)
                && !is_punct_tok(toks.get(end_idx), ';')
            {
                end_idx += 1;
            }
            let end_byte = if end_idx < toks.len() && is_punct_tok(toks.get(end_idx), ';') {
                let b = toks[end_idx].end;
                end_idx += 1;
                b
            } else if end_idx > item_start_idx {
                toks[end_idx - 1].end
            } else {
                toks[item_start_idx].end
            };
            uses.push(RawItem {
                raw_src: src[toks[item_start_idx].start..end_byte].to_string(),
                start_line,
            });
            pos = end_idx;
            continue;
        }

        if is_ident_tok(toks.get(pos), "extern") {
            let fn_idx = skip_nl_idx(&toks, pos + 1);
            if !is_ident_tok(toks.get(fn_idx), "fn") {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    start_line,
                    "expected `fn` after `extern`",
                ));
            }
            let name_idx = skip_nl_idx(&toks, fn_idx + 1);
            let name = match toks.get(name_idx).map(|t| &t.kind) {
                Some(ScanKind::Ident(s)) => s.clone(),
                _ => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "expected function name after `extern fn`",
                    ));
                }
            };
            let lparen_idx = skip_nl_idx(&toks, name_idx + 1);
            if !is_punct_tok(toks.get(lparen_idx), '(') {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    start_line,
                    format!("expected `(` after `extern fn {name}`"),
                ));
            }
            let rparen_idx = find_matching_delim(&toks, lparen_idx, '(', ')')?;
            let mut params = Vec::new();
            let mut p = skip_nl_idx(&toks, lparen_idx + 1);
            let mut pidx = 0usize;
            while p < rparen_idx {
                if matches!(toks.get(p).map(|t| &t.kind), Some(ScanKind::Ident(_)))
                    && is_punct_tok(toks.get(skip_nl_idx(&toks, p + 1)), ':')
                {
                    let pname = match &toks[p].kind {
                        ScanKind::Ident(s) => s.clone(),
                        _ => unreachable!(),
                    };
                    let colon_idx = skip_nl_idx(&toks, p + 1);
                    let ty_idx = skip_nl_idx(&toks, colon_idx + 1);
                    let (pty, next_p) = parse_type_span(src, &toks, ty_idx)?;
                    params.push((pname, pty));
                    p = skip_nl_idx(&toks, next_p);
                } else {
                    let (pty, next_p) = parse_type_span(src, &toks, p)?;
                    params.push((format!("__ep{pidx}"), pty));
                    p = skip_nl_idx(&toks, next_p);
                }
                pidx += 1;
                if is_punct_tok(toks.get(p), ',') {
                    p = skip_nl_idx(&toks, p + 1);
                }
            }
            let mut cur = skip_nl_idx(&toks, rparen_idx + 1);
            let mut end_tok_idx = rparen_idx;
            let ret_ty = if cur + 1 < toks.len()
                && &src[toks[cur].start..toks[cur].end] == "-"
                && is_punct_tok(toks.get(cur + 1), '>')
                && toks[cur].end == toks[cur + 1].start
            {
                let rty_start = skip_nl_idx(&toks, cur + 2);
                let (rty, next_cur) = parse_type_span(src, &toks, rty_start)?;
                end_tok_idx = next_cur - 1;
                cur = next_cur;
                rty
            } else {
                "void".to_string()
            };
            if is_punct_tok(toks.get(cur), ';') {
                end_tok_idx = cur;
                cur += 1;
            }
            let raw_src = src[toks[item_start_idx].start..toks[end_tok_idx].end].to_string();
            items.push(TopItem::ExternFn(RawExternFn {
                name,
                params,
                ret_ty,
                raw_src,
                start_line,
            }));
            pos = cur;
            continue;
        }

        if is_ident_tok(toks.get(pos), "async") {
            let fn_idx = skip_nl_idx(&toks, pos + 1);
            if !is_ident_tok(toks.get(fn_idx), "fn") {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    start_line,
                    "expected `fn` after `async`",
                ));
            }
            let sig = parse_fn_signature(src, &toks, fn_idx)?;
            let rbrace_idx = find_matching_delim(&toks, sig.lbrace_idx, '{', '}')?;
            let raw_src = src[toks[item_start_idx].start..toks[rbrace_idx].end].to_string();
            items.push(TopItem::AsyncFn(RawAsyncFn {
                pub_vis,
                name: sig.name,
                params: sig.params,
                raw_src,
                start_line,
            }));
            pos = rbrace_idx + 1;
            continue;
        }

        if is_ident_tok(toks.get(pos), "fn") {
            let sig = parse_fn_signature(src, &toks, pos)?;
            let rbrace_idx = find_matching_delim(&toks, sig.lbrace_idx, '{', '}')?;
            let header_src = src[toks[item_start_idx].start..toks[sig.lbrace_idx].start]
                .trim_end()
                .to_string();
            let body_src = src[toks[sig.lbrace_idx].end..toks[rbrace_idx].start].to_string();
            let body_start_line = toks[sig.lbrace_idx].line;
            items.push(TopItem::SyncFn(RawSyncFn {
                name: sig.name,
                params: sig.params,
                ret_ty: sig.ret_ty,
                header_src,
                body_src,
                start_line,
                body_start_line,
            }));
            pos = rbrace_idx + 1;
            continue;
        }

        // Pass through any other top-level item verbatim (e.g. struct/enum/const declarations).
        let mut scan = pos;
        let mut end_idx = pos;
        while scan < toks.len() {
            if is_punct_tok(toks.get(scan), '{') {
                end_idx = find_matching_delim(&toks, scan, '{', '}')?;
                break;
            }
            if is_punct_tok(toks.get(scan), ';') || matches!(toks[scan].kind, ScanKind::Nl) {
                end_idx = scan;
                break;
            }
            end_idx = scan;
            scan += 1;
        }
        let end_byte = toks[end_idx].end;
        items.push(TopItem::Other(RawItem {
            raw_src: src[toks[item_start_idx].start..end_byte].to_string(),
            start_line,
        }));
        pos = end_idx + 1;
    }

    Ok(ParsedTopLevel {
        header_line,
        uses,
        items,
    })
}

// =============================================================================
// Sync `fn` Desugarer: LIFO `defer { ... }` + `block_on(async_fn(...))`
// =============================================================================

#[derive(Debug, Clone)]
enum SyncStmt {
    Raw {
        text: String,
        line: usize,
    },
    Defer {
        body: Vec<SyncStmt>,
        line: usize,
    },
    If {
        cond: String,
        then_body: Vec<SyncStmt>,
        else_body: Option<Vec<SyncStmt>>,
        line: usize,
    },
    While {
        cond: String,
        body: Vec<SyncStmt>,
        line: usize,
    },
    For {
        header: String,
        body: Vec<SyncStmt>,
        line: usize,
    },
    Block {
        body: Vec<SyncStmt>,
    },
    Ret {
        expr: Option<String>,
        line: usize,
    },
    Break {
        line: usize,
    },
    Continue {
        line: usize,
    },
}

fn rewrite_sync_fn(
    sf: &RawSyncFn,
    async_names: &HashSet<String>,
) -> Result<Vec<(String, usize)>, FrontendError> {
    let toks = scan_tokens(&sf.body_src);
    let mut parser = SyncBodyParser {
        src: &sf.body_src,
        toks: &toks,
        pos: 0,
        line_offset: sf.body_start_line.saturating_sub(1),
        async_names,
    };
    let stmts = parser.parse_stmt_list(toks.len())?;

    let mut emitter = SyncDeferEmitter {
        ret_ty: sf.ret_ty.clone(),
        scopes: vec![DeferScope {
            is_loop: false,
            defers: Vec::new(),
        }],
        ret_counter: 0,
        out: Vec::new(),
    };
    emitter
        .out
        .push((format!("{} {{", sf.header_src), sf.start_line));
    let terminated = emitter.emit_stmts(&stmts, 1)?;
    if !terminated {
        emitter.emit_top_scope_defers(1)?;
    }
    emitter.out.push(("}".to_string(), sf.start_line));
    Ok(emitter.out)
}

struct SyncBodyParser<'a> {
    src: &'a str,
    toks: &'a [ScanTok],
    pos: usize,
    line_offset: usize,
    async_names: &'a HashSet<String>,
}

impl<'a> SyncBodyParser<'a> {
    fn abs_line(&self, rel_line: usize) -> usize {
        self.line_offset + rel_line
    }

    fn skip_seps(&mut self, limit: usize) {
        while self.pos < limit
            && (matches!(self.toks[self.pos].kind, ScanKind::Nl)
                || is_punct_tok(self.toks.get(self.pos), ';'))
        {
            self.pos += 1;
        }
    }

    fn skip_nl(&mut self, limit: usize) {
        while self.pos < limit && matches!(self.toks[self.pos].kind, ScanKind::Nl) {
            self.pos += 1;
        }
    }

    fn parse_stmt_list(&mut self, limit: usize) -> Result<Vec<SyncStmt>, FrontendError> {
        let mut stmts = Vec::new();
        loop {
            self.skip_seps(limit);
            if self.pos >= limit {
                break;
            }
            stmts.push(self.parse_stmt(limit)?);
        }
        Ok(stmts)
    }

    fn parse_brace_block(&mut self, limit: usize) -> Result<Vec<SyncStmt>, FrontendError> {
        self.skip_nl(limit);
        if self.pos >= limit || !is_punct_tok(self.toks.get(self.pos), '{') {
            let line = self
                .toks
                .get(self.pos)
                .map(|t| self.abs_line(t.line))
                .unwrap_or(self.line_offset + 1);
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "expected `{` to open block",
            ));
        }
        let open_idx = self.pos;
        let close_idx = find_matching_delim(self.toks, open_idx, '{', '}').map_err(|mut e| {
            if let Some(l) = e.line {
                e.line = Some(self.abs_line(l));
            }
            e
        })?;
        self.pos = open_idx + 1;
        let inner = self.parse_stmt_list(close_idx)?;
        self.pos = close_idx + 1;
        Ok(inner)
    }

    fn collect_header_until_lbrace(&mut self, limit: usize) -> Result<String, FrontendError> {
        let start_idx = self.pos;
        let start_line = self
            .toks
            .get(start_idx)
            .map(|t| self.abs_line(t.line))
            .unwrap_or(self.line_offset + 1);
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        while self.pos < limit {
            match self.toks[self.pos].kind {
                ScanKind::Punct('(') => paren_depth += 1,
                ScanKind::Punct(')') => paren_depth = paren_depth.saturating_sub(1),
                ScanKind::Punct('[') => bracket_depth += 1,
                ScanKind::Punct(']') => bracket_depth = bracket_depth.saturating_sub(1),
                ScanKind::Punct('{') if paren_depth == 0 && bracket_depth == 0 => {
                    let text = rewrite_expr_tokens(
                        self.src,
                        &self.toks[start_idx..self.pos],
                        self.line_offset,
                        self.async_names,
                    )?;
                    return Ok(text);
                }
                _ => {}
            }
            self.pos += 1;
        }
        Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            start_line,
            "expected `{` after control-flow header",
        ))
    }

    fn consume_simple_stmt_end(&mut self, limit: usize) -> usize {
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        while self.pos < limit {
            match self.toks[self.pos].kind {
                ScanKind::Punct('(') => paren_depth += 1,
                ScanKind::Punct(')') => paren_depth = paren_depth.saturating_sub(1),
                ScanKind::Punct('[') => bracket_depth += 1,
                ScanKind::Punct(']') => bracket_depth = bracket_depth.saturating_sub(1),
                ScanKind::Punct('{') => brace_depth += 1,
                ScanKind::Punct('}') => {
                    if brace_depth > 0 {
                        brace_depth -= 1;
                    } else if paren_depth == 0 && bracket_depth == 0 {
                        break;
                    }
                }
                ScanKind::Nl | ScanKind::Punct(';')
                    if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 =>
                {
                    break;
                }
                _ => {}
            }
            self.pos += 1;
        }
        self.pos
    }

    fn parse_stmt(&mut self, limit: usize) -> Result<SyncStmt, FrontendError> {
        let tok = &self.toks[self.pos];
        let line = self.abs_line(tok.line);

        if is_ident_tok(Some(tok), "defer") {
            self.pos += 1;
            self.skip_nl(limit);
            let body = if self.pos < limit && is_punct_tok(self.toks.get(self.pos), '{') {
                self.parse_brace_block(limit)?
            } else {
                vec![self.parse_stmt(limit)?]
            };
            validate_sync_defer_body(&body)?;
            return Ok(SyncStmt::Defer { body, line });
        }

        if is_ident_tok(Some(tok), "if") {
            self.pos += 1;
            let cond = self.collect_header_until_lbrace(limit)?;
            let then_body = self.parse_brace_block(limit)?;
            let saved = self.pos;
            self.skip_nl(limit);
            let else_body = if self.pos < limit && is_ident_tok(self.toks.get(self.pos), "else") {
                self.pos += 1;
                self.skip_nl(limit);
                if self.pos < limit && is_ident_tok(self.toks.get(self.pos), "if") {
                    Some(vec![self.parse_stmt(limit)?])
                } else {
                    Some(self.parse_brace_block(limit)?)
                }
            } else {
                self.pos = saved;
                None
            };
            return Ok(SyncStmt::If {
                cond,
                then_body,
                else_body,
                line,
            });
        }

        if is_ident_tok(Some(tok), "while") {
            self.pos += 1;
            let cond = self.collect_header_until_lbrace(limit)?;
            let body = self.parse_brace_block(limit)?;
            return Ok(SyncStmt::While { cond, body, line });
        }

        if is_ident_tok(Some(tok), "for")
            || (is_ident_tok(Some(tok), "par")
                && self.pos + 1 < limit
                && is_ident_tok(self.toks.get(self.pos + 1), "for"))
        {
            let header = self.collect_header_until_lbrace(limit)?;
            let body = self.parse_brace_block(limit)?;
            return Ok(SyncStmt::For { header, body, line });
        }

        if is_punct_tok(Some(tok), '{') {
            let body = self.parse_brace_block(limit)?;
            return Ok(SyncStmt::Block { body });
        }

        if is_ident_tok(Some(tok), "ret") || is_ident_tok(Some(tok), "return") {
            self.pos += 1;
            let expr_start = self.pos;
            let expr_end = self.consume_simple_stmt_end(limit);
            let expr = if expr_start == expr_end {
                None
            } else {
                let text = rewrite_expr_tokens(
                    self.src,
                    &self.toks[expr_start..expr_end],
                    self.line_offset,
                    self.async_names,
                )?;
                if text.is_empty() {
                    None
                } else {
                    Some(text)
                }
            };
            return Ok(SyncStmt::Ret { expr, line });
        }

        if is_ident_tok(Some(tok), "break") {
            self.pos += 1;
            return Ok(SyncStmt::Break { line });
        }

        if is_ident_tok(Some(tok), "continue") {
            self.pos += 1;
            return Ok(SyncStmt::Continue { line });
        }

        let start_idx = self.pos;
        let end_idx = self.consume_simple_stmt_end(limit);
        let text = rewrite_expr_tokens(
            self.src,
            &self.toks[start_idx..end_idx],
            self.line_offset,
            self.async_names,
        )?;
        Ok(SyncStmt::Raw { text, line })
    }
}

fn validate_sync_defer_body(stmts: &[SyncStmt]) -> Result<(), FrontendError> {
    for stmt in stmts {
        match stmt {
            SyncStmt::Ret { line, .. } => {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    *line,
                    "`ret` is not permitted inside a `defer` cleanup block",
                ));
            }
            SyncStmt::Break { line } | SyncStmt::Continue { line } => {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    *line,
                    "`break`/`continue` is not permitted inside a `defer` cleanup block",
                ));
            }
            SyncStmt::Defer { line, .. } => {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    *line,
                    "nested `defer` inside a `defer` cleanup block is not permitted",
                ));
            }
            SyncStmt::If {
                then_body,
                else_body,
                ..
            } => {
                validate_sync_defer_body(then_body)?;
                if let Some(eb) = else_body {
                    validate_sync_defer_body(eb)?;
                }
            }
            SyncStmt::While { body, .. }
            | SyncStmt::For { body, .. }
            | SyncStmt::Block { body, .. } => {
                validate_sync_defer_body(body)?;
            }
            SyncStmt::Raw { .. } => {}
        }
    }
    Ok(())
}

/// Rewrites `block_on(async_fn(args...))` -> `__noesis_block_on_<async_fn>(args...)` within a
/// slice of scanned tokens from a synchronous `!N3` function, and rejects bare `await`.
fn rewrite_expr_tokens(
    src: &str,
    toks: &[ScanTok],
    line_offset: usize,
    async_names: &HashSet<String>,
) -> Result<String, FrontendError> {
    if toks.is_empty() {
        return Ok(String::new());
    }
    let span_start = toks[0].start;
    let span_end = toks[toks.len() - 1].end;

    let mut out = String::with_capacity(span_end - span_start + 16);
    let mut cursor = span_start;
    let mut i = 0usize;

    while i < toks.len() {
        let tok = &toks[i];
        if is_ident_tok(Some(tok), "await") {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_offset + tok.line,
                "`await` is only permitted inside an `async fn` (use `block_on(...)` from a synchronous `fn`)",
            ));
        }
        if is_ident_tok(Some(tok), "block_on") {
            let lparen = skip_nl_idx(toks, i + 1);
            if lparen < toks.len() && is_punct_tok(toks.get(lparen), '(') {
                let rparen = find_matching_delim(toks, lparen, '(', ')').map_err(|mut e| {
                    if let Some(l) = e.line {
                        e.line = Some(line_offset + l);
                    }
                    e
                })?;
                let inner_start = skip_nl_idx(toks, lparen + 1);
                let callee = match toks.get(inner_start).map(|t| &t.kind) {
                    Some(ScanKind::Ident(name)) => name.clone(),
                    _ => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line_offset + tok.line,
                            "`block_on(...)` expects an `async fn` call like `block_on(worker(a, b))`",
                        ));
                    }
                };
                if !async_names.contains(&callee) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_offset + tok.line,
                        format!("`block_on` target `{callee}` is not an `async fn` in this module"),
                    ));
                }
                let call_lparen = skip_nl_idx(toks, inner_start + 1);
                if call_lparen >= rparen || !is_punct_tok(toks.get(call_lparen), '(') {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_offset + tok.line,
                        format!("expected `(` after `{callee}` inside `block_on(...)`"),
                    ));
                }
                let call_rparen =
                    find_matching_delim(toks, call_lparen, '(', ')').map_err(|mut e| {
                        if let Some(l) = e.line {
                            e.line = Some(line_offset + l);
                        }
                        e
                    })?;
                let after_call = skip_nl_idx(toks, call_rparen + 1);
                if after_call != rparen {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_offset + tok.line,
                        "`block_on(...)` must wrap a single `async fn` call",
                    ));
                }
                let rewritten_args = rewrite_expr_tokens(
                    src,
                    &toks[call_lparen + 1..call_rparen],
                    line_offset,
                    async_names,
                )?;
                out.push_str(&src[cursor..tok.start]);
                out.push_str(&format!("__noesis_block_on_{callee}({rewritten_args})"));
                cursor = toks[rparen].end;
                i = rparen + 1;
                continue;
            }
        }
        i += 1;
    }

    out.push_str(&src[cursor..span_end]);
    Ok(out.trim().to_string())
}

struct DeferScope {
    is_loop: bool,
    defers: Vec<Vec<SyncStmt>>,
}

struct SyncDeferEmitter {
    ret_ty: String,
    scopes: Vec<DeferScope>,
    ret_counter: usize,
    out: Vec<(String, usize)>,
}

impl SyncDeferEmitter {
    fn push_line(&mut self, indent: usize, txt: String, line: usize) {
        let mut s = String::with_capacity(indent * 4 + txt.len());
        for _ in 0..indent {
            s.push_str("    ");
        }
        s.push_str(&txt);
        self.out.push((s, line));
    }

    fn collect_all_defers_lifo(&self) -> Vec<Vec<SyncStmt>> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for d in scope.defers.iter().rev() {
                out.push(d.clone());
            }
        }
        out
    }

    fn collect_loop_defers_lifo(&self) -> Vec<Vec<SyncStmt>> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for d in scope.defers.iter().rev() {
                out.push(d.clone());
            }
            if scope.is_loop {
                break;
            }
        }
        out
    }

    fn emit_top_scope_defers(&mut self, indent: usize) -> Result<(), FrontendError> {
        let defers: Vec<Vec<SyncStmt>> = self
            .scopes
            .last()
            .map(|s| s.defers.iter().rev().cloned().collect())
            .unwrap_or_default();
        for d in defers {
            let _ = self.emit_stmts(&d, indent)?;
        }
        Ok(())
    }

    fn emit_stmts(&mut self, stmts: &[SyncStmt], indent: usize) -> Result<bool, FrontendError> {
        let mut terminated = false;
        for stmt in stmts {
            if terminated {
                break;
            }
            match stmt {
                SyncStmt::Raw { text, line } => {
                    if !text.is_empty() {
                        self.push_line(indent, text.clone(), *line);
                    }
                }
                SyncStmt::Defer { body, .. } => {
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.defers.push(body.clone());
                    }
                }
                SyncStmt::If {
                    cond,
                    then_body,
                    else_body,
                    line,
                } => {
                    self.push_line(indent, format!("if {cond} {{"), *line);
                    self.scopes.push(DeferScope {
                        is_loop: false,
                        defers: Vec::new(),
                    });
                    let then_term = self.emit_stmts(then_body, indent + 1)?;
                    if !then_term {
                        self.emit_top_scope_defers(indent + 1)?;
                    }
                    self.scopes.pop();

                    let else_term = if let Some(eb) = else_body {
                        self.push_line(indent, "} else {".to_string(), *line);
                        self.scopes.push(DeferScope {
                            is_loop: false,
                            defers: Vec::new(),
                        });
                        let et = self.emit_stmts(eb, indent + 1)?;
                        if !et {
                            self.emit_top_scope_defers(indent + 1)?;
                        }
                        self.scopes.pop();
                        self.push_line(indent, "}".to_string(), *line);
                        et
                    } else {
                        self.push_line(indent, "}".to_string(), *line);
                        false
                    };
                    if then_term && else_term {
                        terminated = true;
                    }
                }
                SyncStmt::While { cond, body, line } => {
                    self.push_line(indent, format!("while {cond} {{"), *line);
                    self.scopes.push(DeferScope {
                        is_loop: true,
                        defers: Vec::new(),
                    });
                    let body_term = self.emit_stmts(body, indent + 1)?;
                    if !body_term {
                        self.emit_top_scope_defers(indent + 1)?;
                    }
                    self.scopes.pop();
                    self.push_line(indent, "}".to_string(), *line);
                }
                SyncStmt::For { header, body, line } => {
                    self.push_line(indent, format!("{header} {{"), *line);
                    self.scopes.push(DeferScope {
                        is_loop: true,
                        defers: Vec::new(),
                    });
                    let body_term = self.emit_stmts(body, indent + 1)?;
                    if !body_term {
                        self.emit_top_scope_defers(indent + 1)?;
                    }
                    self.scopes.pop();
                    self.push_line(indent, "}".to_string(), *line);
                }
                SyncStmt::Block { body, .. } => {
                    self.scopes.push(DeferScope {
                        is_loop: false,
                        defers: Vec::new(),
                    });
                    let blk_term = self.emit_stmts(body, indent)?;
                    if !blk_term {
                        self.emit_top_scope_defers(indent)?;
                    }
                    self.scopes.pop();
                    if blk_term {
                        terminated = true;
                    }
                }
                SyncStmt::Ret { expr, line } => {
                    let active_defers = self.collect_all_defers_lifo();
                    if active_defers.is_empty() {
                        match expr {
                            Some(e) => self.push_line(indent, format!("ret {e}"), *line),
                            None => self.push_line(indent, "ret".to_string(), *line),
                        }
                    } else if let Some(e) = expr {
                        if self.ret_ty == "void" {
                            for d in active_defers {
                                let _ = self.emit_stmts(&d, indent)?;
                            }
                            self.push_line(indent, format!("ret {e}"), *line);
                        } else {
                            let tmp = format!("__noesis_defer_ret_{}", self.ret_counter);
                            self.ret_counter += 1;
                            let rty = self.ret_ty.clone();
                            self.push_line(indent, format!("let {tmp}: {rty} = {e}"), *line);
                            for d in active_defers {
                                let _ = self.emit_stmts(&d, indent)?;
                            }
                            self.push_line(indent, format!("ret {tmp}"), *line);
                        }
                    } else {
                        for d in active_defers {
                            let _ = self.emit_stmts(&d, indent)?;
                        }
                        self.push_line(indent, "ret".to_string(), *line);
                    }
                    terminated = true;
                }
                SyncStmt::Break { line } => {
                    let loop_defers = self.collect_loop_defers_lifo();
                    for d in loop_defers {
                        let _ = self.emit_stmts(&d, indent)?;
                    }
                    self.push_line(indent, "break".to_string(), *line);
                    terminated = true;
                }
                SyncStmt::Continue { line } => {
                    let loop_defers = self.collect_loop_defers_lifo();
                    for d in loop_defers {
                        let _ = self.emit_stmts(&d, indent)?;
                    }
                    self.push_line(indent, "continue".to_string(), *line);
                    terminated = true;
                }
            }
        }
        Ok(terminated)
    }
}

// =============================================================================
// `!N2` Module Block Splitter (for stripping stubs and ordering `fn main`)
// =============================================================================

#[allow(clippy::type_complexity)]
fn split_n2_module_blocks(
    lines: &[(String, usize)],
    stub_names: &HashSet<String>,
) -> (Vec<(String, usize)>, Vec<(String, Vec<(String, usize)>)>) {
    let mut uses = Vec::new();
    let mut fns = Vec::new();

    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].0.trim();
        if trimmed == "!N2" || trimmed.is_empty() {
            i += 1;
            continue;
        }
        if trimmed.starts_with("use ") || trimmed.starts_with("pub use ") {
            uses.push(lines[i].clone());
            i += 1;
            continue;
        }
        if let Some(fn_name) = parse_n2_fn_header_name(trimmed) {
            let start = i;
            i += 1;
            // Function ends at an unindented `end` line.
            while i < lines.len() {
                if lines[i].0 == "end" {
                    i += 1;
                    break;
                }
                i += 1;
            }
            if !stub_names.contains(&fn_name) {
                fns.push((fn_name, lines[start..i].to_vec()));
            }
            continue;
        }
        // Any other top-level line (e.g. schema/const) preserved as a use/header line.
        uses.push(lines[i].clone());
        i += 1;
    }

    (uses, fns)
}

fn parse_n2_fn_header_name(trimmed: &str) -> Option<String> {
    let rest = trimmed
        .strip_prefix("pub fn ")
        .or_else(|| trimmed.strip_prefix("fn "))?;
    rest.split_whitespace().next().map(|s| s.to_string())
}
