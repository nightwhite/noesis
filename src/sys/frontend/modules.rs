//! Multi-File Module System for the Noesis `!N2` Extended Systems Frontend.
//!
//! Enforces strict zero-implicit-visibility engineering discipline:
//! - Explicit imports only: `use <mod::path> <symbol>` and `use <mod::path> <symbol> as <alias>`
//!   (optional `pub use` for explicit re-exports). Wildcard/glob imports (`*`) are rejected.
//! - Explicit visibility: `pub fn`, `pub schema`, `pub enum` vs private declarations.
//!   Importing a private symbol is rejected with [`FrontendErrorKind::PrivateSymbol`].
//! - DFS cycle detection (`a -> b -> a`) with full cycle trace and diamond import
//!   deduplication (`a -> b, c; b -> d; c -> d` loads & emits `d` once).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

use crate::sys::ast::is_valid_ident;
use crate::sys::frontend::{
    lex_frontend_lines, parse_fn_header, split_generic_angle, FrontendError, FrontendErrorKind,
};

/// Abstraction for loading `.noe` module source files by canonical module path
/// (e.g., `"math"` or `"data::types"`).
pub trait ModuleLoader {
    fn load_module(&self, mod_path: &str) -> Result<String, FrontendError>;
}

/// Real filesystem module loader resolving `<mod::path>` relative to a root directory:
/// tries `<root>/<a/b>.noe` first, then `<root>/<a/b>/mod.noe`.
#[derive(Debug, Clone)]
pub struct FsModuleLoader {
    root_dir: PathBuf,
}

impl FsModuleLoader {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    pub fn root_dir(&self) -> &PathBuf {
        &self.root_dir
    }
}

impl ModuleLoader for FsModuleLoader {
    fn load_module(&self, mod_path: &str) -> Result<String, FrontendError> {
        let segments = parse_module_path(mod_path, None)?;
        let mut file_candidate = self.root_dir.clone();
        for seg in &segments {
            file_candidate.push(seg);
        }
        let direct = file_candidate.with_extension("noe");
        if direct.is_file() {
            return fs::read_to_string(&direct).map_err(|e| {
                FrontendError::new(
                    FrontendErrorKind::ModuleNotFound,
                    format!(
                        "failed to read module `{mod_path}` from `{}`: {e}",
                        direct.display()
                    ),
                )
            });
        }
        let nested = file_candidate.join("mod.noe");
        if nested.is_file() {
            return fs::read_to_string(&nested).map_err(|e| {
                FrontendError::new(
                    FrontendErrorKind::ModuleNotFound,
                    format!(
                        "failed to read module `{mod_path}` from `{}`: {e}",
                        nested.display()
                    ),
                )
            });
        }
        Err(FrontendError::new(
            FrontendErrorKind::ModuleNotFound,
            format!(
                "module `{mod_path}` not found (searched `{}` and `{}`)",
                direct.display(),
                nested.display()
            ),
        ))
    }
}

/// Deterministic in-memory virtual module loader for unit and integration testing.
#[derive(Debug, Clone, Default)]
pub struct MemoryModuleLoader {
    modules: BTreeMap<String, String>,
}

impl MemoryModuleLoader {
    pub fn new() -> Self {
        Self {
            modules: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, mod_path: impl Into<String>, src: impl Into<String>) {
        self.modules.insert(mod_path.into(), src.into());
    }

    pub fn with_module(mut self, mod_path: impl Into<String>, src: impl Into<String>) -> Self {
        self.insert(mod_path, src);
        self
    }
}

impl ModuleLoader for MemoryModuleLoader {
    fn load_module(&self, mod_path: &str) -> Result<String, FrontendError> {
        let _ = parse_module_path(mod_path, None)?;
        self.modules.get(mod_path).cloned().ok_or_else(|| {
            FrontendError::new(
                FrontendErrorKind::ModuleNotFound,
                format!("module `{mod_path}` not found in MemoryModuleLoader"),
            )
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymbolKind {
    Fn,
    Schema,
    Enum,
}

#[derive(Debug, Clone)]
struct UseDecl {
    line: usize,
    is_pub: bool,
    mod_path: String,
    symbol: String,
    alias: String,
}

#[derive(Debug, Clone)]
struct TopItem {
    kind: SymbolKind,
    name: String,
    is_pub: bool,
    line: usize,
    /// Lines of tokens forming this item (with leading `pub` already stripped).
    lines: Vec<(usize, Vec<String>)>,
}

#[derive(Debug, Clone)]
struct ParsedModule {
    uses: Vec<UseDecl>,
    cells: Vec<(usize, String)>,
    items: Vec<TopItem>,
}

#[derive(Debug, Clone)]
struct ExportEntry {
    kind: SymbolKind,
    canonical: String,
    is_pub: bool,
}

#[derive(Debug, Clone)]
struct ResolvedModule {
    parsed: ParsedModule,
    /// All symbols visible inside this module (both local declarations and explicit `use` imports).
    local_scope: BTreeMap<String, (SymbolKind, String)>,
    /// Export table consulted by other modules importing from this module.
    exports: BTreeMap<String, ExportEntry>,
}

/// Resolves all transitive `use` imports starting from `(entry_module, entry_src)`,
/// checks visibility & acyclicity, deduplicates diamond imports, and emits a single
/// flattened extended-`!N2` source with scoped canonical symbol names.
pub fn resolve_modules(
    entry_module: &str,
    entry_src: &str,
    loader: &dyn ModuleLoader,
) -> Result<String, FrontendError> {
    let mut visiting: Vec<String> = Vec::new();
    let mut resolved: BTreeMap<String, ResolvedModule> = BTreeMap::new();
    let mut topo_order: Vec<String> = Vec::new();

    resolve_dfs(
        entry_module,
        Some(entry_src),
        true,
        loader,
        &mut visiting,
        &mut resolved,
        &mut topo_order,
    )?;

    // Global canonical collision check & cell deduplication check.
    let mut global_cells: HashSet<String> = HashSet::new();
    let mut emitted_cells: Vec<String> = Vec::new();
    let mut global_names: HashSet<String> = HashSet::new();
    let mut emitted_schemas: Vec<String> = Vec::new();
    let mut emitted_enums: Vec<String> = Vec::new();
    let mut emitted_fns: Vec<String> = Vec::new();

    for mod_name in &topo_order {
        let rmod = &resolved[mod_name];
        for (line_no, cell) in &rmod.parsed.cells {
            let cell_id = cell
                .strip_prefix('~')
                .and_then(|s| s.split(':').next())
                .unwrap_or(cell.as_str())
                .to_string();
            if !global_cells.insert(cell_id.clone()) {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::DuplicateSymbol,
                    mod_name,
                    Some(*line_no),
                    format!("duplicate reflex cell `~{cell_id}` across linked modules"),
                ));
            }
            emitted_cells.push(cell.clone());
        }

        for item in &rmod.parsed.items {
            let (_, canonical) = &rmod.local_scope[&item.name];
            if !global_names.insert(canonical.clone()) {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::DuplicateSymbol,
                    mod_name,
                    Some(item.line),
                    format!("canonical symbol collision on `{canonical}`"),
                ));
            }
            let rewritten = rewrite_item(mod_name, item, canonical, &rmod.local_scope)?;
            match item.kind {
                SymbolKind::Schema => emitted_schemas.push(rewritten),
                SymbolKind::Enum => emitted_enums.push(rewritten),
                SymbolKind::Fn => emitted_fns.push(rewritten),
            }
        }
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    for c in emitted_cells {
        out.push_str(&c);
        out.push('\n');
    }
    for s in emitted_schemas {
        out.push_str(&s);
        out.push('\n');
    }
    for e in emitted_enums {
        out.push_str(&e);
        out.push('\n');
    }
    for f in emitted_fns {
        out.push_str(&f);
        out.push('\n');
    }
    Ok(out)
}

fn resolve_dfs(
    mod_path: &str,
    inline_src: Option<&str>,
    is_root: bool,
    loader: &dyn ModuleLoader,
    visiting: &mut Vec<String>,
    resolved: &mut BTreeMap<String, ResolvedModule>,
    topo_order: &mut Vec<String>,
) -> Result<(), FrontendError> {
    if resolved.contains_key(mod_path) {
        return Ok(());
    }
    if let Some(cycle_start) = visiting.iter().position(|m| m == mod_path) {
        let mut chain: Vec<&str> = visiting[cycle_start..].iter().map(String::as_str).collect();
        chain.push(mod_path);
        return Err(FrontendError::in_module(
            FrontendErrorKind::ImportCycle,
            mod_path,
            None,
            format!("cyclic module import detected: {}", chain.join(" -> ")),
        ));
    }

    let src = match inline_src {
        Some(s) => s.to_string(),
        None => loader.load_module(mod_path)?,
    };
    let parsed = parse_module(mod_path, &src)?;

    visiting.push(mod_path.to_string());

    // First register all locally declared items into local_scope and exports.
    let mut local_scope: BTreeMap<String, (SymbolKind, String)> = BTreeMap::new();
    let mut exports: BTreeMap<String, ExportEntry> = BTreeMap::new();

    for item in &parsed.items {
        let canonical = canonical_symbol_name(mod_path, &item.name, is_root);
        if local_scope
            .insert(item.name.clone(), (item.kind, canonical.clone()))
            .is_some()
        {
            return Err(FrontendError::in_module(
                FrontendErrorKind::DuplicateSymbol,
                mod_path,
                Some(item.line),
                format!("duplicate top-level declaration `{}`", item.name),
            ));
        }
        exports.insert(
            item.name.clone(),
            ExportEntry {
                kind: item.kind,
                canonical,
                is_pub: item.is_pub,
            },
        );
    }

    // Resolve each explicit `use` dependency (recursively via DFS).
    for u in &parsed.uses {
        resolve_dfs(
            &u.mod_path,
            None,
            false,
            loader,
            visiting,
            resolved,
            topo_order,
        )?;
        let dep = &resolved[&u.mod_path];
        let Some(entry) = dep.exports.get(&u.symbol) else {
            return Err(FrontendError::in_module(
                FrontendErrorKind::UnknownSymbol,
                mod_path,
                Some(u.line),
                format!(
                    "symbol `{}` does not exist in module `{}`",
                    u.symbol, u.mod_path
                ),
            ));
        };
        if !entry.is_pub {
            return Err(FrontendError::in_module(
                FrontendErrorKind::PrivateSymbol,
                mod_path,
                Some(u.line),
                format!(
                    "cannot import private symbol `{}` from module `{}` (declare with `pub` to export)",
                    u.symbol, u.mod_path
                ),
            ));
        }
        if local_scope
            .insert(u.alias.clone(), (entry.kind, entry.canonical.clone()))
            .is_some()
        {
            return Err(FrontendError::in_module(
                FrontendErrorKind::DuplicateSymbol,
                mod_path,
                Some(u.line),
                format!(
                    "imported symbol `{}` collides with an existing declaration or import in module `{mod_path}`",
                    u.alias
                ),
            ));
        }
        if u.is_pub {
            exports.insert(
                u.alias.clone(),
                ExportEntry {
                    kind: entry.kind,
                    canonical: entry.canonical.clone(),
                    is_pub: true,
                },
            );
        }
    }

    visiting.pop();
    resolved.insert(
        mod_path.to_string(),
        ResolvedModule {
            parsed,
            local_scope,
            exports,
        },
    );
    topo_order.push(mod_path.to_string());
    Ok(())
}

fn canonical_symbol_name(mod_path: &str, name: &str, is_root: bool) -> String {
    if is_root {
        name.to_string()
    } else {
        let prefix = mod_path.replace("::", "__");
        format!("{prefix}__{name}")
    }
}

fn parse_module_path<'a>(
    mod_path: &'a str,
    err_ctx: Option<(&str, usize)>,
) -> Result<Vec<&'a str>, FrontendError> {
    let make_err = |kind: FrontendErrorKind, msg: String| match err_ctx {
        Some((m, l)) => FrontendError::in_module(kind, m, Some(l), msg),
        None => FrontendError::new(kind, msg),
    };
    if mod_path.contains('*') {
        return Err(make_err(
            FrontendErrorKind::WildcardImportForbidden,
            format!("wildcard/glob import `{mod_path}` is forbidden; import symbols explicitly"),
        ));
    }
    let segments: Vec<&str> = mod_path.split("::").collect();
    if segments.is_empty() || segments.iter().any(|s| !is_valid_ident(s)) {
        return Err(make_err(
            FrontendErrorKind::ParseError,
            format!("invalid module path `{mod_path}` (expected `::`-separated identifiers)"),
        ));
    }
    Ok(segments)
}

fn parse_module(mod_path: &str, src: &str) -> Result<ParsedModule, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(lines.first().map_or(1, |x| x.0)),
            "expected `!N2` header on first active line",
        ));
    }

    let mut uses = Vec::new();
    let mut cells = Vec::new();
    let mut items = Vec::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];

        if toks[0].starts_with('~') {
            if toks.len() != 1 {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::ParseError,
                    mod_path,
                    Some(line_no),
                    "reflex cell must be a single token",
                ));
            }
            cells.push((line_no, toks[0].to_string()));
            pos += 1;
            continue;
        }

        let (is_pub, rest) = if toks[0] == "pub" {
            if toks.len() < 2 {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::ParseError,
                    mod_path,
                    Some(line_no),
                    "`pub` must be followed by `fn`, `schema`, `enum`, or `use`",
                ));
            }
            (true, &toks[1..])
        } else {
            (false, toks.as_slice())
        };

        match rest[0] {
            "use" => {
                uses.push(parse_use_decl(mod_path, line_no, is_pub, rest)?);
                pos += 1;
            }
            "schema" => {
                let item = parse_schema_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "enum" => {
                let item = parse_enum_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "fn" => {
                let item = parse_fn_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            other => {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::ParseError,
                    mod_path,
                    Some(line_no),
                    format!(
                        "unexpected top-level token `{other}` (expected `use`, `[pub] fn`, `[pub] schema`, `[pub] enum`, or `~...`)"
                    ),
                ));
            }
        }
    }

    Ok(ParsedModule { uses, cells, items })
}

fn parse_use_decl(
    mod_path: &str,
    line_no: usize,
    is_pub: bool,
    toks: &[&str],
) -> Result<UseDecl, FrontendError> {
    // Reject any wildcard/glob token immediately (`use m *`, `use m::*`, `use m {*}`, etc.).
    if toks.iter().any(|t| t.contains('*')) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::WildcardImportForbidden,
            mod_path,
            Some(line_no),
            "wildcard/glob imports (`*`) are forbidden; use explicit `use <mod::path> <symbol> [as <alias>]`",
        ));
    }

    let (dep_path, symbol, alias) = if toks.len() == 3 {
        (toks[1], toks[2], toks[2])
    } else if toks.len() == 5 && toks[3] == "as" {
        (toks[1], toks[2], toks[4])
    } else {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            "invalid `use` syntax: expected `use <mod::path> <symbol>` or `use <mod::path> <symbol> as <alias>`",
        ));
    };

    let _ = parse_module_path(dep_path, Some((mod_path, line_no)))?;
    if !is_valid_ident(symbol) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            format!("invalid imported symbol identifier `{symbol}`"),
        ));
    }
    if !is_valid_ident(alias) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            format!("invalid import alias identifier `{alias}`"),
        ));
    }

    Ok(UseDecl {
        line: line_no,
        is_pub,
        mod_path: dep_path.to_string(),
        symbol: symbol.to_string(),
        alias: alias.to_string(),
    })
}

fn parse_schema_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    header_rest: &[&str],
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    if header_rest.len() < 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            "expected `schema <Name>[<T, ...>]`",
        ));
    }
    let name_spec = header_rest[1];
    let base_name = split_generic_angle(name_spec).map_or(name_spec, |(b, _)| b);
    if !is_valid_ident(base_name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            format!("invalid schema identifier `{base_name}`"),
        ));
    }

    // Single-line form: `schema Pair<K, V> first:K second:V end`
    if header_rest.len() > 2 && header_rest.last() == Some(&"end") {
        let mut item_lines = Vec::new();
        item_lines.push((line_no, vec!["schema".to_string(), name_spec.to_string()]));
        for &fld in &header_rest[2..header_rest.len() - 1] {
            item_lines.push((line_no, vec![fld.to_string()]));
        }
        item_lines.push((line_no, vec!["end".to_string()]));
        *pos += 1;
        return Ok(TopItem {
            kind: SymbolKind::Schema,
            name: base_name.to_string(),
            is_pub,
            line: line_no,
            lines: item_lines,
        });
    }

    if header_rest.len() != 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            "invalid `schema` header (use multi-line `schema Name ... end` or inline `schema Name f1:T1 ... end`)",
        ));
    }

    let mut item_lines = vec![(
        line_no,
        header_rest.iter().map(|s| (*s).to_string()).collect(),
    )];
    *pos += 1;
    while *pos < lines.len() {
        let (fl, ref ft) = lines[*pos];
        item_lines.push((fl, ft.iter().map(|s| (*s).to_string()).collect()));
        *pos += 1;
        if ft[0] == "end" {
            return Ok(TopItem {
                kind: SymbolKind::Schema,
                name: base_name.to_string(),
                is_pub,
                line: line_no,
                lines: item_lines,
            });
        }
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::ParseError,
        mod_path,
        Some(line_no),
        format!("unclosed schema `{base_name}` (missing `end`)"),
    ))
}

fn parse_enum_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    header_rest: &[&str],
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    if header_rest.len() < 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::EnumDefinitionError,
            mod_path,
            Some(line_no),
            "expected `enum <Name>`",
        ));
    }
    let name = header_rest[1];
    if !is_valid_ident(name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::EnumDefinitionError,
            mod_path,
            Some(line_no),
            format!("invalid enum identifier `{name}`"),
        ));
    }

    // Inline brace form: `enum Token { num(f64) span(usize, usize) eof }`
    if header_rest.len() >= 4 && header_rest[2] == "{" && header_rest.last() == Some(&"}") {
        let mut item_lines = vec![(line_no, vec!["enum".to_string(), name.to_string()])];
        for &v in &header_rest[3..header_rest.len() - 1] {
            let cleaned = v.trim_end_matches(',').trim();
            if !cleaned.is_empty() {
                item_lines.push((line_no, vec![cleaned.to_string()]));
            }
        }
        item_lines.push((line_no, vec!["end".to_string()]));
        *pos += 1;
        return Ok(TopItem {
            kind: SymbolKind::Enum,
            name: name.to_string(),
            is_pub,
            line: line_no,
            lines: item_lines,
        });
    }

    // Multi-line brace form: `enum Token {` ... `}`
    let brace_mode = header_rest.len() == 3 && header_rest[2] == "{";
    if !brace_mode && header_rest.len() != 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::EnumDefinitionError,
            mod_path,
            Some(line_no),
            "invalid `enum` header (expected `enum <Name> ... end` or `enum <Name> { ... }`)",
        ));
    }

    let mut item_lines = vec![(line_no, vec!["enum".to_string(), name.to_string()])];
    *pos += 1;
    let terminator = if brace_mode { "}" } else { "end" };
    while *pos < lines.len() {
        let (vl, ref vt) = lines[*pos];
        if vt[0] == terminator {
            item_lines.push((vl, vec!["end".to_string()]));
            *pos += 1;
            return Ok(TopItem {
                kind: SymbolKind::Enum,
                name: name.to_string(),
                is_pub,
                line: line_no,
                lines: item_lines,
            });
        }
        item_lines.push((vl, vt.iter().map(|s| (*s).to_string()).collect()));
        *pos += 1;
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::EnumDefinitionError,
        mod_path,
        Some(line_no),
        format!("unclosed enum `{name}` (missing `{terminator}`)"),
    ))
}

fn parse_fn_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    header_rest: &[&str],
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    let parsed_hdr = parse_fn_header(line_no, header_rest).map_err(|mut e| {
        e.module = Some(mod_path.to_string());
        e
    })?;
    let base_name = split_generic_angle(&parsed_hdr.name_spec)
        .map_or(parsed_hdr.name_spec.as_str(), |(b, _)| b);
    if !is_valid_ident(base_name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            format!("invalid function identifier `{base_name}`"),
        ));
    }

    let mut item_lines = vec![(
        line_no,
        header_rest.iter().map(|s| (*s).to_string()).collect(),
    )];
    *pos += 1;
    let mut depth = 0usize;
    while *pos < lines.len() {
        let (bl, ref bt) = lines[*pos];
        item_lines.push((bl, bt.iter().map(|s| (*s).to_string()).collect()));
        *pos += 1;
        match bt[0] {
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match" => depth += 1,
            "end" => {
                if depth == 0 {
                    return Ok(TopItem {
                        kind: SymbolKind::Fn,
                        name: base_name.to_string(),
                        is_pub,
                        line: line_no,
                        lines: item_lines,
                    });
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::ParseError,
        mod_path,
        Some(line_no),
        format!("unclosed function `{base_name}` (missing `end`)"),
    ))
}

fn rewrite_type_with_scope(ty: &str, scope: &BTreeMap<String, (SymbolKind, String)>) -> String {
    if let Some(inner) = ty.strip_prefix("soa_ro<").and_then(|s| s.strip_suffix('>')) {
        let rewritten_inner = rewrite_schema_ref(inner.trim(), scope);
        return format!("soa_ro<{rewritten_inner}>");
    }
    if let Some(inner) = ty
        .strip_prefix("soa_mut<")
        .and_then(|s| s.strip_suffix('>'))
    {
        let rewritten_inner = rewrite_schema_ref(inner.trim(), scope);
        return format!("soa_mut<{rewritten_inner}>");
    }
    if let Some((SymbolKind::Enum, canonical)) = scope.get(ty) {
        return canonical.clone();
    }
    ty.to_string()
}

fn rewrite_schema_ref(schema_ref: &str, scope: &BTreeMap<String, (SymbolKind, String)>) -> String {
    if let Some((base, args)) = split_generic_angle(schema_ref) {
        if let Some((SymbolKind::Schema, canonical)) = scope.get(base) {
            return format!("{canonical}<{args}>");
        }
    } else if let Some((SymbolKind::Schema, canonical)) = scope.get(schema_ref) {
        return canonical.clone();
    }
    schema_ref.to_string()
}

fn rewrite_item(
    mod_path: &str,
    item: &TopItem,
    canonical: &str,
    scope: &BTreeMap<String, (SymbolKind, String)>,
) -> Result<String, FrontendError> {
    let mut out = String::new();
    match item.kind {
        SymbolKind::Schema => {
            let hdr = &item.lines[0].1;
            let new_name = match split_generic_angle(&hdr[1]) {
                Some((_, args)) => format!("{canonical}<{args}>"),
                None => canonical.to_string(),
            };
            out.push_str(&format!("schema {new_name}\n"));
            for (_, lt) in &item.lines[1..item.lines.len() - 1] {
                out.push_str("  ");
                out.push_str(&lt.join(" "));
                out.push('\n');
            }
            out.push_str("end\n");
        }
        SymbolKind::Enum => {
            out.push_str(&format!("enum {canonical}\n"));
            for (_, lt) in &item.lines[1..item.lines.len() - 1] {
                out.push_str("  ");
                out.push_str(&lt.join(" "));
                out.push('\n');
            }
            out.push_str("end\n");
        }
        SymbolKind::Fn => {
            let (hdr_line, ref hdr_toks_owned) = item.lines[0];
            let hdr_refs: Vec<&str> = hdr_toks_owned.iter().map(String::as_str).collect();
            let parsed_hdr = parse_fn_header(hdr_line, &hdr_refs)?;
            let new_name = match split_generic_angle(&parsed_hdr.name_spec) {
                Some((_, args)) => format!("{canonical}<{args}>"),
                None => canonical.to_string(),
            };
            let params_rewritten: Vec<String> = parsed_hdr
                .params
                .iter()
                .map(|(r, t)| format!("{r}:{}", rewrite_type_with_scope(t, scope)))
                .collect();
            let ret_rewritten = rewrite_type_with_scope(&parsed_hdr.ret_type, scope);
            let p_str = params_rewritten.join(" ");
            let p_sp = if p_str.is_empty() { "" } else { " " };
            out.push_str(&format!("fn {new_name}{p_sp}{p_str} -> {ret_rewritten}\n"));

            // Track local fn names for crisp `call` resolution.
            let fn_scope: HashMap<&str, &str> = scope
                .iter()
                .filter_map(|(k, (kind, can))| {
                    (*kind == SymbolKind::Fn).then_some((k.as_str(), can.as_str()))
                })
                .collect();
            let enum_scope: HashMap<&str, &str> = scope
                .iter()
                .filter_map(|(k, (kind, can))| {
                    (*kind == SymbolKind::Enum).then_some((k.as_str(), can.as_str()))
                })
                .collect();

            for (bl, bt) in &item.lines[1..item.lines.len() - 1] {
                let rewritten_line =
                    rewrite_body_line(mod_path, *bl, bt, scope, &fn_scope, &enum_scope)?;
                out.push_str("  ");
                out.push_str(&rewritten_line);
                out.push('\n');
            }
            out.push_str("end\n");
        }
    }
    Ok(out)
}

fn rewrite_body_line(
    mod_path: &str,
    line_no: usize,
    toks: &[String],
    scope: &BTreeMap<String, (SymbolKind, String)>,
    fn_scope: &HashMap<&str, &str>,
    enum_scope: &HashMap<&str, &str>,
) -> Result<String, FrontendError> {
    if toks.is_empty() {
        return Ok(String::new());
    }
    let mut out = toks.to_vec();

    // Rewrite enum name in `match %reg <EnumName>`.
    if out[0] == "match" && out.len() >= 3 {
        let ename = out[2].as_str();
        let Some(&can) = enum_scope.get(ename) else {
            return Err(FrontendError::in_module(
                FrontendErrorKind::UnknownSymbol,
                mod_path,
                Some(line_no),
                format!("unknown enum `{ename}` in `match` (import explicitly with `use` if defined in another module)"),
            ));
        };
        out[2] = can.to_string();
        return Ok(out.join(" "));
    }

    // Rewrite standalone `call <callee>[<args>] ...`
    if out[0] == "call" && out.len() >= 2 {
        out[1] = rewrite_callee_token(mod_path, line_no, &out[1], fn_scope)?;
        return Ok(out.join(" "));
    }

    // Rewrite `var %r:<ty> = <rhs...>`
    if out[0] == "var" && out.len() >= 4 && out[2] == "=" {
        if let Some((r, ty)) = out[1].split_once(':') {
            out[1] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
        }
        if out[3] == "enum_make" && out.len() >= 5 {
            out[4] = rewrite_enum_make_target(mod_path, line_no, &out[4], enum_scope)?;
        }
        return Ok(out.join(" "));
    }

    // Rewrite `set %r = enum_make <Enum>::<Variant> ...`
    if out[0] == "set" && out.len() >= 5 && out[2] == "=" && out[3] == "enum_make" {
        out[4] = rewrite_enum_make_target(mod_path, line_no, &out[4], enum_scope)?;
        return Ok(out.join(" "));
    }

    // Rewrite `%r:<ty> = <rhs...>`
    if out[0].starts_with('%') && out.len() >= 3 && out[1] == "=" {
        if let Some((r, ty)) = out[0].split_once(':') {
            out[0] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
        }
        if out[2] == "call" && out.len() >= 4 {
            out[3] = rewrite_callee_token(mod_path, line_no, &out[3], fn_scope)?;
        } else if out[2] == "enum_make" && out.len() >= 4 {
            out[3] = rewrite_enum_make_target(mod_path, line_no, &out[3], enum_scope)?;
        }
        return Ok(out.join(" "));
    }

    Ok(out.join(" "))
}

fn rewrite_callee_token(
    mod_path: &str,
    line_no: usize,
    tok: &str,
    fn_scope: &HashMap<&str, &str>,
) -> Result<String, FrontendError> {
    let (base, type_args) = match split_generic_angle(tok) {
        Some((b, a)) => (b, Some(a)),
        None => (tok, None),
    };
    let Some(&can) = fn_scope.get(base) else {
        return Err(FrontendError::in_module(
            FrontendErrorKind::UnknownSymbol,
            mod_path,
            Some(line_no),
            format!(
                "call to unknown function `{base}` (import explicitly with `use` if defined in another module)"
            ),
        ));
    };
    Ok(match type_args {
        Some(a) => format!("{can}<{a}>"),
        None => can.to_string(),
    })
}

fn rewrite_enum_make_target(
    mod_path: &str,
    line_no: usize,
    tok: &str,
    enum_scope: &HashMap<&str, &str>,
) -> Result<String, FrontendError> {
    let Some((ename, rest)) = tok.split_once("::") else {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(line_no),
            format!("invalid `enum_make` target `{tok}` (expected `<Enum>::<Variant>`)"),
        ));
    };
    let Some(&can) = enum_scope.get(ename) else {
        return Err(FrontendError::in_module(
            FrontendErrorKind::UnknownSymbol,
            mod_path,
            Some(line_no),
            format!(
                "unknown enum `{ename}` in `enum_make` (import explicitly with `use` if defined in another module)"
            ),
        ));
    };
    Ok(format!("{can}::{rest}"))
}
