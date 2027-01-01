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
use std::path::{Path, PathBuf};

use super::n3::GeneratedExterns;
use crate::sys::ast::{is_valid_ident, ExternFnDecl};
use crate::sys::frontend::cfg_const::{strip_cfg_blocks, CfgEnv};
use crate::sys::frontend::{
    is_closure_opener, lex_frontend_lines, parse_fn_header, parse_fn_ptr_type, split_array_type,
    split_generic_angle, split_top_level_commas, tokenize_frontend_line, FrontendError,
    FrontendErrorKind,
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

impl FsModuleLoader {
    fn load_file(&self, mod_path: &str) -> Result<(PathBuf, String), FrontendError> {
        let segments = parse_module_path(mod_path, None)?;
        let mut candidate = self.root_dir.clone();
        for seg in segments {
            candidate.push(seg);
        }
        let direct = candidate.with_extension("noe");
        let nested = candidate.join("mod.noe");
        let path = if direct.is_file() {
            direct
        } else if nested.is_file() {
            nested
        } else {
            return Err(FrontendError::new(
                FrontendErrorKind::ModuleNotFound,
                format!(
                    "module `{mod_path}` not found (searched `{}` and `{}`)",
                    direct.display(),
                    nested.display()
                ),
            ));
        };
        let src = fs::read_to_string(&path).map_err(|e| {
            FrontendError::new(
                FrontendErrorKind::ModuleNotFound,
                format!(
                    "failed to read module `{mod_path}` from `{}`: {e}",
                    path.display()
                ),
            )
        })?;
        Ok((path, src))
    }
}

impl ModuleLoader for FsModuleLoader {
    fn load_module(&self, mod_path: &str) -> Result<String, FrontendError> {
        self.load_file(mod_path).map(|(_, src)| src)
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
    Struct,
    Interface,
    Const,
    ConstTable,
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

impl TopItem {
    fn is_extern(&self) -> bool {
        self.lines[0].1[0] == "extern"
    }
}

#[derive(Debug, Clone)]
struct ImplItem {
    start_line: usize,
    end_line: usize,
    interface_name: String,
    target_type: String,
    /// Each method is stored as its full `fn ... end` lines.
    methods: Vec<Vec<(usize, Vec<String>)>>,
}

#[derive(Debug, Clone)]
struct LinkedExtern {
    line: usize,
    abi: ExternFnDecl,
    text: String,
}

#[derive(Debug, Clone)]
struct ParsedModule {
    externs: Vec<LinkedExtern>,
    uses: Vec<UseDecl>,
    cells: Vec<(usize, String)>,
    items: Vec<TopItem>,
    impls: Vec<ImplItem>,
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

/// Resolves all transitive `use` imports starting from `(entry_module, entry_src)` under
/// [`CfgEnv::host`], checks visibility & acyclicity, deduplicates diamond imports, and emits
/// a single flattened extended-`!N2` source with scoped canonical symbol names.
pub fn resolve_modules(
    entry_module: &str,
    entry_src: &str,
    loader: &dyn ModuleLoader,
) -> Result<String, FrontendError> {
    resolve_modules_with_cfg(entry_module, entry_src, loader, &CfgEnv::host())
}

/// Resolves all transitive `use` imports starting from `(entry_module, entry_src)` under an
/// explicit [`CfgEnv`], stripping inactive `cfg` blocks per module BEFORE parsing `use`/items.
pub fn resolve_modules_with_cfg(
    entry_module: &str,
    entry_src: &str,
    loader: &dyn ModuleLoader,
    cfg: &CfgEnv,
) -> Result<String, FrontendError> {
    let mut input = ResolverInput::Unmapped(loader);
    resolve_project(entry_module, entry_src, &mut input, cfg).map(|m| m.text)
}

type Origin = Option<(PathBuf, usize)>;

/// The canonical IR and the original source location of each emitted line. The
/// synthetic header and separators of linked IR have no source location.
#[derive(Default)]
pub(in crate::sys) struct MappedModule {
    pub(in crate::sys) text: String,
    pub(in crate::sys) origins: Vec<Origin>,
    pub(in crate::sys) linked: bool,
}

pub(in crate::sys) struct LocatedFrontendError {
    pub(in crate::sys) path: PathBuf,
    pub(in crate::sys) error: FrontendError,
}

struct FileOrigin {
    path: PathBuf,
    /// Identity for source already in N2; otherwise lowered N2 -> original N3.
    lines: Option<Vec<usize>>,
    generated: GeneratedExterns,
}

impl FileOrigin {
    fn source_line(&self, line: usize) -> Option<usize> {
        match &self.lines {
            Some(lines) => lines.get(line.checked_sub(1)?).copied(),
            None => Some(line),
        }
    }
}

enum ResolverInput<'a> {
    Unmapped(&'a dyn ModuleLoader),
    Files {
        loader: FsModuleLoader,
        sources: BTreeMap<String, FileOrigin>,
    },
}

impl ResolverInput<'_> {
    fn load(&mut self, module: &str) -> Result<String, FrontendError> {
        match self {
            Self::Unmapped(loader) => loader.load_module(module),
            Self::Files { loader, sources } => {
                let (path, src) = loader.load_file(module)?;
                // Record the actual path before lowering; a lowering error is already in original coordinates.
                sources.insert(
                    module.to_owned(),
                    FileOrigin {
                        path,
                        lines: None,
                        generated: GeneratedExterns::new(),
                    },
                );
                Ok(src)
            }
        }
    }

    fn source(&self, module: &str) -> Option<&FileOrigin> {
        match self {
            Self::Files { sources, .. } => sources.get(module),
            Self::Unmapped(_) => None,
        }
    }
}

impl MappedModule {
    fn push(
        &mut self,
        text: &str,
        source: Option<&FileOrigin>,
        lines: impl Iterator<Item = usize>,
    ) {
        self.text.push_str(text);
        self.text.push('\n');
        if let Some(source) = source {
            let before = self.origins.len();
            self.origins
                .extend(lines.map(|l| source.source_line(l).map(|l| (source.path.clone(), l))));
            debug_assert_eq!(self.origins.len() - before, text.lines().count());
            // Rewritten top-level items end in a newline; the extra newline separates them.
            if text.ends_with('\n') {
                self.origins.push(None);
            }
        }
    }
}

pub(in crate::sys) fn resolve_n3_files_with_origins(
    entry: &Path,
    src: &str,
) -> Result<MappedModule, LocatedFrontendError> {
    let (lowered, generated) =
        super::n3::lower_n3_for_resolver(src).map_err(|error| LocatedFrontendError {
            path: entry.to_owned(),
            error,
        })?;
    // Inspect canonical top-level imports, not raw comments or whitespace.
    if !lowered.n2_source.lines().any(|l| l.starts_with("use ")) {
        return Ok(MappedModule {
            text: lowered.n2_source,
            origins: lowered
                .line_map
                .into_iter()
                .map(|l| Some((entry.to_owned(), l)))
                .collect(),
            linked: false,
        });
    }
    let root_name = entry.file_stem().and_then(|s| s.to_str()).unwrap_or("main");
    let mut input = ResolverInput::Files {
        loader: FsModuleLoader::new(entry.parent().unwrap_or_else(|| Path::new("."))),
        sources: BTreeMap::from([(
            root_name.to_owned(),
            FileOrigin {
                path: entry.to_owned(),
                lines: Some(lowered.line_map),
                generated,
            },
        )]),
    };
    resolve_project(root_name, &lowered.n2_source, &mut input, &CfgEnv::host()).map_err(
        |mut error| {
            let source = error.module.as_deref().and_then(|m| input.source(m));
            let path = source.map_or_else(|| entry.to_owned(), |s| s.path.clone());
            if let Some(source) = source {
                error.line = error.line.and_then(|l| source.source_line(l));
            }
            LocatedFrontendError { path, error }
        },
    )
}

fn resolve_project(
    entry_module: &str,
    entry_src: &str,
    input: &mut ResolverInput<'_>,
    cfg: &CfgEnv,
) -> Result<MappedModule, FrontendError> {
    let mut visiting: Vec<String> = Vec::new();
    let mut resolved: BTreeMap<String, ResolvedModule> = BTreeMap::new();
    let mut topo_order: Vec<String> = Vec::new();

    resolve_dfs(
        entry_module,
        Some(entry_src),
        true,
        input,
        cfg,
        &mut visiting,
        &mut resolved,
        &mut topo_order,
    )?;

    // Global canonical collision check & cell deduplication check.
    let mut global_cells: HashSet<String> = HashSet::new();
    let mut emitted_cells = MappedModule::default();
    // A runtime ABI name is global only in the *output*, never in module lookup.
    // Topological order chooses a reproducible first real origin for shared declarations.
    let mut abi = BTreeMap::new();
    for module in &topo_order {
        for decl in &resolved[module].parsed.externs {
            intern_generated_extern(&mut abi, module, decl)?;
        }
    }
    let mut global_names: HashSet<String> = abi.keys().map(|s| (*s).to_owned()).collect();
    let mut emitted_externs = MappedModule::default();
    for (module, decl) in abi.into_values() {
        emitted_externs.push(&decl.text, input.source(module), std::iter::once(decl.line));
    }
    let mut emitted_consts = MappedModule::default();
    let mut emitted_schemas = MappedModule::default();
    let mut emitted_enums = MappedModule::default();
    let mut emitted_structs = MappedModule::default();
    let mut emitted_interfaces = MappedModule::default();
    let mut emitted_impls = MappedModule::default();
    let mut emitted_fns = MappedModule::default();

    for mod_name in &topo_order {
        let rmod = &resolved[mod_name];
        let source = input.source(mod_name);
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
            emitted_cells.push(cell, source, std::iter::once(*line_no));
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
            let rewritten = rewrite_item(mod_name, item, canonical, &rmod.local_scope)
                .map_err(|e| with_module(e, mod_name))?;
            let group = match item.kind {
                SymbolKind::Const | SymbolKind::ConstTable => &mut emitted_consts,
                SymbolKind::Schema => &mut emitted_schemas,
                SymbolKind::Enum => &mut emitted_enums,
                SymbolKind::Struct => &mut emitted_structs,
                SymbolKind::Interface => &mut emitted_interfaces,
                SymbolKind::Fn => &mut emitted_fns,
            };
            group.push(&rewritten, source, item.lines.iter().map(|(l, _)| *l));
        }

        for imp in &rmod.parsed.impls {
            let rewritten = rewrite_impl_item(mod_name, imp, &rmod.local_scope)
                .map_err(|e| with_module(e, mod_name))?;
            let lines = std::iter::once(imp.start_line)
                .chain(imp.methods.iter().flatten().map(|(l, _)| *l))
                .chain(std::iter::once(imp.end_line));
            emitted_impls.push(&rewritten, source, lines);
        }
    }

    let mut out = MappedModule {
        text: String::from("!N2\n"),
        origins: vec![None],
        linked: true,
    };
    for group in [
        emitted_cells,
        emitted_consts,
        emitted_schemas,
        emitted_enums,
        emitted_structs,
        emitted_interfaces,
        emitted_impls,
        emitted_externs,
        emitted_fns,
    ] {
        out.text.push_str(&group.text);
        out.origins.extend(group.origins);
    }
    Ok(out)
}

fn intern_generated_extern<'a>(
    abi: &mut BTreeMap<&'a str, (&'a str, &'a LinkedExtern)>,
    module: &'a str,
    decl: &'a LinkedExtern,
) -> Result<(), FrontendError> {
    let name = decl.abi.name.as_str();
    if let Some((_, previous)) = abi.get(name) {
        if previous.abi != decl.abi {
            return Err(FrontendError::in_module(
                FrontendErrorKind::DuplicateSymbol,
                module,
                Some(decl.line),
                format!("incompatible runtime ABI declarations for `{name}`"),
            ));
        }
    } else {
        abi.insert(name, (module, decl));
    }
    Ok(())
}

fn with_module(mut error: FrontendError, module: &str) -> FrontendError {
    error.module.get_or_insert_with(|| module.to_owned());
    error
}

#[allow(clippy::too_many_arguments)]
fn resolve_dfs(
    mod_path: &str,
    inline_src: Option<&str>,
    is_root: bool,
    input: &mut ResolverInput<'_>,
    cfg: &CfgEnv,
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

    let loaded_src = match inline_src {
        Some(s) => s.to_string(),
        None => input.load(mod_path)?,
    };
    let raw_src = if super::n3::is_n3_source(&loaded_src) {
        if let ResolverInput::Files { sources, .. } = input {
            let (out, generated) = super::n3::lower_n3_for_resolver(&loaded_src)
                .map_err(|e| with_module(e, mod_path))?;
            let source = sources
                .get_mut(mod_path)
                .expect("file source recorded before lowering");
            source.lines = Some(out.line_map);
            source.generated = generated;
            out.n2_source
        } else {
            super::n3::lower_n3_to_n2(&loaded_src).map_err(|e| with_module(e, mod_path))?
        }
    } else {
        loaded_src
    };
    let src = strip_cfg_blocks(&raw_src, cfg).map_err(|mut e| {
        if e.module.is_none() {
            e.module = Some(mod_path.to_string());
        }
        e
    })?;
    let parsed = parse_module(mod_path, &src, input.source(mod_path).map(|s| &s.generated))
        .map_err(|e| with_module(e, mod_path))?;

    visiting.push(mod_path.to_string());

    // First register all locally declared items into local_scope and exports.
    let mut local_scope: BTreeMap<String, (SymbolKind, String)> = BTreeMap::new();
    let mut exports: BTreeMap<String, ExportEntry> = BTreeMap::new();

    for item in &parsed.items {
        // Typed extern declarations already name their global C-ABI symbol.
        // Unlike normal functions, they must never acquire a module prefix.
        let canonical = if item.is_extern() {
            item.name.clone()
        } else {
            canonical_symbol_name(mod_path, &item.name, is_root)
        };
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

    for decl in &parsed.externs {
        let name = &decl.abi.name;
        if local_scope
            .insert(name.clone(), (SymbolKind::Fn, name.clone()))
            .is_some()
        {
            return Err(FrontendError::in_module(
                FrontendErrorKind::DuplicateSymbol,
                mod_path,
                Some(decl.line),
                format!("duplicate top-level declaration `{name}`"),
            ));
        }
        // Deliberately no entry in exports, including for explicit re-exports.
    }

    // Resolve each explicit `use` dependency (recursively via DFS).
    for u in &parsed.uses {
        resolve_dfs(
            &u.mod_path,
            None,
            false,
            input,
            cfg,
            visiting,
            resolved,
            topo_order,
        )
        .map_err(|mut e| {
            if matches!(input, ResolverInput::Files { .. })
                && e.line.is_none()
                && matches!(
                    e.kind,
                    FrontendErrorKind::ModuleNotFound | FrontendErrorKind::ImportCycle
                )
            {
                e.module = Some(mod_path.to_owned());
                e.line = Some(u.line);
            }
            e
        })?;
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

fn parse_module(
    mod_path: &str,
    src: &str,
    generated: Option<&GeneratedExterns>,
) -> Result<ParsedModule, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            Some(lines.first().map_or(1, |x| x.0)),
            "expected `!N2` header on first active line",
        ));
    }

    let mut externs = Vec::new();
    let mut uses = Vec::new();
    let mut cells = Vec::new();
    let mut items = Vec::new();
    let mut impls = Vec::new();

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
                    "`pub` must be followed by `fn`, `schema`, `enum`, `struct`, `interface`, `const`, `const_table`, `const_bytes`, or `use`",
                ));
            }
            (true, &toks[1..])
        } else {
            (false, toks.as_slice())
        };

        let marked = generated.and_then(|g| g.get(&line_no));
        match rest[0] {
            "extern" if !is_pub && marked.is_some() => {
                let text = rest.join(" ");
                if marked != Some(&text) {
                    return Err(FrontendError::in_module(
                        FrontendErrorKind::ParseError,
                        mod_path,
                        Some(line_no),
                        "inconsistent generated runtime declaration",
                    ));
                }
                let abi = crate::sys::parser::parse_extern_fn(line_no, rest, &[]).map_err(|e| {
                    FrontendError::in_module(
                        FrontendErrorKind::ParseError,
                        mod_path,
                        Some(line_no),
                        e.message,
                    )
                })?;
                externs.push(LinkedExtern {
                    line: line_no,
                    abi,
                    text,
                });
                pos += 1;
            }
            "use" => {
                uses.push(parse_use_decl(mod_path, line_no, is_pub, rest)?);
                pos += 1;
            }
            "const" => {
                let item =
                    parse_const_item(mod_path, &lines, &mut pos, is_pub, rest, SymbolKind::Const)?;
                items.push(item);
            }
            "const_table" | "const_bytes" => {
                let item = parse_const_item(
                    mod_path,
                    &lines,
                    &mut pos,
                    is_pub,
                    rest,
                    SymbolKind::ConstTable,
                )?;
                items.push(item);
            }
            "schema" => {
                let item = parse_schema_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "enum" => {
                let item = parse_enum_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "struct" => {
                let item = parse_struct_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "interface" => {
                let item = parse_interface_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "impl" => {
                if is_pub {
                    return Err(FrontendError::in_module(
                        FrontendErrorKind::ParseError,
                        mod_path,
                        Some(line_no),
                        "`impl` blocks do not take `pub`",
                    ));
                }
                let imp = parse_impl_item(mod_path, &lines, &mut pos, rest)?;
                impls.push(imp);
            }
            "fn" => {
                let item = parse_fn_item(mod_path, &lines, &mut pos, is_pub, rest)?;
                items.push(item);
            }
            "extern" if generated.is_none() => {
                // Preserve the legacy unmapped matrix/loader contract. A mapped
                // file check only accepts the generated declaration arm above.
                // The canonical N2 parser validates the full typed signature.
                // Only register the function name for module symbol resolution.
                if is_pub || rest.len() < 5 || rest[1] != "fn" || !is_valid_ident(rest[2]) {
                    return Err(FrontendError::in_module(
                        FrontendErrorKind::ParseError,
                        mod_path,
                        Some(line_no),
                        "invalid typed extern function declaration",
                    ));
                }
                items.push(TopItem {
                    kind: SymbolKind::Fn,
                    name: rest[2].to_string(),
                    is_pub: false,
                    line: line_no,
                    lines: vec![(line_no, rest.iter().map(|s| (*s).to_string()).collect())],
                });
                pos += 1;
            }
            other => {
                let legacy_extern = if generated.is_none() {
                    ", `extern fn`"
                } else {
                    ""
                };
                return Err(FrontendError::in_module(
                    FrontendErrorKind::ParseError,
                    mod_path,
                    Some(line_no),
                    format!(
                        "unexpected top-level token `{other}` (expected `use`, `[pub] fn`{legacy_extern}, `[pub] schema`, `[pub] enum`, `[pub] struct`, `[pub] interface`, `impl`, `[pub] const*`, or `~...`)"
                    ),
                ));
            }
        }
    }

    if generated.is_some_and(|g| g.len() != externs.len()) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ParseError,
            mod_path,
            None,
            "missing generated runtime declaration",
        ));
    }
    Ok(ParsedModule {
        externs,
        uses,
        cells,
        items,
        impls,
    })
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

fn parse_const_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    rest: &[&str],
    kind: SymbolKind,
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    if rest.len() < 4 || rest[2] != "=" {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ConstError,
            mod_path,
            Some(line_no),
            format!("invalid `{}` declaration syntax", rest[0]),
        ));
    }
    let name = rest[1].split_once(':').map_or(rest[1], |(n, _)| n);
    if !is_valid_ident(name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::ConstError,
            mod_path,
            Some(line_no),
            format!("invalid constant identifier `{name}`"),
        ));
    }

    *pos += 1;
    let mut joined_toks: Vec<String> = rest.iter().map(|s| (*s).to_string()).collect();

    // Support multi-line `const_table NAME:T = [\n  ...\n]` by normalizing to a single `[...]` token.
    if rest[0] == "const_table" && rest[3].starts_with('[') && !rest.last().unwrap().ends_with(']')
    {
        let mut buf = rest[3..].join(" ");
        let mut closed = false;
        while *pos < lines.len() {
            let (_, ref next_toks) = lines[*pos];
            *pos += 1;
            buf.push(' ');
            buf.push_str(&next_toks.join(" "));
            if next_toks.last().is_some_and(|t| t.ends_with(']')) {
                closed = true;
                break;
            }
        }
        if !closed {
            return Err(FrontendError::in_module(
                FrontendErrorKind::ConstError,
                mod_path,
                Some(line_no),
                format!("unclosed `const_table {name}` initializer (missing `]`)"),
            ));
        }
        joined_toks.truncate(3);
        joined_toks.push(buf);
    }

    Ok(TopItem {
        kind,
        name: name.to_string(),
        is_pub,
        line: line_no,
        lines: vec![(line_no, joined_toks)],
    })
}

fn parse_struct_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    header_rest: &[&str],
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    if header_rest.len() < 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::StructDefinitionError,
            mod_path,
            Some(line_no),
            "expected `struct <Name>`",
        ));
    }
    let name = header_rest[1];
    if !is_valid_ident(name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::StructDefinitionError,
            mod_path,
            Some(line_no),
            format!("invalid struct identifier `{name}`"),
        ));
    }

    if header_rest.len() > 2 && header_rest.last() == Some(&"end") {
        let mut item_lines = vec![(line_no, vec!["struct".to_string(), name.to_string()])];
        for &fld in &header_rest[2..header_rest.len() - 1] {
            item_lines.push((line_no, vec![fld.to_string()]));
        }
        item_lines.push((line_no, vec!["end".to_string()]));
        *pos += 1;
        return Ok(TopItem {
            kind: SymbolKind::Struct,
            name: name.to_string(),
            is_pub,
            line: line_no,
            lines: item_lines,
        });
    }

    if header_rest.len() != 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::StructDefinitionError,
            mod_path,
            Some(line_no),
            format!("invalid `struct` header for `{name}`"),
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
                kind: SymbolKind::Struct,
                name: name.to_string(),
                is_pub,
                line: line_no,
                lines: item_lines,
            });
        }
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::StructDefinitionError,
        mod_path,
        Some(line_no),
        format!("unclosed struct `{name}` (missing `end`)"),
    ))
}

fn parse_interface_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    is_pub: bool,
    header_rest: &[&str],
) -> Result<TopItem, FrontendError> {
    let line_no = lines[*pos].0;
    if header_rest.len() != 2 {
        return Err(FrontendError::in_module(
            FrontendErrorKind::InterfaceViolation,
            mod_path,
            Some(line_no),
            "syntax: `interface <Name>` ... `end`",
        ));
    }
    let name = header_rest[1];
    if !is_valid_ident(name) {
        return Err(FrontendError::in_module(
            FrontendErrorKind::InterfaceViolation,
            mod_path,
            Some(line_no),
            format!("invalid interface identifier `{name}`"),
        ));
    }

    let mut item_lines = vec![(
        line_no,
        header_rest.iter().map(|s| (*s).to_string()).collect(),
    )];
    *pos += 1;
    while *pos < lines.len() {
        let (ml, ref mt) = lines[*pos];
        item_lines.push((ml, mt.iter().map(|s| (*s).to_string()).collect()));
        *pos += 1;
        if mt[0] == "end" {
            return Ok(TopItem {
                kind: SymbolKind::Interface,
                name: name.to_string(),
                is_pub,
                line: line_no,
                lines: item_lines,
            });
        }
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::InterfaceViolation,
        mod_path,
        Some(line_no),
        format!("unclosed interface `{name}` (missing `end`)"),
    ))
}

fn parse_impl_item(
    mod_path: &str,
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    header_rest: &[&str],
) -> Result<ImplItem, FrontendError> {
    let line_no = lines[*pos].0;
    if header_rest.len() != 4 || header_rest[2] != "for" {
        return Err(FrontendError::in_module(
            FrontendErrorKind::InterfaceViolation,
            mod_path,
            Some(line_no),
            "syntax: `impl <Interface> for <ConcreteType>` ... `end`",
        ));
    }
    let interface_name = header_rest[1].to_string();
    let target_type = header_rest[3].to_string();
    *pos += 1;

    let mut methods = Vec::new();
    while *pos < lines.len() {
        let (ml, ref mt) = lines[*pos];
        if mt[0] == "end" {
            *pos += 1;
            return Ok(ImplItem {
                start_line: line_no,
                end_line: ml,
                interface_name,
                target_type,
                methods,
            });
        }
        if mt[0] != "fn" {
            return Err(FrontendError::in_module(
                FrontendErrorKind::InterfaceViolation,
                mod_path,
                Some(ml),
                format!(
                    "expected `fn` method or `end` inside `impl {interface_name} for {target_type}`, found `{}`",
                    mt[0]
                ),
            ));
        }
        let m_item = parse_fn_item(mod_path, lines, pos, false, mt)?;
        methods.push(m_item.lines);
    }
    Err(FrontendError::in_module(
        FrontendErrorKind::InterfaceViolation,
        mod_path,
        Some(line_no),
        format!("unclosed `impl {interface_name} for {target_type}` (missing `end`)"),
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
        if bt[0] == "end" {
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
        } else if matches!(
            bt[0],
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) || is_closure_opener(bt)
        {
            depth += 1;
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
    let t = ty.trim();
    if let Some(inner) = t.strip_prefix("soa_ro<").and_then(|s| s.strip_suffix('>')) {
        let rewritten_inner = rewrite_schema_ref(inner.trim(), scope);
        return format!("soa_ro<{rewritten_inner}>");
    }
    if let Some(inner) = t.strip_prefix("soa_mut<").and_then(|s| s.strip_suffix('>')) {
        let rewritten_inner = rewrite_schema_ref(inner.trim(), scope);
        return format!("soa_mut<{rewritten_inner}>");
    }
    if let Some(inner) = t.strip_prefix("dyn<").and_then(|s| s.strip_suffix('>')) {
        let iname = inner.trim();
        let rewritten = match scope.get(iname) {
            Some((SymbolKind::Interface, canonical)) => canonical.as_str(),
            _ => iname,
        };
        return format!("dyn<{rewritten}>");
    }
    if let Some((elem, len)) = split_array_type(t) {
        let new_elem = rewrite_type_with_scope(elem, scope);
        let new_len = match scope.get(len.trim()) {
            Some((SymbolKind::Const, canonical)) => canonical.as_str(),
            _ => len.trim(),
        };
        return format!("[{new_elem}; {new_len}]");
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        let new_params: Vec<String> = params
            .iter()
            .map(|p| rewrite_type_with_scope(p, scope))
            .collect();
        let new_ret = rewrite_type_with_scope(&ret, scope);
        return format!("fn({}) -> {new_ret}", new_params.join(", "));
    }
    if let Some((SymbolKind::Enum | SymbolKind::Struct | SymbolKind::Interface, canonical)) =
        scope.get(t)
    {
        return canonical.clone();
    }
    t.to_string()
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

fn rewrite_generic_params_with_scope(
    raw_params: &str,
    scope: &BTreeMap<String, (SymbolKind, String)>,
) -> String {
    let parts = split_top_level_commas(raw_params);
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        if let Some((tp, bounds)) = part.split_once(':') {
            let new_bounds: Vec<String> = bounds
                .split('+')
                .map(|b| {
                    let bt = b.trim();
                    match scope.get(bt) {
                        Some((SymbolKind::Interface, canonical)) => canonical.clone(),
                        _ => bt.to_string(),
                    }
                })
                .collect();
            out.push(format!("{}:{}", tp.trim(), new_bounds.join("+")));
        } else {
            out.push(part.trim().to_string());
        }
    }
    out.join(", ")
}

fn rewrite_const_operand(tok: &str, scope: &BTreeMap<String, (SymbolKind, String)>) -> String {
    if let Some((SymbolKind::Const, canonical)) = scope.get(tok) {
        canonical.clone()
    } else {
        tok.to_string()
    }
}

fn rewrite_item(
    mod_path: &str,
    item: &TopItem,
    canonical: &str,
    scope: &BTreeMap<String, (SymbolKind, String)>,
) -> Result<String, FrontendError> {
    let mut out = String::new();
    match item.kind {
        SymbolKind::Const => {
            let toks = &item.lines[0].1;
            let ty_suffix = toks[1]
                .split_once(':')
                .map(|(_, ty)| format!(":{ty}"))
                .unwrap_or_default();
            let rhs = rewrite_const_operand(&toks[3], scope);
            out.push_str(&format!("const {canonical}{ty_suffix} = {rhs}\n"));
        }
        SymbolKind::ConstTable => {
            let toks = &item.lines[0].1;
            let kw = &toks[0];
            let ty_suffix = toks[1]
                .split_once(':')
                .map(|(_, ty)| format!(":{ty}"))
                .unwrap_or_default();
            let rhs = if kw == "const_table" {
                if let Some(inner) = toks[3].strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    let elems: Vec<String> = if inner.trim().is_empty() {
                        Vec::new()
                    } else {
                        split_top_level_commas(inner)
                            .into_iter()
                            .map(|e| rewrite_const_operand(e.trim(), scope))
                            .collect()
                    };
                    format!("[{}]", elems.join(", "))
                } else {
                    toks[3].clone()
                }
            } else {
                toks[3].clone()
            };
            out.push_str(&format!("{kw} {canonical}{ty_suffix} = {rhs}\n"));
        }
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
                let rewritten_toks: Vec<String> = lt
                    .iter()
                    .map(|v| rewrite_enum_variant_spec(v, scope))
                    .collect();
                out.push_str("  ");
                out.push_str(&rewritten_toks.join(" "));
                out.push('\n');
            }
            out.push_str("end\n");
        }
        SymbolKind::Struct => {
            out.push_str(&format!("struct {canonical}\n"));
            for (_, lt) in &item.lines[1..item.lines.len() - 1] {
                let rewritten: Vec<String> = lt
                    .iter()
                    .map(|tok| match tok.split_once(':') {
                        Some((fname, fty)) => {
                            format!("{fname}:{}", rewrite_type_with_scope(fty, scope))
                        }
                        None => tok.clone(),
                    })
                    .collect();
                out.push_str("  ");
                out.push_str(&rewritten.join(" "));
                out.push('\n');
            }
            out.push_str("end\n");
        }
        SymbolKind::Interface => {
            out.push_str(&format!("interface {canonical}\n"));
            for (ml, mt) in &item.lines[1..item.lines.len() - 1] {
                let refs: Vec<&str> = mt.iter().map(String::as_str).collect();
                let parsed = parse_fn_header(*ml, &refs)?;
                let params_rewritten: Vec<String> = parsed
                    .params
                    .iter()
                    .map(|(r, t)| {
                        let new_t = if t.trim() == "Self" {
                            "Self".to_string()
                        } else {
                            rewrite_type_with_scope(t, scope)
                        };
                        format!("{r}:{new_t}")
                    })
                    .collect();
                let ret_rewritten = if parsed.ret_type.trim() == "Self" {
                    "Self".to_string()
                } else {
                    rewrite_type_with_scope(&parsed.ret_type, scope)
                };
                let p_str = params_rewritten.join(" ");
                let p_sp = if p_str.is_empty() { "" } else { " " };
                out.push_str(&format!(
                    "  fn {}{p_sp}{p_str} -> {ret_rewritten}\n",
                    parsed.name_spec
                ));
            }
            out.push_str("end\n");
        }
        SymbolKind::Fn => {
            if item.is_extern() {
                out.push_str(&item.lines[0].1.join(" "));
                out.push('\n');
            } else {
                let fn_str = rewrite_fn_lines(mod_path, &item.lines, Some(canonical), scope, "")?;
                out.push_str(&fn_str);
            }
        }
    }
    Ok(out)
}

fn rewrite_enum_variant_spec(spec: &str, scope: &BTreeMap<String, (SymbolKind, String)>) -> String {
    let trimmed = spec.trim_end_matches(',');
    let has_comma = spec.ends_with(',');
    let rewritten = if let Some(open) = trimmed.find('(') {
        if trimmed.ends_with(')') {
            let vname = &trimmed[..open];
            let inner = &trimmed[open + 1..trimmed.len() - 1];
            let fields: Vec<String> = if inner.trim().is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
                    .into_iter()
                    .map(|p| rewrite_type_with_scope(p.trim(), scope))
                    .collect()
            };
            format!("{vname}({})", fields.join(", "))
        } else {
            trimmed.to_string()
        }
    } else {
        trimmed.to_string()
    };
    if has_comma {
        format!("{rewritten},")
    } else {
        rewritten
    }
}

fn rewrite_impl_item(
    mod_path: &str,
    imp: &ImplItem,
    scope: &BTreeMap<String, (SymbolKind, String)>,
) -> Result<String, FrontendError> {
    let iface_can = match scope.get(&imp.interface_name) {
        Some((SymbolKind::Interface, canonical)) => canonical.clone(),
        _ => imp.interface_name.clone(),
    };
    let target_can = rewrite_type_with_scope(&imp.target_type, scope);
    let mut out = String::new();
    out.push_str(&format!("impl {iface_can} for {target_can}\n"));
    for m_lines in &imp.methods {
        let m_str = rewrite_fn_lines(mod_path, m_lines, None, scope, "  ")?;
        out.push_str(&m_str);
    }
    out.push_str("end\n");
    Ok(out)
}

fn rewrite_fn_lines(
    mod_path: &str,
    fn_lines: &[(usize, Vec<String>)],
    canonical_name: Option<&str>,
    scope: &BTreeMap<String, (SymbolKind, String)>,
    indent: &str,
) -> Result<String, FrontendError> {
    let (hdr_line, ref hdr_toks_owned) = fn_lines[0];
    let hdr_refs: Vec<&str> = hdr_toks_owned.iter().map(String::as_str).collect();
    let parsed_hdr = parse_fn_header(hdr_line, &hdr_refs)?;
    let (has_generics, new_name) = match split_generic_angle(&parsed_hdr.name_spec) {
        Some((base, args)) => {
            let can = canonical_name.unwrap_or(base);
            let rewritten_args = rewrite_generic_params_with_scope(args, scope);
            (true, format!("{can}<{rewritten_args}>"))
        }
        None => (
            false,
            canonical_name
                .map(str::to_string)
                .unwrap_or_else(|| parsed_hdr.name_spec.clone()),
        ),
    };
    let params_rewritten: Vec<String> = parsed_hdr
        .params
        .iter()
        .map(|(r, t)| format!("{r}:{}", rewrite_type_with_scope(t, scope)))
        .collect();
    let ret_rewritten = rewrite_type_with_scope(&parsed_hdr.ret_type, scope);
    let p_str = params_rewritten.join(" ");
    let p_sp = if p_str.is_empty() { "" } else { " " };

    let mut out = String::new();
    out.push_str(&format!(
        "{indent}fn {new_name}{p_sp}{p_str} -> {ret_rewritten}\n"
    ));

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

    for (bl, bt) in &fn_lines[1..fn_lines.len() - 1] {
        let rewritten_line = rewrite_body_line(
            mod_path,
            *bl,
            bt,
            scope,
            &fn_scope,
            &enum_scope,
            has_generics,
        )?;
        out.push_str(indent);
        out.push_str("  ");
        out.push_str(&rewritten_line);
        out.push('\n');
    }
    out.push_str(indent);
    out.push_str("end\n");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn rewrite_body_line(
    mod_path: &str,
    line_no: usize,
    toks: &[String],
    scope: &BTreeMap<String, (SymbolKind, String)>,
    fn_scope: &HashMap<&str, &str>,
    enum_scope: &HashMap<&str, &str>,
    has_generics: bool,
) -> Result<String, FrontendError> {
    if toks.is_empty() {
        return Ok(String::new());
    }
    let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    if is_closure_opener(&refs) {
        let mut out = toks.to_vec();
        for t in out.iter_mut().skip(3) {
            if t.starts_with('(') && t.ends_with(')') {
                let inner = &t[1..t.len() - 1];
                let parts: Vec<String> = tokenize_frontend_line(inner)
                    .into_iter()
                    .map(|p| {
                        let has_comma = p.ends_with(',');
                        let clean = p.trim_end_matches(',');
                        let sub = match clean.split_once(':') {
                            Some((r, ty)) => {
                                format!("{r}:{}", rewrite_type_with_scope(ty, scope))
                            }
                            None => clean.to_string(),
                        };
                        if has_comma {
                            format!("{sub},")
                        } else {
                            sub
                        }
                    })
                    .collect();
                *t = format!("({})", parts.join(" "));
            } else if t != "->" {
                *t = rewrite_type_with_scope(t, scope);
            }
        }
        return Ok(out.join(" "));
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
        out[1] =
            rewrite_call_target_token(mod_path, line_no, &out[1], scope, fn_scope, has_generics)?;
        for t in out.iter_mut().skip(2) {
            *t = rewrite_const_operand(t, scope);
        }
        return Ok(out.join(" "));
    }

    if matches!(out[0].as_str(), "call_fn" | "call_closure") && out.len() >= 2 {
        for t in out.iter_mut().skip(2) {
            *t = rewrite_const_operand(t, scope);
        }
        return Ok(out.join(" "));
    }
    if matches!(out[0].as_str(), "call_dyn" | "call_method") && out.len() >= 3 {
        for t in out.iter_mut().skip(3) {
            *t = rewrite_const_operand(t, scope);
        }
        return Ok(out.join(" "));
    }

    // Rewrite `var %r:<ty> = <rhs...>`
    if out[0] == "var" && out.len() >= 4 && out[2] == "=" {
        if let Some((r, ty)) = out[1].split_once(':') {
            out[1] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
        }
        let rewritten_rhs = rewrite_rhs_tokens(
            mod_path,
            line_no,
            &out[3..],
            scope,
            fn_scope,
            enum_scope,
            has_generics,
        )?;
        let mut line = vec![out[0].clone(), out[1].clone(), "=".to_string()];
        line.extend(rewritten_rhs);
        return Ok(line.join(" "));
    }

    // Rewrite `set %r = <rhs...>`
    if out[0] == "set" && out.len() >= 4 && out[2] == "=" {
        let rewritten_rhs = rewrite_rhs_tokens(
            mod_path,
            line_no,
            &out[3..],
            scope,
            fn_scope,
            enum_scope,
            has_generics,
        )?;
        let mut line = vec![out[0].clone(), out[1].clone(), "=".to_string()];
        line.extend(rewritten_rhs);
        return Ok(line.join(" "));
    }

    // Rewrite `%r:<ty> = <rhs...>`
    if out[0].starts_with('%') && out.len() >= 3 && out[1] == "=" {
        if let Some((r, ty)) = out[0].split_once(':') {
            out[0] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
        }
        let rewritten_rhs = rewrite_rhs_tokens(
            mod_path,
            line_no,
            &out[2..],
            scope,
            fn_scope,
            enum_scope,
            has_generics,
        )?;
        let mut line = vec![out[0].clone(), "=".to_string()];
        line.extend(rewritten_rhs);
        return Ok(line.join(" "));
    }

    // Other statements with type annotations or scalar const operands.
    match out[0].as_str() {
        "for_range" | "par_for" if out.len() == 4 => {
            out[2] = rewrite_const_operand(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "while_lt" if out.len() == 3 => {
            out[1] = rewrite_const_operand(&out[1], scope);
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "guard" if out.len() == 4 => {
            out[2] = rewrite_const_operand(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "guard_pow2" | "if_cond" | "ret" | "yield" if out.len() == 2 => {
            out[1] = rewrite_const_operand(&out[1], scope);
        }
        "st" if out.len() == 4 => {
            out[2] = rewrite_const_operand(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "prefetch" if out.len() == 3 => {
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "split_mut" if out.len() == 6 => {
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "arena_alloc" if out.len() == 4 => {
            if let Some((r, ty)) = out[1].split_once(':') {
                out[1] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
            }
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "own_alloc" if out.len() == 3 => {
            if let Some((r, ty)) = out[1].split_once(':') {
                out[1] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
            }
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "col_ro" | "col_mut" | "own_ro" | "own_mut" | "own_move" | "try_ret" if out.len() >= 2 => {
            if let Some((r, ty)) = out[1].split_once(':') {
                out[1] = format!("{r}:{}", rewrite_type_with_scope(ty, scope));
            }
        }
        _ => {}
    }

    Ok(out.join(" "))
}

#[allow(clippy::too_many_arguments)]
fn rewrite_rhs_tokens(
    mod_path: &str,
    line_no: usize,
    rhs: &[String],
    scope: &BTreeMap<String, (SymbolKind, String)>,
    fn_scope: &HashMap<&str, &str>,
    enum_scope: &HashMap<&str, &str>,
    has_generics: bool,
) -> Result<Vec<String>, FrontendError> {
    if rhs.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = rhs.to_vec();
    match out[0].as_str() {
        "call" if out.len() >= 2 => {
            out[1] = rewrite_call_target_token(
                mod_path,
                line_no,
                &out[1],
                scope,
                fn_scope,
                has_generics,
            )?;
            for t in out.iter_mut().skip(2) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "fn_ref" if out.len() == 2 => {
            out[1] = rewrite_callee_token(mod_path, line_no, &out[1], scope, fn_scope)?;
        }
        "enum_make" if out.len() >= 2 => {
            out[1] = rewrite_enum_make_target(mod_path, line_no, &out[1], enum_scope, scope)?;
            for t in out.iter_mut().skip(2) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "struct_make" if out.len() >= 2 => {
            let sname = out[1].as_str();
            if let Some((SymbolKind::Struct, can)) = scope.get(sname) {
                out[1] = can.clone();
            } else {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::UnknownSymbol,
                    mod_path,
                    Some(line_no),
                    format!(
                        "unknown struct `{sname}` in `struct_make` (import explicitly with `use` if defined in another module)"
                    ),
                ));
            }
            for t in out.iter_mut().skip(2) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "arr_make" if out.len() >= 2 => {
            out[1] = rewrite_type_with_scope(&out[1], scope);
            for t in out.iter_mut().skip(2) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "zero_val" if out.len() == 2 => {
            out[1] = rewrite_type_with_scope(&out[1], scope);
        }
        "make_dyn" if out.len() == 4 => {
            let iname = out[1].as_str();
            if let Some((SymbolKind::Interface, can)) = scope.get(iname) {
                out[1] = can.clone();
            } else {
                return Err(FrontendError::in_module(
                    FrontendErrorKind::UnknownSymbol,
                    mod_path,
                    Some(line_no),
                    format!(
                        "unknown interface `{iname}` in `make_dyn` (import explicitly with `use` if defined in another module)"
                    ),
                ));
            }
            out[2] = rewrite_type_with_scope(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "const_len" if out.len() == 2 => {
            let cname = out[1].as_str();
            if let Some((SymbolKind::ConstTable, can)) = scope.get(cname) {
                out[1] = can.clone();
            }
        }
        "const_ld" if out.len() == 3 => {
            let cname = out[1].as_str();
            if let Some((SymbolKind::ConstTable, can)) = scope.get(cname) {
                out[1] = can.clone();
            }
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "field_get" => {}
        "field_set" if out.len() == 4 => {
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "arr_get" if out.len() == 3 => {
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "arr_set" if out.len() == 4 => {
            out[2] = rewrite_const_operand(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        "call_fn" | "call_closure" if out.len() >= 2 => {
            for t in out.iter_mut().skip(2) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "call_dyn" | "call_method" if out.len() >= 3 => {
            for t in out.iter_mut().skip(3) {
                *t = rewrite_const_operand(t, scope);
            }
        }
        "cast" if out.len() == 3 => {
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" if out.len() == 4 => {
            out[1] = rewrite_const_operand(&out[1], scope);
            out[2] = rewrite_const_operand(&out[2], scope);
        }
        "q8_ld" if out.len() == 4 => {
            out[2] = rewrite_const_operand(&out[2], scope);
            out[3] = rewrite_const_operand(&out[3], scope);
        }
        _ => {
            if out.len() == 1 {
                out[0] = rewrite_const_operand(&out[0], scope);
            } else {
                for t in out.iter_mut().skip(1) {
                    *t = rewrite_const_operand(t, scope);
                }
            }
        }
    }
    Ok(out)
}

fn rewrite_call_target_token(
    mod_path: &str,
    line_no: usize,
    tok: &str,
    scope: &BTreeMap<String, (SymbolKind, String)>,
    fn_scope: &HashMap<&str, &str>,
    has_generics: bool,
) -> Result<String, FrontendError> {
    if let Some((qual, method)) = tok.split_once("::") {
        let new_qual = match scope.get(qual) {
            Some((SymbolKind::Interface | SymbolKind::Struct | SymbolKind::Enum, can)) => {
                can.as_str()
            }
            _ => qual,
        };
        return Ok(format!("{new_qual}::{method}"));
    }
    if has_generics && !fn_scope.contains_key(split_generic_angle(tok).map_or(tok, |(b, _)| b)) {
        // Allow unqualified interface method calls inside generic functions (resolved by `generics.rs`).
        return Ok(tok.to_string());
    }
    rewrite_callee_token(mod_path, line_no, tok, scope, fn_scope)
}

fn rewrite_callee_token(
    mod_path: &str,
    line_no: usize,
    tok: &str,
    scope: &BTreeMap<String, (SymbolKind, String)>,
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
        Some(a) => {
            let rewritten_args: Vec<String> = split_top_level_commas(a)
                .into_iter()
                .map(|arg| rewrite_type_with_scope(arg.trim(), scope))
                .collect();
            format!("{can}<{}>", rewritten_args.join(", "))
        }
        None => can.to_string(),
    })
}

fn rewrite_enum_make_target(
    mod_path: &str,
    line_no: usize,
    tok: &str,
    enum_scope: &HashMap<&str, &str>,
    scope: &BTreeMap<String, (SymbolKind, String)>,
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
    let new_rest = if let Some(open) = rest.find('(') {
        if rest.ends_with(')') {
            let vn = &rest[..open];
            let inner = &rest[open + 1..rest.len() - 1];
            let args: Vec<String> = if inner.trim().is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
                    .into_iter()
                    .map(|p| rewrite_const_operand(p.trim(), scope))
                    .collect()
            };
            format!("{vn}({})", args.join(", "))
        } else {
            rest.to_string()
        }
    } else {
        rest.to_string()
    };
    Ok(format!("{can}::{new_rest}"))
}

#[cfg(test)]
mod linked_raii_tests {
    use super::*;
    use crate::sys::{parse_sys_noe, verify_sys_module};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const LABEL: &str = "pub fn label_len() -> i64 {\n let label = \"x\"\n ret label.len()\n}\n";

    struct Project(PathBuf);
    impl Project {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "noesis_linked_raii_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn put(&self, file: &str, src: &str) {
            fs::write(self.0.join(file), src).unwrap();
        }
        fn resolve(&self, root: &str) -> Result<MappedModule, LocatedFrontendError> {
            self.put("main.noe", root);
            resolve_n3_files_with_origins(&self.0.join("main.noe"), root)
        }
    }
    impl Drop for Project {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn m13_linked_raii_extern_diamond() {
        let p = Project::new();
        p.put("shared.noe", "!N3\npub fn id() -> i64 { ret 7 }\n");
        for file in ["left.noe", "right.noe"] {
            p.put(file, &format!("!N3\nuse shared id\n{LABEL}"));
        }
        let root = format!("!N3\nuse left label_len as left_len\nuse right label_len as right_len\n{LABEL}\nfn main() -> i64 {{ ret label_len() }}\n");
        let resolve = || p.resolve(&root).unwrap_or_else(|e| panic!("{}", e.error));
        let linked = resolve();
        let again = resolve();
        assert_eq!(linked.text, again.text);
        assert_eq!(linked.origins, again.origins);
        assert_eq!(linked.text.lines().count(), linked.origins.len());
        let declarations: Vec<_> = linked
            .text
            .lines()
            .zip(&linked.origins)
            .filter(|(s, _)| s.starts_with("extern "))
            .collect();
        let expected = [
            ("extern fn noesis_str_drop i64 -> void", 5),
            ("extern fn noesis_str_len i64 -> i64", 5),
            ("extern fn noesis_str_new ro<u8> -> i64", 4),
        ];
        assert_eq!(declarations.len(), expected.len());
        for ((s, origin), (want, line)) in declarations.into_iter().zip(expected) {
            assert_eq!(s, want);
            assert_eq!(origin, &Some((p.0.join("left.noe"), line)));
        }
        for ns in ["left__", "right__", ""] {
            let name = format!("{ns}__noesis_lit_0");
            assert!(linked.text.contains(&format!("fn {name} -> i64")));
            assert!(linked.text.contains(&format!("= call {name}\n")));
        }
        assert!(linked.text.contains("call noesis_str_drop %0"));
        assert!(linked.text.contains("= call noesis_str_len %0"));
        let module = parse_sys_noe(&linked.text).unwrap();
        assert_eq!(module.extern_fns.len(), 3);
        assert_eq!(verify_sys_module(&module).unwrap().functions.len(), 8);
    }

    #[test]
    fn m13_linked_raii_extern_scope_and_collisions() {
        let p = Project::new();
        p.put("helper.noe", &format!("!N3\n{LABEL}"));
        for (extra, expected) in [
            (
                "fn entry() -> i64 { ret noesis_str_len(0) }",
                "unknown function",
            ),
            ("fn noesis_str_len() -> i64 { ret 0 }", "collision"),
            ("use helper noesis_str_len", "does not exist"),
        ] {
            let root = format!("!N3\nuse helper label_len\n{extra}\n");
            let e = p.resolve(&root).err().expect("must reject").error;
            assert!(e.message.contains(expected), "{e}");
        }
        // Extended N2 supports public re-exports; look up the name through that actual path.
        p.put(
            "bridge.noe",
            "!N2\npub use helper noesis_str_len as visible\npub fn wrapper -> i64\n ret 0\nend\n",
        );
        let e = p
            .resolve("!N3\nuse bridge wrapper\nfn entry() -> i64 { ret 0 }\n")
            .err()
            .expect("must reject re-export")
            .error;
        assert!(e.message.contains("does not exist"), "{e}");
        p.put("helper.noe", "!N3\npub fn other() -> i64 { ret 0 }\n");
        let root = format!("!N3\nuse helper other as noesis_str_len\n{LABEL}");
        let e = p.resolve(&root).err().expect("alias collision").error;
        assert!(e.message.contains("collides"), "{e}");
        let root = format!(
            "!N3\nuse helper other\n{LABEL}\nfn noesis_str_len(x: i64) -> i64 {{ ret x }}\n"
        );
        let e = p.resolve(&root).err().expect("local collision").error;
        assert!(e.message.contains("duplicate"), "{e}");
    }

    #[test]
    fn m13_linked_raii_extern_user_and_raw_declarations_stay_private() {
        let p = Project::new();
        let root = "!N3\nuse helper answer\nfn main() -> i64 { ret 1 }\n";
        for decl in [
            "extern fn noesis_str_len(x: i64) -> i64",
            "pub extern fn noesis_str_len(x: i64) -> i64",
            "extern fn other(x: i64) -> i64",
            "extern fn broken(",
        ] {
            // A user declaration of even the exact runtime signature remains user-authored
            // when RAII lowering suppresses the otherwise required generated declaration.
            p.put(
                "helper.noe",
                &format!("!N3\n{decl}\n{LABEL}pub fn answer() -> i64 {{ ret 1 }}\n"),
            );
            assert!(p.resolve(root).is_err(), "accepted {decl}");
        }
        p.put("helper.noe", "!N3\nextern fn noesis_str_len(x: i64) -> i64; pub fn answer() -> i64 { let s = \"x\"; ret s.len() }\n");
        assert!(
            p.resolve(root).is_err(),
            "user and generated declarations may share an original source line"
        );
        p.put(
            "helper.noe",
            "!N2\nextern fn noesis_str_len i64 -> i64\npub fn answer -> i64\n ret 1\nend\n",
        );
        assert!(p.resolve(root).is_err());
        // Ordinary user FFI is still allowed on the existing standalone path.
        let standalone =
            "!N3\nextern fn foreign(x: i64) -> i64\nfn main() -> i64 { ret foreign(1) }\n";
        let single = p
            .resolve(standalone)
            .unwrap_or_else(|e| panic!("{}", e.error));
        verify_sys_module(&parse_sys_noe(&single.text).unwrap()).unwrap();
    }

    #[test]
    fn m13_linked_raii_extern_interner_rejects_typed_conflicts() {
        let parse = |text: &str, line| LinkedExtern {
            line,
            abi: crate::sys::parser::parse_extern_fn(
                line,
                &text.split_whitespace().collect::<Vec<_>>(),
                &[],
            )
            .unwrap(),
            text: text.to_owned(),
        };
        let a = parse("extern fn dep i64 ro<u8> -> i64", 3);
        for text in [
            "extern fn dep ro<u8> i64 -> i64",
            "extern fn dep i64 mut<u8> -> i64",
            "extern fn dep i64 ro<u8> -> void",
            "extern fn dep i64 -> i64",
        ] {
            let b = parse(text, 8);
            let mut abi = BTreeMap::new();
            intern_generated_extern(&mut abi, "left", &a).unwrap();
            let e = intern_generated_extern(&mut abi, "right", &b).unwrap_err();
            assert_eq!(e.kind, FrontendErrorKind::DuplicateSymbol);
            assert_eq!((e.module.as_deref(), e.line), (Some("right"), Some(8)));
            assert_eq!(abi["dep"].0, "left");
        }
    }

    #[test]
    fn m13_linked_raii_extern_inconsistent_evidence_fails_closed() {
        let decl = "extern fn dep ro<u8> -> i64";
        let src = format!("!N2\n{decl}\nfn main -> i64\n ret 0\nend\n");
        for marks in [
            GeneratedExterns::new(),
            BTreeMap::from([(1, decl.to_owned())]),
            BTreeMap::from([(2, "extern fn dep mut<u8> -> i64".to_owned())]),
        ] {
            assert!(parse_module("module", &src, Some(&marks)).is_err());
        }
        let marks = BTreeMap::from([(2, decl.to_owned())]);
        assert!(parse_module(
            "module",
            "!N2\nfn entry -> i64\n ret 1\nend\n",
            Some(&marks)
        )
        .is_err());
        assert!(parse_module(
            "module",
            &src.replace(decl, &format!("pub {decl}")),
            Some(&marks)
        )
        .is_err());
    }

    #[test]
    fn m13_linked_raii_extern_bad_call_reaches_prover() {
        let p = Project::new();
        p.put(
            "helper.noe",
            &format!("!N3\n{LABEL}pub fn bad() -> i64 {{ ret noesis_str_len() }}\n"),
        );
        let root = "!N3\nuse helper bad\nfn main() -> i64 { ret 0 }\n";
        let linked = p.resolve(root).unwrap_or_else(|e| panic!("{}", e.error));
        let module = parse_sys_noe(&linked.text).unwrap();
        let e = verify_sys_module(&module).unwrap_err().to_string();
        let wrong_arity = "callee `noesis_str_len` expects 1 args, got 0";
        assert!(e.contains(wrong_arity), "{e}");
    }
}
