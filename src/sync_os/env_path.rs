//! Cross-platform environment inspection ([`EnvView`]) and full POSIX + Windows
//! path parser / normalizer ([`NoesisPath`], [`PathFlavor`], [`PathPrefix`]).
//!
//! Handles drive letters (`C:\foo`, drive-relative `C:foo`), UNC paths (`\\server\share`),
//! Windows verbatim/device prefixes (`\\?\C:\`, `\\?\UNC\server\share`, `\\.\pipe\x`),
//! `.` / `..` lexical resolution, joining, relative path computation, extensions, and
//! flavor/separator conversion deterministically on every host OS.

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::io;
use std::path::PathBuf;

// =============================================================================
// 1. Environment & Process Arguments (`EnvView`)
// =============================================================================

/// Snapshot or sandboxed view of process environment variables and command-line arguments.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnvView {
    vars: BTreeMap<String, String>,
    args: Vec<String>,
}

impl EnvView {
    /// Captures a snapshot of the live OS process environment variables and CLI arguments.
    pub fn from_os() -> Self {
        Self {
            vars: env::vars().collect(),
            args: env::args().collect(),
        }
    }

    /// Constructs a deterministic [`EnvView`] from explicit variables and arguments.
    pub fn from_map(vars: BTreeMap<String, String>, args: Vec<String>) -> Self {
        Self { vars, args }
    }

    /// Reads a live OS environment variable directly.
    pub fn var(key: &str) -> Option<String> {
        env::var(key).ok()
    }

    /// Captures all live OS environment variables as a sorted map.
    pub fn os_vars() -> BTreeMap<String, String> {
        env::vars().collect()
    }

    /// Captures the live process command-line arguments.
    pub fn os_args() -> Vec<String> {
        env::args().collect()
    }

    /// Returns the process's current working directory as a native [`NoesisPath`].
    pub fn current_dir() -> io::Result<NoesisPath> {
        let p = env::current_dir()?;
        Ok(NoesisPath::native(p.to_string_lossy().into_owned()))
    }

    /// Returns the OS temporary directory as a native [`NoesisPath`].
    pub fn temp_dir() -> NoesisPath {
        NoesisPath::native(env::temp_dir().to_string_lossy().into_owned())
    }

    /// Returns the path of the currently executing binary, if available.
    pub fn current_exe() -> io::Result<NoesisPath> {
        let p: PathBuf = env::current_exe()?;
        Ok(NoesisPath::native(p.to_string_lossy().into_owned()))
    }

    /// Returns the user's home directory (`HOME` on Unix, `USERPROFILE` / `HOMEDRIVE`+`HOMEPATH` on Windows).
    pub fn home_dir(&self) -> Option<String> {
        if let Some(h) = self.get("HOME") {
            if !h.is_empty() {
                return Some(h.to_string());
            }
        }
        if let Some(up) = self.get("USERPROFILE") {
            if !up.is_empty() {
                return Some(up.to_string());
            }
        }
        match (self.get("HOMEDRIVE"), self.get("HOMEPATH")) {
            (Some(d), Some(p)) if !d.is_empty() && !p.is_empty() => Some(format!("{d}{p}")),
            _ => None,
        }
    }

    /// Looks up `key` in this snapshot.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }

    /// Returns `true` if `key` is defined in this snapshot.
    pub fn contains(&self, key: &str) -> bool {
        self.vars.contains_key(key)
    }

    /// Number of variables in this snapshot.
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    /// Returns `true` when zero environment variables are present.
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    /// Iterates `(key, value)` pairs in sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Captured CLI arguments (`argv[0..]`).
    pub fn args(&self) -> &[String] {
        &self.args
    }

    /// First argument (`argv[0]`), if present.
    pub fn program_name(&self) -> Option<&str> {
        self.args.first().map(String::as_str)
    }

    /// Returns a cloned snapshot with `key = val` inserted or replaced.
    pub fn with_var(&self, key: impl Into<String>, val: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.vars.insert(key.into(), val.into());
        next
    }

    /// Returns a cloned snapshot with `key` removed.
    pub fn without_var(&self, key: &str) -> Self {
        let mut next = self.clone();
        next.vars.remove(key);
        next
    }

    /// Expands `$VAR` and `${VAR}` placeholders using this view's variables (`$$` escapes to `$`).
    pub fn expand_vars(&self, template: &str) -> String {
        let bytes = template.as_bytes();
        let mut out = String::with_capacity(template.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'$' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'$' {
                    out.push('$');
                    i += 2;
                    continue;
                }
                if bytes[i + 1] == b'{' {
                    if let Some(rel_end) = template[i + 2..].find('}') {
                        let name = &template[i + 2..i + 2 + rel_end];
                        if let Some(val) = self.get(name) {
                            out.push_str(val);
                        }
                        i += 2 + rel_end + 1;
                        continue;
                    }
                } else if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_' {
                    let start = i + 1;
                    let mut end = start + 1;
                    while end < bytes.len()
                        && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                    {
                        end += 1;
                    }
                    let name = &template[start..end];
                    if let Some(val) = self.get(name) {
                        out.push_str(val);
                    }
                    i = end;
                    continue;
                }
            }
            let ch = template[i..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }
}

// =============================================================================
// 2. Cross-Platform Path Model (`PathFlavor`, `PathPrefix`, `NoesisPath`)
// =============================================================================

/// Target operating-system path syntax semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathFlavor {
    /// POSIX (`/` separator; `\` is an ordinary filename byte).
    Posix,
    /// Windows (`\` canonical separator, `/` accepted on parse, drive letters & UNC shares).
    Windows,
}

impl PathFlavor {
    /// Returns the host OS's native path flavor.
    pub const fn native() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::Posix
        }
    }

    /// Canonical directory separator for this flavor.
    pub const fn separator(self) -> char {
        match self {
            Self::Posix => '/',
            Self::Windows => '\\',
        }
    }
}

/// Parsed root/volume prefix of a [`NoesisPath`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PathPrefix {
    /// No volume/UNC prefix (all POSIX paths, and Windows paths without drive/UNC).
    None,
    /// Windows drive letter: `C:\...` (`rooted = true`) or drive-relative `C:foo` (`rooted = false`).
    Drive { letter: char, rooted: bool },
    /// Windows UNC network share: `\\server\share`.
    Unc { server: String, share: String },
    /// Windows verbatim drive path: `\\?\C:\...`.
    VerbatimDrive { letter: char },
    /// Windows verbatim UNC share: `\\?\UNC\server\share`.
    VerbatimUnc { server: String, share: String },
    /// Windows Win32 device namespace: `\\.\device`.
    DeviceNs(String),
}

impl PathPrefix {
    /// Formats the canonical prefix string (without trailing component separator except `C:\`).
    pub fn render(&self) -> String {
        match self {
            Self::None => String::new(),
            Self::Drive { letter, rooted } => {
                if *rooted {
                    format!("{letter}:\\")
                } else {
                    format!("{letter}:")
                }
            }
            Self::Unc { server, share } => format!("\\\\{server}\\{share}"),
            Self::VerbatimDrive { letter } => format!("\\\\?\\{letter}:\\"),
            Self::VerbatimUnc { server, share } => format!("\\\\?\\UNC\\{server}\\{share}"),
            Self::DeviceNs(dev) => format!("\\\\.\\{dev}"),
        }
    }

    /// Returns `true` if this prefix implies an absolute, anchored root.
    pub fn is_absolute_root(&self) -> bool {
        matches!(
            self,
            Self::Drive { rooted: true, .. }
                | Self::Unc { .. }
                | Self::VerbatimDrive { .. }
                | Self::VerbatimUnc { .. }
                | Self::DeviceNs(_)
        )
    }

    /// Case-insensitive Windows prefix equality used for `relative_to`.
    fn eq_for_flavor(&self, other: &Self, flavor: PathFlavor) -> bool {
        match flavor {
            PathFlavor::Posix => self == other,
            PathFlavor::Windows => match (self, other) {
                (Self::None, Self::None) => true,
                (
                    Self::Drive {
                        letter: a,
                        rooted: ra,
                    },
                    Self::Drive {
                        letter: b,
                        rooted: rb,
                    },
                ) => a.eq_ignore_ascii_case(b) && ra == rb,
                (
                    Self::Unc {
                        server: sa,
                        share: sha,
                    },
                    Self::Unc {
                        server: sb,
                        share: shb,
                    },
                )
                | (
                    Self::VerbatimUnc {
                        server: sa,
                        share: sha,
                    },
                    Self::VerbatimUnc {
                        server: sb,
                        share: shb,
                    },
                ) => sa.eq_ignore_ascii_case(sb) && sha.eq_ignore_ascii_case(shb),
                (Self::VerbatimDrive { letter: a }, Self::VerbatimDrive { letter: b }) => {
                    a.eq_ignore_ascii_case(b)
                }
                (Self::DeviceNs(a), Self::DeviceNs(b)) => a.eq_ignore_ascii_case(b),
                _ => false,
            },
        }
    }
}

/// Logical component emitted by [`NoesisPath::components`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PathComponent {
    Prefix(PathPrefix),
    RootDir,
    CurDir,
    ParentDir,
    Normal(String),
}

#[derive(Debug, Clone)]
struct ParsedPath {
    prefix: PathPrefix,
    rooted: bool,
    segments: Vec<RawSeg>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RawSeg {
    Cur,
    Parent,
    Normal(String),
}

fn is_win_sep(b: u8) -> bool {
    b == b'\\' || b == b'/'
}

fn split_win_rest(rest: &str) -> Vec<RawSeg> {
    rest.split(['\\', '/'])
        .filter(|s| !s.is_empty())
        .map(|seg| match seg {
            "." => RawSeg::Cur,
            ".." => RawSeg::Parent,
            other => RawSeg::Normal(other.to_string()),
        })
        .collect()
}

fn parse_path(raw: &str, flavor: PathFlavor) -> ParsedPath {
    match flavor {
        PathFlavor::Posix => {
            let rooted = raw.starts_with('/');
            let segments = raw
                .split('/')
                .filter(|s| !s.is_empty())
                .map(|seg| match seg {
                    "." => RawSeg::Cur,
                    ".." => RawSeg::Parent,
                    other => RawSeg::Normal(other.to_string()),
                })
                .collect();
            ParsedPath {
                prefix: PathPrefix::None,
                rooted,
                segments,
            }
        }
        PathFlavor::Windows => parse_windows_path(raw),
    }
}

fn parse_windows_path(raw: &str) -> ParsedPath {
    let bytes = raw.as_bytes();

    // 1. Verbatim prefixes: `\\?\...`
    if let Some(after) = raw.strip_prefix(r"\\?\") {
        if after.len() >= 4
            && after[..3].eq_ignore_ascii_case("UNC")
            && is_win_sep(after.as_bytes()[3])
        {
            let unc_tail = &after[4..];
            let mut parts = unc_tail.split(['\\', '/']);
            let server = parts.next().unwrap_or("");
            let share = parts.next().unwrap_or("");
            if !server.is_empty() && !share.is_empty() {
                let segments = parts
                    .filter(|s| !s.is_empty())
                    .map(|seg| match seg {
                        "." => RawSeg::Cur,
                        ".." => RawSeg::Parent,
                        other => RawSeg::Normal(other.to_string()),
                    })
                    .collect();
                return ParsedPath {
                    prefix: PathPrefix::VerbatimUnc {
                        server: server.to_string(),
                        share: share.to_string(),
                    },
                    rooted: true,
                    segments,
                };
            }
        }
        let ab = after.as_bytes();
        if ab.len() >= 2 && ab[0].is_ascii_alphabetic() && ab[1] == b':' {
            let letter = (ab[0] as char).to_ascii_uppercase();
            let rest = &after[2..];
            return ParsedPath {
                prefix: PathPrefix::VerbatimDrive { letter },
                rooted: true,
                segments: split_win_rest(rest),
            };
        }
    }

    // 2. Device namespace: `\\.\device\...`
    if let Some(after) = raw.strip_prefix(r"\\.\") {
        let mut parts = after.split(['\\', '/']);
        let dev = parts.next().unwrap_or("");
        if !dev.is_empty() {
            let segments = parts
                .filter(|s| !s.is_empty())
                .map(|seg| match seg {
                    "." => RawSeg::Cur,
                    ".." => RawSeg::Parent,
                    other => RawSeg::Normal(other.to_string()),
                })
                .collect();
            return ParsedPath {
                prefix: PathPrefix::DeviceNs(dev.to_string()),
                rooted: true,
                segments,
            };
        }
    }

    // 3. UNC share: `\\server\share...` or `//server/share...`
    if bytes.len() >= 2 && is_win_sep(bytes[0]) && is_win_sep(bytes[1]) {
        let after = raw.trim_start_matches(['\\', '/']);
        let mut parts = after.split(['\\', '/']);
        let server = parts.next().unwrap_or("");
        let share = parts.next().unwrap_or("");
        if !server.is_empty() && !share.is_empty() {
            let segments = parts
                .filter(|s| !s.is_empty())
                .map(|seg| match seg {
                    "." => RawSeg::Cur,
                    ".." => RawSeg::Parent,
                    other => RawSeg::Normal(other.to_string()),
                })
                .collect();
            return ParsedPath {
                prefix: PathPrefix::Unc {
                    server: server.to_string(),
                    share: share.to_string(),
                },
                rooted: true,
                segments,
            };
        }
    }

    // 4. Drive letter: `C:\...`, `C:/...`, or drive-relative `C:foo`
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let letter = (bytes[0] as char).to_ascii_uppercase();
        let rooted = bytes.len() >= 3 && is_win_sep(bytes[2]);
        let rest = if rooted { &raw[3..] } else { &raw[2..] };
        return ParsedPath {
            prefix: PathPrefix::Drive { letter, rooted },
            rooted,
            segments: split_win_rest(rest),
        };
    }

    // 5. Rooted without drive (`\foo\bar`) or purely relative (`foo\bar`)
    let rooted = !bytes.is_empty() && is_win_sep(bytes[0]);
    ParsedPath {
        prefix: PathPrefix::None,
        rooted,
        segments: split_win_rest(raw),
    }
}

fn format_parsed(flavor: PathFlavor, prefix: &PathPrefix, rooted: bool, segs: &[RawSeg]) -> String {
    let sep = flavor.separator();
    let seg_strs: Vec<&str> = segs
        .iter()
        .map(|s| match s {
            RawSeg::Cur => ".",
            RawSeg::Parent => "..",
            RawSeg::Normal(n) => n.as_str(),
        })
        .collect();

    match flavor {
        PathFlavor::Posix => {
            if rooted {
                if seg_strs.is_empty() {
                    "/".to_string()
                } else {
                    format!("/{}", seg_strs.join("/"))
                }
            } else if seg_strs.is_empty() {
                ".".to_string()
            } else {
                seg_strs.join("/")
            }
        }
        PathFlavor::Windows => match prefix {
            PathPrefix::None => {
                if rooted {
                    if seg_strs.is_empty() {
                        "\\".to_string()
                    } else {
                        format!("\\{}", seg_strs.join("\\"))
                    }
                } else if seg_strs.is_empty() {
                    ".".to_string()
                } else {
                    seg_strs.join("\\")
                }
            }
            PathPrefix::Drive { letter, rooted: r } => {
                if *r {
                    if seg_strs.is_empty() {
                        format!("{letter}:\\")
                    } else {
                        format!("{letter}:\\{}", seg_strs.join("\\"))
                    }
                } else if seg_strs.is_empty() {
                    format!("{letter}:.")
                } else {
                    format!("{letter}:{}", seg_strs.join("\\"))
                }
            }
            PathPrefix::VerbatimDrive { letter } => {
                if seg_strs.is_empty() {
                    format!("\\\\?\\{letter}:\\")
                } else {
                    format!("\\\\?\\{letter}:\\{}", seg_strs.join("\\"))
                }
            }
            PathPrefix::Unc { .. } | PathPrefix::VerbatimUnc { .. } | PathPrefix::DeviceNs(_) => {
                let base = prefix.render();
                if seg_strs.is_empty() {
                    base
                } else {
                    format!("{base}{sep}{}", seg_strs.join("\\"))
                }
            }
        },
    }
}

/// Cross-platform lexical path supporting both POSIX and Windows rules on any host OS.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NoesisPath {
    flavor: PathFlavor,
    raw: String,
}

impl NoesisPath {
    /// Creates a path with explicit [`PathFlavor`].
    pub fn new(raw: impl Into<String>, flavor: PathFlavor) -> Self {
        Self {
            flavor,
            raw: raw.into(),
        }
    }

    /// Creates a POSIX-flavored path.
    pub fn posix(raw: impl Into<String>) -> Self {
        Self::new(raw, PathFlavor::Posix)
    }

    /// Creates a Windows-flavored path.
    pub fn windows(raw: impl Into<String>) -> Self {
        Self::new(raw, PathFlavor::Windows)
    }

    /// Creates a path using the host's native flavor.
    pub fn native(raw: impl Into<String>) -> Self {
        Self::new(raw, PathFlavor::native())
    }

    /// Returns this path's syntax flavor.
    pub fn flavor(&self) -> PathFlavor {
        self.flavor
    }

    /// Returns the underlying string representation.
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns `true` if the raw string is empty.
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Returns the parsed root/volume prefix.
    pub fn prefix(&self) -> PathPrefix {
        parse_path(&self.raw, self.flavor).prefix
    }

    /// Returns `true` if the path has a root separator (`/` on POSIX; `C:\`, `\foo`, UNC on Windows).
    pub fn has_root(&self) -> bool {
        parse_path(&self.raw, self.flavor).rooted
    }

    /// Returns `true` if the path is fully absolute.
    ///
    /// - POSIX: starts with `/`.
    /// - Windows: drive-rooted (`C:\...`), UNC (`\\server\share...`), verbatim, or device namespace.
    ///   Drive-relative (`C:foo`) and root-relative (`\foo`) paths return `false`.
    pub fn is_absolute(&self) -> bool {
        let p = parse_path(&self.raw, self.flavor);
        match self.flavor {
            PathFlavor::Posix => p.rooted,
            PathFlavor::Windows => p.prefix.is_absolute_root(),
        }
    }

    /// Returns `true` when `!self.is_absolute()`.
    pub fn is_relative(&self) -> bool {
        !self.is_absolute()
    }

    /// Returns structured path components in lexical order.
    pub fn components(&self) -> Vec<PathComponent> {
        let p = parse_path(&self.raw, self.flavor);
        let mut out = Vec::new();
        if p.prefix != PathPrefix::None {
            out.push(PathComponent::Prefix(p.prefix));
        }
        if p.rooted {
            out.push(PathComponent::RootDir);
        }
        for s in p.segments {
            match s {
                RawSeg::Cur => out.push(PathComponent::CurDir),
                RawSeg::Parent => out.push(PathComponent::ParentDir),
                RawSeg::Normal(n) => out.push(PathComponent::Normal(n)),
            }
        }
        out
    }

    /// Lexically normalizes separators, redundant `.` segments, and `..` traversals.
    ///
    /// - Rooted paths clamp `..` at their root (`/a/b/../../c` -> `/c`, `\\srv\shr\..\..\b` -> `\\srv\shr\b`).
    /// - Relative paths preserve leading `..` (`a/../../b` -> `../b`), collapsing empty results to `"."`.
    /// - Windows drive letters are uppercased and `/` separators canonicalized to `\`.
    pub fn normalize(&self) -> Self {
        let p = parse_path(&self.raw, self.flavor);
        let mut stack: Vec<RawSeg> = Vec::with_capacity(p.segments.len());

        for seg in p.segments {
            match seg {
                RawSeg::Cur => {}
                RawSeg::Parent => {
                    if let Some(RawSeg::Normal(_)) = stack.last() {
                        stack.pop();
                    } else if !p.rooted {
                        stack.push(RawSeg::Parent);
                    }
                }
                RawSeg::Normal(n) => stack.push(RawSeg::Normal(n)),
            }
        }

        let rendered = format_parsed(self.flavor, &p.prefix, p.rooted, &stack);
        Self {
            flavor: self.flavor,
            raw: rendered,
        }
    }

    /// Joins `other` onto `self` according to `self.flavor()` semantics.
    ///
    /// If `other` is absolute (or has an explicit Windows prefix), `other` replaces `self`.
    /// On Windows, joining a root-relative path `\bar` onto `C:\foo` preserves drive `C:` (`C:\bar`).
    pub fn join(&self, other: &str) -> Self {
        if other.is_empty() {
            return self.clone();
        }
        let base = parse_path(&self.raw, self.flavor);
        let rhs = parse_path(other, self.flavor);

        if rhs.prefix != PathPrefix::None {
            let rendered = format_parsed(self.flavor, &rhs.prefix, rhs.rooted, &rhs.segments);
            return Self::new(rendered, self.flavor);
        }

        if rhs.rooted {
            let new_prefix = match (&self.flavor, &base.prefix) {
                (PathFlavor::Windows, PathPrefix::Drive { letter, .. }) => PathPrefix::Drive {
                    letter: *letter,
                    rooted: true,
                },
                (PathFlavor::Windows, PathPrefix::VerbatimDrive { letter }) => {
                    PathPrefix::VerbatimDrive { letter: *letter }
                }
                (PathFlavor::Windows, PathPrefix::Unc { server, share }) => PathPrefix::Unc {
                    server: server.clone(),
                    share: share.clone(),
                },
                (PathFlavor::Windows, PathPrefix::VerbatimUnc { server, share }) => {
                    PathPrefix::VerbatimUnc {
                        server: server.clone(),
                        share: share.clone(),
                    }
                }
                _ => PathPrefix::None,
            };
            let rendered = format_parsed(self.flavor, &new_prefix, true, &rhs.segments);
            return Self::new(rendered, self.flavor);
        }

        if self.raw.is_empty() {
            let rendered = format_parsed(self.flavor, &rhs.prefix, rhs.rooted, &rhs.segments);
            return Self::new(rendered, self.flavor);
        }

        let mut merged = base.segments;
        merged.extend(rhs.segments);
        let rendered = format_parsed(self.flavor, &base.prefix, base.rooted, &merged);
        Self::new(rendered, self.flavor)
    }

    /// Returns the parent directory path, or `None` if already at root or a bare single relative name.
    pub fn parent(&self) -> Option<Self> {
        let mut p = parse_path(&self.raw, self.flavor);
        while matches!(p.segments.last(), Some(RawSeg::Cur)) {
            p.segments.pop();
        }
        if p.segments.is_empty() {
            return None;
        }
        p.segments.pop();
        if p.segments.is_empty() && !p.rooted && p.prefix == PathPrefix::None {
            return None;
        }
        let rendered = format_parsed(self.flavor, &p.prefix, p.rooted, &p.segments);
        Some(Self::new(rendered, self.flavor))
    }

    /// Returns the final normal path component (filename or directory name), if any.
    pub fn file_name(&self) -> Option<&str> {
        let p = parse_path(&self.raw, self.flavor);
        let last_norm = p
            .segments
            .iter()
            .rev()
            .find(|s| !matches!(s, RawSeg::Cur))?;
        let target = match last_norm {
            RawSeg::Normal(s) => s.as_str(),
            _ => return None,
        };
        let raw_bytes = self.raw.as_bytes();
        // Skip a Windows drive prefix (`C:`) so drive-relative `C:foo` yields `Some("foo")`.
        let min_start = if self.flavor == PathFlavor::Windows
            && raw_bytes.len() >= 2
            && raw_bytes[0].is_ascii_alphabetic()
            && raw_bytes[1] == b':'
        {
            2
        } else {
            0
        };
        let is_sep = |b: u8| match self.flavor {
            PathFlavor::Posix => b == b'/',
            PathFlavor::Windows => is_win_sep(b),
        };
        let mut end = self.raw.len();
        loop {
            while end > min_start && is_sep(raw_bytes[end - 1]) {
                end -= 1;
            }
            if end <= min_start {
                return None;
            }
            let mut start = end;
            while start > min_start && !is_sep(raw_bytes[start - 1]) {
                start -= 1;
            }
            let piece = &self.raw[start..end];
            if piece == "." {
                end = start;
                continue;
            }
            if piece == target {
                return Some(piece);
            }
            return None;
        }
    }

    /// Returns the file extension (without the leading `.`), matching `std::path::Path::extension`.
    ///
    /// Leading dotfiles such as `.bashrc` return `None`; `.config.toml` returns `Some("toml")`.
    pub fn extension(&self) -> Option<&str> {
        let name = self.file_name()?;
        let dot = name.rfind('.')?;
        if dot == 0 {
            None
        } else {
            Some(&name[dot + 1..])
        }
    }

    /// Returns the filename stem (before the final `.extension`), matching `std::path::Path::file_stem`.
    pub fn file_stem(&self) -> Option<&str> {
        let name = self.file_name()?;
        match name.rfind('.') {
            Some(dot) if dot > 0 => Some(&name[..dot]),
            _ => Some(name),
        }
    }

    /// Returns a copy of this path with its file extension replaced (or stripped if `ext.is_empty()`).
    pub fn with_extension(&self, ext: &str) -> Self {
        let Some(stem) = self.file_stem() else {
            return self.clone();
        };
        let new_name = if ext.is_empty() {
            stem.to_string()
        } else {
            let clean_ext = ext.trim_start_matches('.');
            format!("{stem}.{clean_ext}")
        };
        match self.parent() {
            Some(parent) => parent.join(&new_name),
            None => Self::new(new_name, self.flavor),
        }
    }

    /// Computes a relative path that reaches `self` starting from `base`.
    ///
    /// Returns `None` if the two paths have incompatible flavors, rootedness, or Windows prefixes.
    pub fn relative_to(&self, base: &Self) -> Option<Self> {
        if self.flavor != base.flavor {
            return None;
        }
        let a_norm = self.normalize();
        let b_norm = base.normalize();
        let a = parse_path(&a_norm.raw, self.flavor);
        let b = parse_path(&b_norm.raw, self.flavor);

        if a.rooted != b.rooted || !a.prefix.eq_for_flavor(&b.prefix, self.flavor) {
            return None;
        }

        let a_segs: Vec<&str> = a
            .segments
            .iter()
            .filter_map(|s| match s {
                RawSeg::Normal(n) => Some(n.as_str()),
                RawSeg::Parent => Some(".."),
                RawSeg::Cur => None,
            })
            .collect();
        let b_segs: Vec<&str> = b
            .segments
            .iter()
            .filter_map(|s| match s {
                RawSeg::Normal(n) => Some(n.as_str()),
                RawSeg::Parent => Some(".."),
                RawSeg::Cur => None,
            })
            .collect();

        let seg_eq = |x: &str, y: &str| match self.flavor {
            PathFlavor::Posix => x == y,
            PathFlavor::Windows => x.eq_ignore_ascii_case(y),
        };

        let mut common = 0usize;
        while common < a_segs.len()
            && common < b_segs.len()
            && seg_eq(a_segs[common], b_segs[common])
        {
            common += 1;
        }

        // Cannot step up past an unresolved `..` remaining in `base`.
        if b_segs[common..].contains(&"..") {
            return None;
        }

        let mut rel: Vec<RawSeg> = Vec::new();
        for _ in common..b_segs.len() {
            rel.push(RawSeg::Parent);
        }
        for seg in &a_segs[common..] {
            if *seg == ".." {
                rel.push(RawSeg::Parent);
            } else {
                rel.push(RawSeg::Normal((*seg).to_string()));
            }
        }

        let rendered = format_parsed(self.flavor, &PathPrefix::None, false, &rel);
        Some(Self::new(rendered, self.flavor))
    }

    /// Converts directory separators to `target` flavor while preserving path structure.
    pub fn to_flavor(&self, target: PathFlavor) -> Self {
        if self.flavor == target {
            return self.clone();
        }
        let converted = match target {
            PathFlavor::Posix => self.raw.replace('\\', "/"),
            PathFlavor::Windows => self.raw.replace('/', "\\"),
        };
        Self::new(converted, target)
    }
}

impl fmt::Display for NoesisPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}
