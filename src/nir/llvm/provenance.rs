//! Executable toolchain recipe. Clang's dry-run resolves native CPU features, GCC/SDK
//! search paths and the *actual* linker; execute those same jobs, never a shell string.
//! Hashes the selected tool files, not their transitive shared libraries, SDK headers,
//! CRT or sysroot contents. Replacing those behind unchanged paths is out of scope.
//! Tools/inputs are assumed stable during one build; this is not cache authentication.
use super::emit::LlvmError;
use crate::nir::Blake3Hasher;
use std::{
    env,
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) fn field(h: &mut Blake3Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}
fn unavailable(msg: impl Into<String>) -> LlvmError {
    LlvmError::ToolchainNotFound(format!("executable provenance: {}", msg.into()))
}

#[derive(Clone)]
pub(crate) struct Tool {
    pub path: PathBuf,
    pub digest: [u8; 32],
}
impl Tool {
    pub fn resolve(name: &str) -> Result<Self, LlvmError> {
        let path = Path::new(name);
        let candidates: Vec<PathBuf> = if path.components().count() > 1 || path.is_absolute() {
            vec![path.to_owned()]
        } else {
            env::split_paths(&env::var_os("PATH").unwrap_or_default())
                .map(|p| p.join(path))
                .collect()
        };
        let path = candidates
            .into_iter()
            .find(|p| {
                let Ok(meta) = fs::metadata(p) else {
                    return false;
                };
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if meta.permissions().mode() & 0o111 == 0 {
                        return false;
                    }
                }
                meta.is_file()
            })
            .ok_or_else(|| unavailable(format!("cannot resolve tool `{name}`")))?;
        // Preserve argv[0]: e.g. ld.lld may be a symlink to a multi-call binary.
        let path = env::current_dir()
            .map_err(|e| unavailable(e.to_string()))?
            .join(path);
        let mut file = fs::File::open(&path)
            .map_err(|e| unavailable(format!("read {}: {e}", path.display())))?;
        let mut h = Blake3Hasher::new();
        let mut buf = [0; 65536];
        loop {
            let n = file
                .read(&mut buf)
                .map_err(|e| unavailable(format!("hash {}: {e}", path.display())))?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(Self {
            path,
            digest: h.finalize(),
        })
    }

    pub fn identify(&self, h: &mut Blake3Hasher) {
        field(h, self.path.as_os_str().as_encoded_bytes());
        field(h, &self.digest);
    }

    pub fn platform_library_dirs(&self, target: &str) -> Result<Vec<PathBuf>, LlvmError> {
        // Ask the resolved frontend, not a wrapping driver supplying project -L flags.
        let out = Command::new(&self.path)
            .arg(format!("--target={target}"))
            .arg("-print-search-dirs")
            .env_remove("LIBRARY_PATH")
            .output()
            .map_err(|e| unavailable(e.to_string()))?;
        let report = std::str::from_utf8(&out.stdout)
            .map_err(|_| unavailable("non UTF-8 compiler library directories"))?;
        let dirs = report
            .lines()
            .find_map(|line| line.strip_prefix("libraries: ="))
            .filter(|_| out.status.success())
            .ok_or_else(|| unavailable("cannot resolve default platform library directories"))?;
        Ok(env::split_paths(dirs).filter(|p| p.is_absolute()).collect())
    }

    pub fn jobs(&self, args: &[String]) -> Result<Vec<Job>, LlvmError> {
        let out = Command::new(&self.path)
            .arg("-###")
            .args(args)
            .output()
            .map_err(|e| unavailable(e.to_string()))?;
        let trace =
            String::from_utf8(out.stderr).map_err(|_| unavailable("non UTF-8 driver trace"))?;
        if !out.status.success()
            || trace
                .lines()
                .any(|l| !l.starts_with(' ') && l.contains(": error:"))
        {
            return Err(unavailable(format!(
                "cannot resolve driver recipe: {trace}"
            )));
        }
        let mut jobs = Vec::new();
        for line in trace.lines().filter(|l| l.trim_start().starts_with('"')) {
            let mut words = quoted_args(line)?.into_iter();
            let program = words
                .next()
                .ok_or_else(|| unavailable("missing job tool"))?;
            jobs.push(Job {
                tool: Tool::resolve(&program)?,
                args: words.collect(),
                env: Vec::new(),
            });
        }
        Ok(jobs)
    }
}

// clang::driver::Command::Print(..., Quote=true) double-quotes every argument,
// backslash-escaping special characters. Reject unknown/unquoted output, don't evaluate it.
fn quoted_args(line: &str) -> Result<Vec<String>, LlvmError> {
    let mut chars = line.trim_start().chars().peekable();
    let mut words = Vec::new();
    while chars.peek().is_some() {
        if chars.next() != Some('"') {
            return Err(unavailable("unsupported driver trace quoting"));
        }
        let mut word = String::new();
        loop {
            match chars.next() {
                Some('"') => break,
                Some('\\') => word.push(
                    chars
                        .next()
                        .ok_or_else(|| unavailable("truncated driver escape"))?,
                ),
                Some(c) => word.push(c),
                None => return Err(unavailable("unterminated driver argument")),
            }
        }
        words.push(word);
        if chars.peek().is_some_and(|c| !c.is_ascii_whitespace()) {
            return Err(unavailable("invalid driver trace separator"));
        }
        while chars.peek().is_some_and(|c| c.is_ascii_whitespace()) {
            chars.next();
        }
    }
    Ok(words)
}

#[derive(Clone)]
pub(crate) struct Job {
    pub tool: Tool,
    pub args: Vec<String>,
    env: Vec<(&'static str, Option<OsString>)>,
}
impl Job {
    // GNU ld consumes these directly, not via clang's printed argv. Snapshot
    // unset vs empty vs raw OS bytes, and restore that same value at execution.
    pub fn bind_link_inputs(
        &mut self,
        h: &mut Blake3Hasher,
        object: &str,
        runtime: Option<&str>,
        platform_dirs: &[PathBuf],
    ) -> Result<(usize, Vec<(usize, u8)>), LlvmError> {
        for name in [
            "LD_RUN_PATH",
            "LD_LIBRARY_PATH",
            "GNUTARGET",
            "LDEMULATION",
            "SOURCE_DATE_EPOCH",
        ] {
            let value = env::var_os(name);
            field(h, name.as_bytes());
            match &value {
                Some(v) => {
                    field(h, &[1]);
                    field(h, v.as_encoded_bytes());
                }
                None => field(h, &[0]),
            }
            self.env.push((name, value));
        }
        // Equivalent Clang driver/cc1 installation spellings can resolve to
        // the same physical platform directory (e.g. /usr/bin/../lib vs /usr/lib).
        let canonical_platform_dirs: Vec<_> = platform_dirs
            .iter()
            .filter_map(|p| p.canonicalize().ok())
            .filter(|p| p.is_dir())
            .collect();
        let mut args = self.args.iter().enumerate();
        let mut slots = vec![(self.output_index()?, 2)];
        let mut generated = None;
        let mut saw_runtime = false;
        while let Some((idx, arg)) = args.next() {
            if let Some((kind, suffix)) = arg
                .strip_prefix("-L")
                .map(|v| ('L', v))
                .or_else(|| arg.strip_prefix("-l").map(|v| ('l', v)))
            {
                let val = if suffix.is_empty() {
                    args.next()
                        .map(|(_, v)| v.as_str())
                        .ok_or_else(|| unavailable("missing library argument"))?
                } else {
                    suffix
                };
                if kind == 'l' {
                    if !matches!(val, "c" | "m" | "gcc" | "gcc_s" | "gcc_eh" | "unwind") {
                        return Err(unavailable(format!("unsupported explicit library request `{val}` (not a default platform runtime)")));
                    }
                } else {
                    // Allow only an actual compiler-default directory, including
                    // equivalent absolute aliases. The original argument is still
                    // hashed by identify(); bind its resolved destination as well.
                    let p = Path::new(val);
                    if p.is_absolute() {
                        match p.canonicalize() {
                            Ok(canonical) if canonical_platform_dirs.contains(&canonical) => {
                                field(h, b"platform-library-dir");
                                field(h, canonical.as_os_str().as_encoded_bytes());
                                continue;
                            }
                            // Clang can print nonexistent default directories. Keep the
                            // existing exact-default case, distinct from a resolved path.
                            Err(e)
                                if e.kind() == std::io::ErrorKind::NotFound
                                    && platform_dirs.iter().any(|d| d == p) =>
                            {
                                field(h, b"absent-platform-library-dir");
                                continue;
                            }
                            _ => {}
                        }
                    }
                    return Err(unavailable(format!(
                        "unsupported explicit library search directory `{val}`"
                    )));
                }
                continue;
            }
            match arg.as_str() {
                "-o" | "-m" | "-z" | "-dynamic-linker" | "--dynamic-linker"
                | "-rpath" | "--rpath" | "--hash-style" => {
                    args.next().ok_or_else(||unavailable("missing linker argument value"))?;
                    continue;
                }
                "-pie" | "-no-pie" | "--pie" | "--eh-frame-hdr" | "--build-id" | "--as-needed"
                | "--no-as-needed" | "-Bstatic" | "-Bdynamic" | "--start-group" | "--end-group"
                | "--push-state" | "--pop-state" | "-static" | "--gc-sections" | "--no-gc-sections"
                | "-s" | "-export-dynamic" | "--export-dynamic" | "-X" => continue,
                _ if ["--hash-style=","--build-id=","--rpath="]
                    .iter().any(|p|arg.starts_with(p)) => continue,
                _ if arg.starts_with('-') || arg.starts_with('@') => return Err(unavailable(
                    format!("unsupported linker argument `{arg}` (file/script provenance not established)"))),
                _ => {}
            }
            if arg == object {
                if generated.replace(idx).is_some() {
                    return Err(unavailable("ambiguous object input"));
                }
                slots.push((idx, 1));
                continue;
            }
            if runtime == Some(arg.as_str()) {
                if saw_runtime {
                    return Err(unavailable("ambiguous runtime input"));
                }
                saw_runtime = true;
                slots.push((idx, 3));
                continue;
            }
            // Positional objects/ordinary archives are explicit inputs, not just
            // paths. Scripts and thin archives may reference other files.
            let b = fs::read(arg)
                .map_err(|e| unavailable(format!("read linker input `{arg}`: {e}")))?;
            if !(b.starts_with(b"\x7fELF")
                || b.starts_with(b"!<arch>\n")
                || b.starts_with(b"\0asm")
                || b.starts_with(b"BC\xc0\xde"))
            {
                return Err(unavailable(format!("unsupported linker argument/input `{arg}` (not a self-contained object/archive)")));
            }
            field(h, arg.as_bytes());
            field(h, &crate::nir::blake3_256(&b));
        }
        if runtime.is_some() != saw_runtime {
            return Err(unavailable("missing linked runtime input"));
        }
        Ok((
            generated.ok_or_else(|| unavailable("missing codegen object input"))?,
            slots,
        ))
    }

    pub fn preprocessed_digest(&self, source: &[u8], output: usize) -> Result<[u8; 32], LlvmError> {
        let mut preprocess = self.clone();
        let emit = preprocess
            .args
            .iter_mut()
            .find(|a| a.as_str() == "-emit-obj")
            .ok_or_else(|| unavailable("C runtime job is not object emission"))?;
        *emit = "-E".into();
        let scratch = Scratch::new()?;
        let path = scratch.0.join("runtime.i");
        preprocess.run(&[(output, path.as_path())], Some(source))?;
        let bytes = fs::read(path)
            .map_err(|e| LlvmError::Io(format!("read preprocessed embedded C: {e}")))?;
        Ok(crate::nir::blake3_256(&bytes))
    }

    pub fn output_arg(&self) -> Result<&str, LlvmError> {
        Ok(&self.args[self.output_index()?])
    }
    pub fn output_index(&self) -> Result<usize, LlvmError> {
        let mut paths = self
            .args
            .windows(2)
            .enumerate()
            .filter_map(|(idx, p)| (p[0] == "-o").then_some(idx + 1));
        let path = paths
            .next()
            .ok_or_else(|| unavailable("clang job has no output"))?;
        if paths.next().is_some() {
            return Err(unavailable("clang job has multiple outputs"));
        }
        Ok(path)
    }
    pub fn identify(&self, h: &mut Blake3Hasher, paths: &[(usize, u8)]) {
        self.tool.identify(h);
        field(h, &(self.args.len() as u64).to_le_bytes());
        for (idx, a) in self.args.iter().enumerate() {
            if let Some((_, slot)) = paths.iter().find(|(p, _)| *p == idx) {
                field(h, &[*slot]);
            } else {
                field(h, &[0]);
                field(h, a.as_bytes());
            }
        }
    }
    pub fn run(&self, paths: &[(usize, &Path)], input: Option<&[u8]>) -> Result<(), LlvmError> {
        let mut cmd = Command::new(&self.tool.path);
        for (k, v) in &self.env {
            if let Some(value) = v {
                cmd.env(k, value);
            } else {
                cmd.env_remove(k);
            }
        }
        for (idx, a) in self.args.iter().enumerate() {
            if let Some((_, p)) = paths.iter().find(|(p, _)| *p == idx) {
                cmd.arg(p);
            } else {
                cmd.arg(a);
            }
        }
        let mut child = cmd
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| unavailable(format!("invoke {}: {e}", self.tool.path.display())))?;
        // Drain diagnostics while feeding IR/C. A tool that emits a long diagnostic
        // before consuming all stdin must not deadlock the driver on a full pipe.
        let stdin = child.stdin.take();
        let (out, sent) = std::thread::scope(|scope| {
            let writer = input
                .zip(stdin)
                .map(|(data, mut pipe)| scope.spawn(move || pipe.write_all(data)));
            let result = child.wait_with_output();
            let sent = writer
                .map(|t| t.join().expect("stdin writer panicked"))
                .transpose();
            (result, sent)
        });
        let out = out.map_err(|e| LlvmError::Io(e.to_string()))?;
        if !out.status.success() {
            return Err(LlvmError::CompilationFailed {
                tool: self.tool.path.display().to_string(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            });
        }
        sent.map_err(|e| LlvmError::Io(e.to_string()))?;
        Ok(())
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);
pub(crate) struct Scratch(pub PathBuf);
impl Scratch {
    pub fn new() -> Result<Self, LlvmError> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let path = std::env::temp_dir().join(format!(
                "noesis-link-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(LlvmError::Io(e.to_string())),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
