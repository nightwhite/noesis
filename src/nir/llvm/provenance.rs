//! Executable toolchain recipe. Clang's dry-run resolves native CPU features, GCC/SDK
//! search paths and the *actual* linker; execute those same jobs, never a shell string.
//! Hashes the selected tool files, not their transitive shared libraries, SDK headers,
//! CRT or sysroot contents. Replacing those behind unchanged paths is out of scope.
//! Tools/inputs are assumed stable during one build; this is not cache authentication.
use super::emit::LlvmError;
use crate::nir::Blake3Hasher;
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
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

pub(crate) struct Job {
    pub tool: Tool,
    pub args: Vec<String>,
}
impl Job {
    pub fn output_arg(&self) -> Result<&str, LlvmError> {
        let mut paths = self
            .args
            .windows(2)
            .filter(|p| p[0] == "-o")
            .map(|p| p[1].as_str());
        let path = paths
            .next()
            .ok_or_else(|| unavailable("clang job has no output"))?;
        if paths.next().is_some() {
            return Err(unavailable("clang job has multiple outputs"));
        }
        Ok(path)
    }
    pub fn identify(&self, h: &mut Blake3Hasher, paths: &[(&str, u8)]) {
        self.tool.identify(h);
        field(h, &(self.args.len() as u64).to_le_bytes());
        for a in &self.args {
            if let Some((_, slot)) = paths.iter().find(|(p, _)| p == a) {
                field(h, &[*slot]);
            } else {
                field(h, &[0]);
                field(h, a.as_bytes());
            }
        }
    }
    pub fn run(&self, paths: &[(&str, &Path)], input: Option<&[u8]>) -> Result<(), LlvmError> {
        let mut cmd = Command::new(&self.tool.path);
        for a in &self.args {
            if let Some((_, p)) = paths.iter().find(|(p, _)| p == a) {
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
