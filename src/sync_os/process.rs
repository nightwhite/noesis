//! Cross-platform child process builder and execution utilities (`std::process` parity).
//!
//! Provides [`ProcessCommand`], [`ProcessChild`], [`ProcessOutput`], [`ExitStatusInfo`],
//! and [`StdioMode`] with deadlock-free stdin piping, stdout/stderr capture, custom
//! environment overrides, working directory selection, and POSIX exit-signal reporting.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::str::Utf8Error;

/// Standard I/O stream configuration for spawned child processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StdioMode {
    /// Inherit the parent process's stream descriptor.
    Inherit,
    /// Connect a fresh OS pipe between parent and child.
    Piped,
    /// Redirect to `/dev/null` (or `NUL` on Windows).
    Null,
}

impl StdioMode {
    fn to_std(self) -> Stdio {
        match self {
            Self::Inherit => Stdio::inherit(),
            Self::Piped => Stdio::piped(),
            Self::Null => Stdio::null(),
        }
    }
}

/// Normalized exit status of a completed child process, including POSIX termination signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExitStatusInfo {
    code: Option<i32>,
    signal: Option<i32>,
    success: bool,
}

impl ExitStatusInfo {
    /// Converts a standard library [`ExitStatus`] into [`ExitStatusInfo`].
    pub fn from_std(status: ExitStatus) -> Self {
        #[cfg(unix)]
        let signal = {
            use std::os::unix::process::ExitStatusExt;
            status.signal()
        };
        #[cfg(not(unix))]
        let signal = None;

        Self {
            code: status.code(),
            signal,
            success: status.success(),
        }
    }

    /// Returns `true` if the process exited normally with code `0`.
    pub fn success(&self) -> bool {
        self.success
    }

    /// Normal exit code (`Some(n)`), or `None` if terminated by a signal.
    pub fn code(&self) -> Option<i32> {
        self.code
    }

    /// Terminating POSIX signal number on Unix, or `None` if exited normally / on non-Unix.
    pub fn signal(&self) -> Option<i32> {
        self.signal
    }
}

/// Captured output and exit status from a completed child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessOutput {
    pub status: ExitStatusInfo,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl ProcessOutput {
    /// Returns captured `stdout` as a UTF-8 string slice if valid UTF-8.
    pub fn stdout_str(&self) -> Result<&str, Utf8Error> {
        std::str::from_utf8(&self.stdout)
    }

    /// Returns captured `stderr` as a UTF-8 string slice if valid UTF-8.
    pub fn stderr_str(&self) -> Result<&str, Utf8Error> {
        std::str::from_utf8(&self.stderr)
    }

    /// Lossy UTF-8 decoding of captured `stdout`.
    pub fn stdout_utf8_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    /// Lossy UTF-8 decoding of captured `stderr`.
    pub fn stderr_utf8_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// Handle to a running child process spawned by [`ProcessCommand::spawn`].
#[derive(Debug)]
pub struct ProcessChild {
    inner: Child,
}

impl ProcessChild {
    /// Returns the OS-assigned process identifier (PID).
    pub fn id(&self) -> u32 {
        self.inner.id()
    }

    /// Takes ownership of the child's piped `stdin` handle, if configured with [`StdioMode::Piped`].
    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.inner.stdin.take()
    }

    /// Takes ownership of the child's piped `stdout` handle, if configured with [`StdioMode::Piped`].
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.inner.stdout.take()
    }

    /// Takes ownership of the child's piped `stderr` handle, if configured with [`StdioMode::Piped`].
    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.inner.stderr.take()
    }

    /// Polls whether the child process has exited without blocking.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatusInfo>> {
        self.inner
            .try_wait()
            .map(|opt| opt.map(ExitStatusInfo::from_std))
    }

    /// Blocks until the child process exits and returns its [`ExitStatusInfo`].
    pub fn wait(&mut self) -> io::Result<ExitStatusInfo> {
        self.inner.wait().map(ExitStatusInfo::from_std)
    }

    /// Waits for exit while draining piped `stdout` and `stderr` concurrently.
    pub fn wait_with_output(self) -> io::Result<ProcessOutput> {
        let out = self.inner.wait_with_output()?;
        Ok(ProcessOutput {
            status: ExitStatusInfo::from_std(out.status),
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }

    /// Forcefully terminates the child process (`SIGKILL` on Unix, `TerminateProcess` on Windows).
    pub fn kill(&mut self) -> io::Result<()> {
        self.inner.kill()
    }
}

/// Ergonomic child process command builder supporting pipes, environment overrides, and cwd.
#[derive(Debug, Clone)]
pub struct ProcessCommand {
    program: String,
    args: Vec<String>,
    env_clear: bool,
    env_overrides: BTreeMap<String, Option<String>>,
    cwd: Option<PathBuf>,
    stdin: Option<StdioMode>,
    stdout: Option<StdioMode>,
    stderr: Option<StdioMode>,
}

impl ProcessCommand {
    /// Creates a new command configured to execute `program`.
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            env_clear: false,
            env_overrides: BTreeMap::new(),
            cwd: None,
            stdin: None,
            stdout: None,
            stderr: None,
        }
    }

    /// Appends a single argument.
    pub fn arg(&mut self, arg: impl Into<String>) -> &mut Self {
        self.args.push(arg.into());
        self
    }

    /// Appends multiple arguments in order.
    pub fn args<I, S>(&mut self, args: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for a in args {
            self.args.push(a.into());
        }
        self
    }

    /// Inserts or overrides an environment variable for the child process.
    pub fn env(&mut self, key: impl Into<String>, val: impl Into<String>) -> &mut Self {
        self.env_overrides.insert(key.into(), Some(val.into()));
        self
    }

    /// Inserts or overrides multiple environment variables.
    pub fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (k, v) in vars {
            self.env_overrides.insert(k.into(), Some(v.into()));
        }
        self
    }

    /// Removes an environment variable from the child's environment.
    pub fn env_remove(&mut self, key: impl Into<String>) -> &mut Self {
        self.env_overrides.insert(key.into(), None);
        self
    }

    /// Clears the inherited environment; only variables set afterwards are passed to the child.
    pub fn env_clear(&mut self) -> &mut Self {
        self.env_clear = true;
        self.env_overrides.clear();
        self
    }

    /// Sets the working directory for the child process.
    pub fn current_dir(&mut self, dir: impl Into<PathBuf>) -> &mut Self {
        self.cwd = Some(dir.into());
        self
    }

    /// Configures how `stdin` is attached to the child process.
    pub fn stdin(&mut self, mode: StdioMode) -> &mut Self {
        self.stdin = Some(mode);
        self
    }

    /// Configures how `stdout` is attached to the child process.
    pub fn stdout(&mut self, mode: StdioMode) -> &mut Self {
        self.stdout = Some(mode);
        self
    }

    /// Configures how `stderr` is attached to the child process.
    pub fn stderr(&mut self, mode: StdioMode) -> &mut Self {
        self.stderr = Some(mode);
        self
    }

    /// Configured program path or name.
    pub fn program(&self) -> &str {
        &self.program
    }

    /// Configured argument slice.
    pub fn get_args(&self) -> &[String] {
        &self.args
    }

    fn build_std_command(
        &self,
        default_stdin: Option<StdioMode>,
        default_stdout: Option<StdioMode>,
        default_stderr: Option<StdioMode>,
    ) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args);
        if self.env_clear {
            cmd.env_clear();
        }
        for (k, v) in &self.env_overrides {
            match v {
                Some(val) => {
                    cmd.env(k, val);
                }
                None => {
                    cmd.env_remove(k);
                }
            }
        }
        if let Some(dir) = &self.cwd {
            cmd.current_dir(dir);
        }
        if let Some(m) = self.stdin.or(default_stdin) {
            cmd.stdin(m.to_std());
        }
        if let Some(m) = self.stdout.or(default_stdout) {
            cmd.stdout(m.to_std());
        }
        if let Some(m) = self.stderr.or(default_stderr) {
            cmd.stderr(m.to_std());
        }
        cmd
    }

    /// Spawns the child process and returns a handle to it.
    pub fn spawn(&self) -> io::Result<ProcessChild> {
        let mut cmd = self.build_std_command(None, None, None);
        let child = cmd.spawn()?;
        Ok(ProcessChild { inner: child })
    }

    /// Executes the command to completion and returns its exit status.
    pub fn status(&self) -> io::Result<ExitStatusInfo> {
        let mut cmd = self.build_std_command(None, None, None);
        cmd.status().map(ExitStatusInfo::from_std)
    }

    /// Executes the command, capturing `stdout` and `stderr` cleanly.
    pub fn output(&self) -> io::Result<ProcessOutput> {
        let mut cmd = self.build_std_command(
            Some(StdioMode::Null),
            Some(StdioMode::Piped),
            Some(StdioMode::Piped),
        );
        let out = cmd.output()?;
        Ok(ProcessOutput {
            status: ExitStatusInfo::from_std(out.status),
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }

    /// Executes the command, streaming `input` into piped `stdin` without pipe-buffer deadlock,
    /// closing `stdin` to signal EOF, and returning captured `stdout`, `stderr`, and status.
    pub fn output_with_stdin(&self, input: &[u8]) -> io::Result<ProcessOutput> {
        let mut cmd = self.build_std_command(
            Some(StdioMode::Piped),
            Some(StdioMode::Piped),
            Some(StdioMode::Piped),
        );
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let mut stdin = child.stdin.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "failed to open child stdin pipe")
        })?;

        std::thread::scope(|scope| {
            let writer = scope.spawn(move || -> io::Result<()> {
                let res = stdin.write_all(input);
                // Ignore BrokenPipe if child exited early without consuming all stdin.
                match res {
                    Ok(()) => Ok(()),
                    Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
                    Err(e) => Err(e),
                }
            });

            let out_res = child.wait_with_output();
            let write_res = writer
                .join()
                .map_err(|_| io::Error::other("stdin writer helper thread panicked"))?;
            write_res?;
            let out = out_res?;
            Ok(ProcessOutput {
                status: ExitStatusInfo::from_std(out.status),
                stdout: out.stdout,
                stderr: out.stderr,
            })
        })
    }
}
