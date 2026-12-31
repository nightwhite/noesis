//! `noesis-pg`: Production PostgreSQL Connection Pool, RAII Transactions with
//! Automatic `Drop` `ROLLBACK`, `FOR UPDATE` Row Locking, Dynamic `libpq` Probe,
//! and Offline Static SQL Linter (`noesis::eco_pkgs::pg_pool`).

use std::collections::{BTreeSet, HashMap};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::data_std::postgres::{PgClient, PgConnectConfig, PgQueryResult};

// =============================================================================
// Optional Dynamic `libpq` FFI Probe
// =============================================================================

/// Execution backend selected for PostgreSQL connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgBackendKind {
    /// Zero-dependency pure-Rust PostgreSQL v3.0 wire protocol (`data_std::postgres::PgClient`).
    PureRustWire,
    /// Dynamically loaded system `libpq` shared library.
    DynamicLibpq,
}

/// Result of probing the host system for a dynamically loadable `libpq` library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibpqProbe {
    pub libpq_available: bool,
    pub library_name: Option<&'static str>,
    pub default_backend: PgBackendKind,
}

/// Probes the host dynamic loader for `libpq` (`libpq.so.5` / `libpq.so` /
/// `libpq.dylib` / `libpq.dll`) without failing when absent.
///
/// Always reports [`PgBackendKind::PureRustWire`] as the default zero-dependency
/// backend so deployments work identically regardless of system libraries.
pub fn probe_libpq() -> LibpqProbe {
    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &["libpq.dylib", "libpq.5.dylib", "libpq.so.5"]
    } else if cfg!(windows) {
        &["libpq.dll"]
    } else {
        &["libpq.so.5", "libpq.so", "libpq.dylib"]
    };

    for &name in candidates {
        if dynamic_lib_exists(name) {
            return LibpqProbe {
                libpq_available: true,
                library_name: Some(name),
                default_backend: PgBackendKind::PureRustWire,
            };
        }
    }

    LibpqProbe {
        libpq_available: false,
        library_name: None,
        default_backend: PgBackendKind::PureRustWire,
    }
}

#[cfg(unix)]
fn dynamic_lib_exists(name: &str) -> bool {
    use std::ffi::{c_char, c_int, c_void, CString};

    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    let Ok(c_name) = CString::new(name) else {
        return false;
    };
    // SAFETY: `c_name` is a valid NUL-terminated C string; `dlopen` probes the
    // dynamic linker and returns null if absent. Any non-null handle is closed
    // immediately via `dlclose`.
    unsafe {
        let handle = dlopen(c_name.as_ptr(), RTLD_LAZY);
        if !handle.is_null() {
            let _ = dlclose(handle);
            return true;
        }
    }
    false
}

#[cfg(windows)]
fn dynamic_lib_exists(name: &str) -> bool {
    use std::ffi::{c_char, c_void, CString};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    let Ok(c_name) = CString::new(name) else {
        return false;
    };
    // SAFETY: `c_name` is a valid NUL-terminated C string; non-null HMODULE is
    // immediately released with `FreeLibrary`.
    unsafe {
        let handle = LoadLibraryA(c_name.as_ptr());
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
            return true;
        }
    }
    false
}

#[cfg(not(any(unix, windows)))]
fn dynamic_lib_exists(_name: &str) -> bool {
    false
}

// =============================================================================
// PgPool, PgPooledConn, and RAII PgTransaction
// =============================================================================

/// Configuration for [`PgPool`].
#[derive(Debug, Clone)]
pub struct PgPoolConfig {
    pub connect: PgConnectConfig,
    pub max_conns: usize,
    pub validate_on_checkout: bool,
    pub acquire_timeout: Option<Duration>,
}

/// Runtime telemetry snapshot for [`PgPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PgPoolStats {
    pub max_conns: usize,
    pub idle_conns: usize,
    pub active_conns: usize,
    pub created_conns: u64,
    pub reused_conns: u64,
    pub checkouts: u64,
    pub returns: u64,
    pub discarded_conns: u64,
    pub health_pings: u64,
}

struct PgPoolState {
    idle: Vec<PgClient>,
    active: usize,
}

struct PgPoolInner {
    config: PgPoolConfig,
    state: Mutex<PgPoolState>,
    available: Condvar,
    created_conns: AtomicU64,
    reused_conns: AtomicU64,
    checkouts: AtomicU64,
    returns: AtomicU64,
    discarded_conns: AtomicU64,
    health_pings: AtomicU64,
}

/// Thread-safe PostgreSQL connection pool with RAII connection return and
/// RAII transactions that automatically send `ROLLBACK` on `Drop`.
#[derive(Clone)]
pub struct PgPool {
    inner: Arc<PgPoolInner>,
}

impl PgPool {
    /// Creates a new [`PgPool`] from a full [`PgPoolConfig`].
    pub fn new(mut config: PgPoolConfig) -> Self {
        if config.max_conns == 0 {
            config.max_conns = 1;
        }
        Self {
            inner: Arc::new(PgPoolInner {
                config,
                state: Mutex::new(PgPoolState {
                    idle: Vec::new(),
                    active: 0,
                }),
                available: Condvar::new(),
                created_conns: AtomicU64::new(0),
                reused_conns: AtomicU64::new(0),
                checkouts: AtomicU64::new(0),
                returns: AtomicU64::new(0),
                discarded_conns: AtomicU64::new(0),
                health_pings: AtomicU64::new(0),
            }),
        }
    }

    /// Convenience constructor with default validation and timeout settings.
    pub fn connect(connect: PgConnectConfig, max_conns: usize) -> Self {
        Self::new(PgPoolConfig {
            connect,
            max_conns,
            validate_on_checkout: false,
            acquire_timeout: Some(Duration::from_secs(5)),
        })
    }

    /// Reports the host `libpq` probe result and default pure-Rust wire backend.
    pub fn backend_probe(&self) -> LibpqProbe {
        probe_libpq()
    }

    /// Returns a point-in-time snapshot of pool metrics.
    pub fn stats(&self) -> PgPoolStats {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        PgPoolStats {
            max_conns: self.inner.config.max_conns,
            idle_conns: guard.idle.len(),
            active_conns: guard.active,
            created_conns: self.inner.created_conns.load(Ordering::Relaxed),
            reused_conns: self.inner.reused_conns.load(Ordering::Relaxed),
            checkouts: self.inner.checkouts.load(Ordering::Relaxed),
            returns: self.inner.returns.load(Ordering::Relaxed),
            discarded_conns: self.inner.discarded_conns.load(Ordering::Relaxed),
            health_pings: self.inner.health_pings.load(Ordering::Relaxed),
        }
    }

    /// Checks out a pooled connection, reusing an idle connection when available
    /// or establishing a new TCP connection up to `max_conns`.
    pub fn get(&self) -> io::Result<PgPooledConn> {
        let deadline = self
            .inner
            .config
            .acquire_timeout
            .map(|d| Instant::now() + d);

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut reused_client: Option<PgClient> = None;

        loop {
            if let Some(client) = guard.idle.pop() {
                guard.active += 1;
                reused_client = Some(client);
                break;
            }
            if guard.active < self.inner.config.max_conns {
                guard.active += 1;
                break;
            }
            match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return Err(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            "PgPool exhausted: max_conns reached",
                        ));
                    }
                    let wait = dl.saturating_duration_since(now);
                    let (g, timeout_res) = self
                        .inner
                        .available
                        .wait_timeout(guard, wait)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if timeout_res.timed_out()
                        && guard.idle.is_empty()
                        && guard.active >= self.inner.config.max_conns
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            "PgPool exhausted: max_conns reached",
                        ));
                    }
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "PgPool exhausted: max_conns reached",
                    ));
                }
            }
        }
        drop(guard);

        let client = if let Some(mut c) = reused_client {
            if self.inner.config.validate_on_checkout {
                self.inner.health_pings.fetch_add(1, Ordering::Relaxed);
                if c.query("SELECT 1").is_err() {
                    self.inner.discarded_conns.fetch_add(1, Ordering::Relaxed);
                    match PgClient::connect(&self.inner.config.connect) {
                        Ok(fresh) => {
                            self.inner.created_conns.fetch_add(1, Ordering::Relaxed);
                            fresh
                        }
                        Err(err) => {
                            self.release_slot_on_connect_err();
                            return Err(err);
                        }
                    }
                } else {
                    self.inner.reused_conns.fetch_add(1, Ordering::Relaxed);
                    c
                }
            } else {
                self.inner.reused_conns.fetch_add(1, Ordering::Relaxed);
                c
            }
        } else {
            match PgClient::connect(&self.inner.config.connect) {
                Ok(c) => {
                    self.inner.created_conns.fetch_add(1, Ordering::Relaxed);
                    c
                }
                Err(err) => {
                    self.release_slot_on_connect_err();
                    return Err(err);
                }
            }
        };

        self.inner.checkouts.fetch_add(1, Ordering::Relaxed);
        Ok(PgPooledConn {
            pool: Arc::clone(&self.inner),
            client: Some(client),
            broken: false,
        })
    }

    fn release_slot_on_connect_err(&self) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.active = guard.active.saturating_sub(1);
        self.inner.available.notify_one();
    }

    /// Runs `SELECT 1` on a pooled connection to verify server liveness.
    pub fn health_ping(&self) -> io::Result<bool> {
        let mut conn = self.get()?;
        self.inner.health_pings.fetch_add(1, Ordering::Relaxed);
        conn.query("SELECT 1")?;
        Ok(true)
    }

    /// Executes a simple SQL query on a pooled connection.
    pub fn query(&self, sql: &str) -> io::Result<PgQueryResult> {
        let mut conn = self.get()?;
        conn.query(sql)
    }

    /// Executes a parameterized SQL query (`$1`, `$2`, ...) on a pooled connection.
    pub fn query_params(&self, sql: &str, params: &[Option<&str>]) -> io::Result<PgQueryResult> {
        let mut conn = self.get()?;
        conn.query_params(sql, params)
    }

    /// Executes a row-locking `SELECT * FROM <table> WHERE <where_clause> FOR UPDATE [SKIP LOCKED]`.
    pub fn select_for_update(
        &self,
        table: &str,
        where_clause: &str,
        params: &[Option<&str>],
        skip_locked: bool,
    ) -> io::Result<PgQueryResult> {
        let mut conn = self.get()?;
        conn.select_for_update(table, where_clause, params, skip_locked)
    }

    /// Starts a transaction (`BEGIN`) and returns an RAII [`PgTransaction`] guard.
    ///
    /// If the returned guard is dropped without calling [`PgTransaction::commit`],
    /// its [`Drop`] implementation automatically sends `ROLLBACK`.
    pub fn begin(&self) -> io::Result<PgTransaction> {
        let mut conn = self.get()?;
        if let Err(err) = conn.query("BEGIN") {
            conn.mark_broken();
            return Err(err);
        }
        Ok(PgTransaction {
            conn: Some(conn),
            finished: false,
        })
    }
}

/// RAII handle to a checked-out PostgreSQL connection.
///
/// Automatically returns the underlying connection to [`PgPool`] on [`Drop`].
pub struct PgPooledConn {
    pool: Arc<PgPoolInner>,
    client: Option<PgClient>,
    broken: bool,
}

impl PgPooledConn {
    /// Executes a simple SQL query. Marks the connection broken on I/O errors.
    pub fn query(&mut self, sql: &str) -> io::Result<PgQueryResult> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("connection already returned to pool"))?;
        let res = client.query(sql);
        if let Err(ref e) = res {
            if is_transport_error(e) {
                self.broken = true;
            }
        }
        res
    }

    /// Executes a parameterized extended-protocol SQL query.
    pub fn query_params(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> io::Result<PgQueryResult> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("connection already returned to pool"))?;
        let res = client.query_params(sql, params);
        if let Err(ref e) = res {
            if is_transport_error(e) {
                self.broken = true;
            }
        }
        res
    }

    /// Executes a row-locking `SELECT * FROM <table> WHERE <where_clause> FOR UPDATE [SKIP LOCKED]`.
    pub fn select_for_update(
        &mut self,
        table: &str,
        where_clause: &str,
        params: &[Option<&str>],
        skip_locked: bool,
    ) -> io::Result<PgQueryResult> {
        let sql = build_select_for_update_sql("*", table, where_clause, skip_locked)?;
        self.query_params(&sql, params)
    }

    /// Marks this connection broken so it will be discarded instead of returned to the pool.
    pub fn mark_broken(&mut self) {
        self.broken = true;
    }
}

impl Drop for PgPooledConn {
    fn drop(&mut self) {
        let Some(client) = self.client.take() else {
            return;
        };
        let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.active = guard.active.saturating_sub(1);
        if self.broken || guard.idle.len() >= self.pool.config.max_conns {
            drop(client);
            self.pool.discarded_conns.fetch_add(1, Ordering::Relaxed);
        } else {
            guard.idle.push(client);
            self.pool.returns.fetch_add(1, Ordering::Relaxed);
        }
        self.pool.available.notify_one();
    }
}

/// RAII PostgreSQL transaction guard.
///
/// Created by [`PgPool::begin`] (which sends `BEGIN`). Calling [`PgTransaction::commit`]
/// issues `COMMIT`. If dropped without committing (early return, `?`, or panic unwind),
/// [`Drop`] automatically issues `ROLLBACK` before returning the connection to the pool.
pub struct PgTransaction {
    conn: Option<PgPooledConn>,
    finished: bool,
}

impl PgTransaction {
    /// Executes a simple SQL query within this transaction.
    pub fn query(&mut self, sql: &str) -> io::Result<PgQueryResult> {
        self.conn
            .as_mut()
            .ok_or_else(|| io::Error::other("transaction already closed"))?
            .query(sql)
    }

    /// Executes a parameterized SQL query within this transaction.
    pub fn query_params(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> io::Result<PgQueryResult> {
        self.conn
            .as_mut()
            .ok_or_else(|| io::Error::other("transaction already closed"))?
            .query_params(sql, params)
    }

    /// Executes a row-locking `SELECT * FROM <table> WHERE <where_clause> FOR UPDATE [SKIP LOCKED]`.
    pub fn select_for_update(
        &mut self,
        table: &str,
        where_clause: &str,
        params: &[Option<&str>],
        skip_locked: bool,
    ) -> io::Result<PgQueryResult> {
        self.conn
            .as_mut()
            .ok_or_else(|| io::Error::other("transaction already closed"))?
            .select_for_update(table, where_clause, params, skip_locked)
    }

    /// Commits the transaction by sending `COMMIT` and returning the connection to the pool.
    pub fn commit(mut self) -> io::Result<()> {
        self.finished = true;
        if let Some(mut conn) = self.conn.take() {
            if let Err(err) = conn.query("COMMIT") {
                conn.mark_broken();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Explicitly rolls back the transaction by sending `ROLLBACK`.
    pub fn rollback(mut self) -> io::Result<()> {
        self.finished = true;
        if let Some(mut conn) = self.conn.take() {
            if let Err(err) = conn.query("ROLLBACK") {
                conn.mark_broken();
                return Err(err);
            }
        }
        Ok(())
    }
}

impl Drop for PgTransaction {
    fn drop(&mut self) {
        if !self.finished {
            if let Some(mut conn) = self.conn.take() {
                if conn.query("ROLLBACK").is_err() {
                    conn.mark_broken();
                }
            }
            self.finished = true;
        }
    }
}

/// Constructs a validated `SELECT <columns> FROM <table> WHERE <where_clause> FOR UPDATE [SKIP LOCKED]` query.
pub fn build_select_for_update_sql(
    columns: &str,
    table: &str,
    where_clause: &str,
    skip_locked: bool,
) -> io::Result<String> {
    if table.is_empty()
        || !table
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid SQL table identifier: {table}"),
        ));
    }
    let suffix = if skip_locked {
        "FOR UPDATE SKIP LOCKED"
    } else {
        "FOR UPDATE"
    };
    let trimmed_where = where_clause.trim();
    if trimmed_where.is_empty() {
        Ok(format!("SELECT {columns} FROM {table} {suffix}"))
    } else {
        Ok(format!(
            "SELECT {columns} FROM {table} WHERE {trimmed_where} {suffix}"
        ))
    }
}

fn is_transport_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::TimedOut
    )
}

// =============================================================================
// Offline Static SQL Linter (`sql_lint_check`)
// =============================================================================

/// Diagnostic severity emitted by [`sql_lint_check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlSeverity {
    Error,
    Warning,
}

/// Machine-readable diagnostic code emitted by [`sql_lint_check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlLintCode {
    UnbalancedQuote,
    UnbalancedParen,
    UnclosedComment,
    InvalidZeroPlaceholder,
    PlaceholderOutOfRange,
    PlaceholderGap,
    UnusedBoundParams,
    UnguardedMutation,
    SuspiciousInterpolation,
}

/// Single diagnostic produced by [`sql_lint_check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlDiagnostic {
    pub severity: SqlSeverity,
    pub code: SqlLintCode,
    pub message: String,
    pub offset: usize,
}

/// Offline static verifier for PostgreSQL SQL strings and bound parameter counts.
///
/// Checks:
/// - Unbalanced single/double quotes, parentheses, and unclosed `/* */` block comments
/// - `$N` placeholders: rejects `$0`, rejects `$N > param_count`, warns on gaps
///   (e.g. `$1` and `$3` without `$2`) and unused bound parameters
/// - Unguarded `DELETE` or `UPDATE` statements lacking a top-level `WHERE` clause
/// - Suspicious raw string interpolation markers (`{}`, `{name}`, `${...}`, `%s`)
pub fn sql_lint_check(sql: &str, param_count: usize) -> Vec<SqlDiagnostic> {
    let mut diags = Vec::new();
    let bytes = sql.as_bytes();
    let len = bytes.len();

    let mut i = 0usize;
    let mut paren_depth: i32 = 0;
    let mut placeholders: BTreeSet<usize> = BTreeSet::new();
    let mut reported_zero = false;
    let mut reported_oor: BTreeSet<usize> = BTreeSet::new();

    // Per-statement word tracking (top-level paren_depth == 0)
    let mut stmt_start = 0usize;
    let mut stmt_first_kw: Option<String> = None;
    let mut stmt_has_where = false;

    let finalize_stmt = |start: usize,
                         first_kw: &mut Option<String>,
                         has_where: &mut bool,
                         diags: &mut Vec<SqlDiagnostic>| {
        if let Some(kw) = first_kw.take() {
            if (kw == "DELETE" || kw == "UPDATE") && !*has_where {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Warning,
                    code: SqlLintCode::UnguardedMutation,
                    message: format!("unguarded `{kw}` statement without a `WHERE` clause"),
                    offset: start,
                });
            }
        }
        *has_where = false;
    };

    while i < len {
        let b = bytes[i];

        // Line comment: -- ... \n
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Block comment: /* ... */
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Error,
                    code: SqlLintCode::UnclosedComment,
                    message: "unclosed `/*` block comment".to_string(),
                    offset: start,
                });
                break;
            }
            continue;
        }

        // Single-quoted string literal ('...' with '' escapes)
        if b == b'\'' {
            let start = i;
            i += 1;
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\'' {
                    if i + 1 < len && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Error,
                    code: SqlLintCode::UnbalancedQuote,
                    message: "unterminated single-quoted string literal".to_string(),
                    offset: start,
                });
                break;
            }
            // Check inside string literal for suspicious interpolation markers
            let inner = &sql[start + 1..i - 1];
            if has_suspicious_interpolation(inner) {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Warning,
                    code: SqlLintCode::SuspiciousInterpolation,
                    message: "suspicious string interpolation marker inside SQL string literal"
                        .to_string(),
                    offset: start,
                });
            }
            continue;
        }

        // Double-quoted identifier ("..." with "" escapes)
        if b == b'"' {
            let start = i;
            i += 1;
            let mut closed = false;
            while i < len {
                if bytes[i] == b'"' {
                    if i + 1 < len && bytes[i + 1] == b'"' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Error,
                    code: SqlLintCode::UnbalancedQuote,
                    message: "unterminated double-quoted identifier".to_string(),
                    offset: start,
                });
                break;
            }
            continue;
        }

        // Parentheses
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth -= 1;
            if paren_depth < 0 {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Error,
                    code: SqlLintCode::UnbalancedParen,
                    message: "unexpected closing parenthesis `)`".to_string(),
                    offset: i,
                });
                paren_depth = 0;
            }
            i += 1;
            continue;
        }

        // Statement separator
        if b == b';' {
            finalize_stmt(
                stmt_start,
                &mut stmt_first_kw,
                &mut stmt_has_where,
                &mut diags,
            );
            i += 1;
            stmt_start = i;
            continue;
        }

        // Suspicious JS/template interpolation `${...}`
        if b == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
            diags.push(SqlDiagnostic {
                severity: SqlSeverity::Warning,
                code: SqlLintCode::SuspiciousInterpolation,
                message: "suspicious `${...}` template interpolation marker in SQL".to_string(),
                offset: i,
            });
            i += 2;
            continue;
        }

        // Suspicious Rust/Python `{}` or `{ident}` interpolation outside quotes
        if b == b'{' {
            if let Some(end) = find_brace_interpolation(bytes, i) {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Warning,
                    code: SqlLintCode::SuspiciousInterpolation,
                    message: "suspicious `{...}` format interpolation marker in SQL".to_string(),
                    offset: i,
                });
                i = end + 1;
                continue;
            }
        }

        // Suspicious `%s` printf-style interpolation outside quotes
        if b == b'%' && i + 1 < len && bytes[i + 1] == b's' {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let next_ok = i + 2 >= len || !bytes[i + 2].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Warning,
                    code: SqlLintCode::SuspiciousInterpolation,
                    message: "suspicious `%s` format placeholder in SQL".to_string(),
                    offset: i,
                });
                i += 2;
                continue;
            }
        }

        // PostgreSQL placeholder `$N`
        if b == b'$' && i + 1 < len && bytes[i + 1].is_ascii_digit() {
            let start = i;
            i += 1;
            let num_start = i;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(n) = sql[num_start..i].parse::<usize>() {
                if n == 0 {
                    if !reported_zero {
                        diags.push(SqlDiagnostic {
                            severity: SqlSeverity::Error,
                            code: SqlLintCode::InvalidZeroPlaceholder,
                            message: "PostgreSQL placeholders are 1-indexed; `$0` is invalid"
                                .to_string(),
                            offset: start,
                        });
                        reported_zero = true;
                    }
                } else {
                    placeholders.insert(n);
                    if n > param_count && reported_oor.insert(n) {
                        diags.push(SqlDiagnostic {
                            severity: SqlSeverity::Error,
                            code: SqlLintCode::PlaceholderOutOfRange,
                            message: format!(
                                "placeholder `${n}` exceeds bound parameter count ({param_count})"
                            ),
                            offset: start,
                        });
                    }
                }
            }
            continue;
        }

        // SQL keywords / identifiers
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if paren_depth == 0 {
                let word = sql[start..i].to_ascii_uppercase();
                if stmt_first_kw.is_none() {
                    stmt_start = start;
                    stmt_first_kw = Some(word.clone());
                }
                if word == "WHERE" {
                    stmt_has_where = true;
                }
            }
            continue;
        }

        i += 1;
    }

    finalize_stmt(
        stmt_start,
        &mut stmt_first_kw,
        &mut stmt_has_where,
        &mut diags,
    );

    if paren_depth > 0 {
        diags.push(SqlDiagnostic {
            severity: SqlSeverity::Error,
            code: SqlLintCode::UnbalancedParen,
            message: format!("{paren_depth} unclosed opening parenthesis `(`"),
            offset: len,
        });
    }

    // Check placeholder gaps (e.g. $1 and $3 used, $2 missing)
    if let Some(&max_ph) = placeholders.iter().next_back() {
        for idx in 1..max_ph {
            if !placeholders.contains(&idx) {
                diags.push(SqlDiagnostic {
                    severity: SqlSeverity::Warning,
                    code: SqlLintCode::PlaceholderGap,
                    message: format!("placeholder `${idx}` is skipped before `${max_ph}`"),
                    offset: 0,
                });
            }
        }
        if param_count > max_ph {
            diags.push(SqlDiagnostic {
                severity: SqlSeverity::Warning,
                code: SqlLintCode::UnusedBoundParams,
                message: format!(
                    "{param_count} parameters bound, but highest SQL placeholder is `${max_ph}`"
                ),
                offset: 0,
            });
        }
    } else if param_count > 0 && !reported_zero {
        diags.push(SqlDiagnostic {
            severity: SqlSeverity::Warning,
            code: SqlLintCode::UnusedBoundParams,
            message: format!(
                "{param_count} parameters bound, but SQL contains no `$N` placeholders"
            ),
            offset: 0,
        });
    }

    diags
}

fn find_brace_interpolation(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = start + 1;
    while j < bytes.len() {
        let c = bytes[j];
        if c == b'}' {
            return Some(j);
        }
        if !(c.is_ascii_alphanumeric() || c == b'_' || c == b':' || c == b'?') {
            return None;
        }
        j += 1;
    }
    None
}

fn has_suspicious_interpolation(inner: &str) -> bool {
    let bytes = inner.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            return true;
        }
        if bytes[i] == b'{' && find_brace_interpolation(bytes, i).is_some() {
            return true;
        }
        if bytes[i] == b'%' && i + 1 < bytes.len() && bytes[i + 1] == b's' {
            return true;
        }
    }
    false
}

// =============================================================================
// Recording Loopback Postgres v3.0 Mock Server (Self-Contained, Zero Conflicts)
// =============================================================================

/// Live loopback PostgreSQL v3.0 TCP server that records every SQL command
/// received (simple and extended protocol) and counts accepted connections.
pub struct PgRecordingMockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<String>>>,
    accepted: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

impl PgRecordingMockServer {
    /// Starts the recording PostgreSQL mock server on `127.0.0.1:0`.
    pub fn start() -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let recorded: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_loop = Arc::clone(&recorded);
        let accepted = Arc::new(AtomicUsize::new(0));
        let acc_loop = Arc::clone(&accepted);
        let kv: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));

        let thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_loop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if stop_loop.load(Ordering::Relaxed) {
                            break;
                        }
                        let _ = stream.set_nodelay(true);
                        acc_loop.fetch_add(1, Ordering::SeqCst);
                        let rec = Arc::clone(&rec_loop);
                        let st = Arc::clone(&kv);
                        let stop_c = Arc::clone(&stop_loop);
                        workers.push(thread::spawn(move || {
                            handle_recording_pg_conn(stream, rec, st, stop_c);
                        }));
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        Ok(Self {
            addr,
            stop,
            recorded,
            accepted,
            thread: Some(thread),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns a snapshot of every SQL command received in arrival order.
    pub fn recorded_sqls(&self) -> Vec<String> {
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the total number of TCP client connections accepted.
    pub fn accepted_connections(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }
}

impl Drop for PgRecordingMockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn handle_recording_pg_conn(
    mut stream: TcpStream,
    recorded: Arc<Mutex<Vec<String>>>,
    kv: Arc<Mutex<HashMap<String, String>>>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let mut len_buf = [0u8; 4];
    if stream.read_exact(&mut len_buf).is_err() {
        return;
    }
    let total_len = u32::from_be_bytes(len_buf) as usize;
    if !(8..=8192).contains(&total_len) {
        return;
    }
    let mut startup = vec![0u8; total_len - 4];
    if stream.read_exact(&mut startup).is_err() {
        return;
    }

    // AuthenticationOk + ReadyForQuery('I')
    if write_pg_frame(&mut stream, b'R', &0u32.to_be_bytes()).is_err() {
        return;
    }
    if write_pg_frame(&mut stream, b'Z', b"I").is_err() {
        return;
    }

    let _ = stream.set_read_timeout(Some(Duration::from_millis(40)));
    let mut last_sql = String::new();
    let mut last_params: Vec<Option<String>> = Vec::new();
    let mut in_tx = false;

    while !stop.load(Ordering::Relaxed) {
        let (tag, payload) = match read_pg_frame(&mut stream) {
            Ok(m) => m,
            Err(ref e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => break,
        };

        match tag {
            b'Q' => {
                let (sql, _) = read_cstr(&payload, 0);
                recorded
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(sql.clone());
                exec_recording_sql(&mut stream, &sql, &[], &kv, &mut in_tx);
                let tx_status: &[u8] = if in_tx { b"T" } else { b"I" };
                let _ = write_pg_frame(&mut stream, b'Z', tx_status);
            }
            b'P' => {
                let (_, pos) = read_cstr(&payload, 0);
                let (sql, _) = read_cstr(&payload, pos);
                last_sql = sql;
                let _ = write_pg_frame(&mut stream, b'1', &[]);
            }
            b'B' => {
                let (_, p1) = read_cstr(&payload, 0);
                let (_, mut pos) = read_cstr(&payload, p1);
                if pos + 2 <= payload.len() {
                    let nfmt =
                        u16::from_be_bytes(payload[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2 + nfmt * 2;
                }
                last_params.clear();
                if pos + 2 <= payload.len() {
                    let nparams =
                        u16::from_be_bytes(payload[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    for _ in 0..nparams {
                        if pos + 4 > payload.len() {
                            break;
                        }
                        let plen = i32::from_be_bytes(payload[pos..pos + 4].try_into().unwrap());
                        pos += 4;
                        if plen < 0 {
                            last_params.push(None);
                        } else {
                            let l = (plen as usize).min(payload.len().saturating_sub(pos));
                            last_params.push(Some(
                                String::from_utf8_lossy(&payload[pos..pos + l]).to_string(),
                            ));
                            pos += l;
                        }
                    }
                }
                let _ = write_pg_frame(&mut stream, b'2', &[]);
            }
            b'D' => {}
            b'E' => {
                recorded
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(last_sql.clone());
                exec_recording_sql(&mut stream, &last_sql, &last_params, &kv, &mut in_tx);
            }
            b'S' => {
                let tx_status: &[u8] = if in_tx { b"T" } else { b"I" };
                let _ = write_pg_frame(&mut stream, b'Z', tx_status);
            }
            b'X' => break,
            _ => {}
        }
    }
}

fn exec_recording_sql(
    stream: &mut TcpStream,
    sql: &str,
    params: &[Option<String>],
    kv: &Arc<Mutex<HashMap<String, String>>>,
    in_tx: &mut bool,
) {
    let up = sql.trim().to_ascii_uppercase();
    if up == "BEGIN" || up.starts_with("BEGIN ") {
        *in_tx = true;
        let _ = write_pg_frame(stream, b'C', b"BEGIN\0");
    } else if up == "COMMIT" || up.starts_with("COMMIT ") {
        *in_tx = false;
        let _ = write_pg_frame(stream, b'C', b"COMMIT\0");
    } else if up == "ROLLBACK" || up.starts_with("ROLLBACK ") {
        *in_tx = false;
        let _ = write_pg_frame(stream, b'C', b"ROLLBACK\0");
    } else if up.starts_with("INSERT") {
        if let (Some(Some(k)), Some(Some(v))) = (params.first(), params.get(1)) {
            kv.lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(k.clone(), v.clone());
        }
        let _ = write_pg_frame(stream, b'C', b"INSERT 0 1\0");
    } else {
        send_mock_row_desc(stream, &["id", "val"]);
        let p0 = params.first().and_then(|o| o.as_deref()).unwrap_or("1");
        send_mock_data_row(stream, &[Some(p0), Some("ok")]);
        let _ = write_pg_frame(stream, b'C', b"SELECT 1\0");
    }
}

fn write_pg_frame(stream: &mut TcpStream, tag: u8, payload: &[u8]) -> io::Result<()> {
    let len = (payload.len() + 4) as u32;
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(tag);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(payload);
    stream.write_all(&frame)?;
    stream.flush()
}

fn read_pg_frame(stream: &mut TcpStream) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_be_bytes(hdr[1..5].try_into().unwrap()) as usize;
    if len < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PG message length",
        ));
    }
    let mut payload = vec![0u8; len - 4];
    stream.read_exact(&mut payload)?;
    Ok((tag, payload))
}

fn read_cstr(buf: &[u8], start: usize) -> (String, usize) {
    let end = buf[start..]
        .iter()
        .position(|&b| b == 0)
        .map(|p| start + p)
        .unwrap_or(buf.len());
    (
        String::from_utf8_lossy(&buf[start..end]).to_string(),
        (end + 1).min(buf.len()),
    )
}

fn send_mock_row_desc(stream: &mut TcpStream, cols: &[&str]) {
    let mut p = Vec::new();
    p.extend_from_slice(&(cols.len() as u16).to_be_bytes());
    for c in cols {
        p.extend_from_slice(c.as_bytes());
        p.push(0);
        p.extend_from_slice(&[0u8; 18]);
    }
    let _ = write_pg_frame(stream, b'T', &p);
}

fn send_mock_data_row(stream: &mut TcpStream, vals: &[Option<&str>]) {
    let mut p = Vec::new();
    p.extend_from_slice(&(vals.len() as u16).to_be_bytes());
    for v in vals {
        match v {
            Some(s) => {
                p.extend_from_slice(&(s.len() as i32).to_be_bytes());
                p.extend_from_slice(s.as_bytes());
            }
            None => p.extend_from_slice(&(-1i32).to_be_bytes()),
        }
    }
    let _ = write_pg_frame(stream, b'D', &p);
}
