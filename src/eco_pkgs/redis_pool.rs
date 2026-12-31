//! `noesis-redis`: Production Redis Connection Pool, SHA-1 `EVALSHA` with
//! Transparent `NOSCRIPT` -> `EVAL` Warmup, `TIME`, and RAII Distributed Lock
//! (`noesis::eco_pkgs::redis_pool`).

use std::collections::HashMap;
use std::io::{self, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::data_std::redis::{decode_resp_value, encode_resp_value, RedisClient, RespValue};

// =============================================================================
// FIPS 180-4 SHA-1 (Zero External Deps, Zero Unsafe — Required for Redis EVALSHA)
// =============================================================================

/// Computes the 20-byte FIPS 180-4 SHA-1 digest of `data` (used by Redis `EVALSHA`).
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xefcd_ab89;
    let mut h2: u32 = 0x98ba_dcfe;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xc3d2_e1f0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(chunk.try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc_u32),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Computes the lowercase 40-character hexadecimal SHA-1 digest of `data`.
pub fn sha1_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha1(data);
    let mut s = String::with_capacity(40);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

// =============================================================================
// RedisPool, RedisPooledConn, EVALSHA Cache, TIME, and RAII RedisDistLock
// =============================================================================

/// Configuration for [`RedisPool`].
#[derive(Debug, Clone)]
pub struct RedisPoolConfig {
    pub addr: SocketAddr,
    pub max_conns: usize,
    pub acquire_timeout: Option<Duration>,
}

/// Runtime metrics snapshot for [`RedisPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedisPoolStats {
    pub max_conns: usize,
    pub idle_conns: usize,
    pub active_conns: usize,
    pub created_conns: u64,
    pub reused_conns: u64,
    pub checkouts: u64,
    pub returns: u64,
    pub discarded_conns: u64,
    pub evalsha_hits: u64,
    pub evalsha_fallbacks: u64,
}

struct RedisPoolState {
    idle: Vec<RedisClient>,
    active: usize,
}

struct RedisPoolInner {
    config: RedisPoolConfig,
    state: Mutex<RedisPoolState>,
    available: Condvar,
    created_conns: AtomicU64,
    reused_conns: AtomicU64,
    checkouts: AtomicU64,
    returns: AtomicU64,
    discarded_conns: AtomicU64,
    evalsha_hits: AtomicU64,
    evalsha_fallbacks: AtomicU64,
}

/// Canonical Lua script for atomic token-checked lock release.
pub const DIST_LOCK_RELEASE_LUA: &str = r#"if redis.call("GET", KEYS[1]) == ARGV[1] then return redis.call("DEL", KEYS[1]) else return 0 end"#;

/// Thread-safe Redis connection pool built on [`RedisClient`].
#[derive(Clone)]
pub struct RedisPool {
    inner: Arc<RedisPoolInner>,
}

impl RedisPool {
    /// Creates a new [`RedisPool`].
    pub fn new(mut config: RedisPoolConfig) -> Self {
        if config.max_conns == 0 {
            config.max_conns = 1;
        }
        Self {
            inner: Arc::new(RedisPoolInner {
                config,
                state: Mutex::new(RedisPoolState {
                    idle: Vec::new(),
                    active: 0,
                }),
                available: Condvar::new(),
                created_conns: AtomicU64::new(0),
                reused_conns: AtomicU64::new(0),
                checkouts: AtomicU64::new(0),
                returns: AtomicU64::new(0),
                discarded_conns: AtomicU64::new(0),
                evalsha_hits: AtomicU64::new(0),
                evalsha_fallbacks: AtomicU64::new(0),
            }),
        }
    }

    /// Returns a point-in-time snapshot of pool metrics.
    pub fn stats(&self) -> RedisPoolStats {
        let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        RedisPoolStats {
            max_conns: self.inner.config.max_conns,
            idle_conns: guard.idle.len(),
            active_conns: guard.active,
            created_conns: self.inner.created_conns.load(Ordering::Relaxed),
            reused_conns: self.inner.reused_conns.load(Ordering::Relaxed),
            checkouts: self.inner.checkouts.load(Ordering::Relaxed),
            returns: self.inner.returns.load(Ordering::Relaxed),
            discarded_conns: self.inner.discarded_conns.load(Ordering::Relaxed),
            evalsha_hits: self.inner.evalsha_hits.load(Ordering::Relaxed),
            evalsha_fallbacks: self.inner.evalsha_fallbacks.load(Ordering::Relaxed),
        }
    }

    /// Checks out a pooled Redis connection, returning an RAII [`RedisPooledConn`].
    pub fn checkout(&self) -> io::Result<RedisPooledConn> {
        let deadline = self
            .inner
            .config
            .acquire_timeout
            .map(|d| Instant::now() + d);

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut reused: Option<RedisClient> = None;

        loop {
            if let Some(client) = guard.idle.pop() {
                guard.active += 1;
                reused = Some(client);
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
                            "RedisPool exhausted: max_conns reached",
                        ));
                    }
                    let (g, timeout_res) = self
                        .inner
                        .available
                        .wait_timeout(guard, dl.saturating_duration_since(now))
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if timeout_res.timed_out()
                        && guard.idle.is_empty()
                        && guard.active >= self.inner.config.max_conns
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            "RedisPool exhausted: max_conns reached",
                        ));
                    }
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "RedisPool exhausted: max_conns reached",
                    ));
                }
            }
        }
        drop(guard);

        let client = if let Some(c) = reused {
            self.inner.reused_conns.fetch_add(1, Ordering::Relaxed);
            c
        } else {
            match RedisClient::connect(self.inner.config.addr) {
                Ok(c) => {
                    self.inner.created_conns.fetch_add(1, Ordering::Relaxed);
                    c
                }
                Err(err) => {
                    let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    g.active = g.active.saturating_sub(1);
                    self.inner.available.notify_one();
                    return Err(err);
                }
            }
        };

        self.inner.checkouts.fetch_add(1, Ordering::Relaxed);
        Ok(RedisPooledConn {
            pool: Arc::clone(&self.inner),
            client: Some(client),
            broken: false,
        })
    }

    pub fn ping(&self) -> io::Result<String> {
        self.checkout()?.ping()
    }

    pub fn set(&self, key: &str, val: &[u8]) -> io::Result<()> {
        self.checkout()?.set(key, val)
    }

    pub fn get(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        self.checkout()?.get(key)
    }

    pub fn del(&self, key: &str) -> io::Result<i64> {
        self.checkout()?.del(key)
    }

    pub fn incr(&self, key: &str) -> io::Result<i64> {
        self.checkout()?.incr(key)
    }

    pub fn command(&self, args: &[&[u8]]) -> io::Result<RespValue> {
        self.checkout()?.command(args)
    }

    /// Executes `EVAL <script> <numkeys> <keys...> <args...>`.
    pub fn eval_lua(&self, script: &str, keys: &[&str], args: &[&[u8]]) -> io::Result<RespValue> {
        self.checkout()?.eval_lua(script, keys, args)
    }

    /// Computes SHA-1 of `script`, attempts `EVALSHA`, and transparently falls
    /// back to `EVAL` if the server returns `NOSCRIPT` (warming the server cache).
    pub fn evalsha_cached(
        &self,
        script: &str,
        keys: &[&str],
        args: &[&[u8]],
    ) -> io::Result<RespValue> {
        self.checkout()?.evalsha_cached(script, keys, args)
    }

    /// Executes Redis `TIME` and returns `(unix_seconds, microseconds)`.
    pub fn server_time(&self) -> io::Result<(u64, u32)> {
        self.checkout()?.server_time()
    }

    /// Attempts to acquire a distributed lock via `SET <key> <token> NX PX <ttl_ms>`.
    ///
    /// Returns `Ok(Some(RedisDistLock))` if acquired, or `Ok(None)` if already held.
    /// The returned [`RedisDistLock`] conditionally releases the lock on [`Drop`].
    pub fn try_lock(&self, key: &str, ttl_ms: u64) -> io::Result<Option<RedisDistLock>> {
        let mut raw = [0u8; 16];
        crate::sec_std::csprng::fill_bytes(&mut raw)?;
        let token = hex_encode_16(&raw);
        self.try_lock_with_token(key, &token, ttl_ms)
    }

    /// Attempts to acquire a distributed lock with a caller-supplied unique owner token.
    pub fn try_lock_with_token(
        &self,
        key: &str,
        token: &str,
        ttl_ms: u64,
    ) -> io::Result<Option<RedisDistLock>> {
        let ttl_str = ttl_ms.to_string();
        let reply = self.command(&[
            b"SET",
            key.as_bytes(),
            token.as_bytes(),
            b"NX",
            b"PX",
            ttl_str.as_bytes(),
        ])?;
        match reply {
            RespValue::SimpleString(ref s) if s == "OK" => Ok(Some(RedisDistLock {
                pool: self.clone(),
                key: key.to_string(),
                token: token.to_string(),
                released: false,
            })),
            RespValue::Null => Ok(None),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected SET NX PX reply: {other:?}"
            ))),
        }
    }
}

/// RAII handle to a checked-out Redis connection. Returns to [`RedisPool`] on [`Drop`].
pub struct RedisPooledConn {
    pool: Arc<RedisPoolInner>,
    client: Option<RedisClient>,
    broken: bool,
}

impl RedisPooledConn {
    pub fn command(&mut self, args: &[&[u8]]) -> io::Result<RespValue> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.command(args);
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    pub fn ping(&mut self) -> io::Result<String> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.ping();
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    pub fn set(&mut self, key: &str, val: &[u8]) -> io::Result<()> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.set(key, val);
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    pub fn get(&mut self, key: &str) -> io::Result<Option<Vec<u8>>> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.get(key);
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    pub fn del(&mut self, key: &str) -> io::Result<i64> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.del(key);
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    pub fn incr(&mut self, key: &str) -> io::Result<i64> {
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| io::Error::other("redis connection already returned"))?;
        let res = client.incr(key);
        if res.is_err() {
            self.broken = true;
        }
        res
    }

    /// Executes `EVAL <script> <numkeys> <keys...> <args...>`.
    pub fn eval_lua(
        &mut self,
        script: &str,
        keys: &[&str],
        args: &[&[u8]],
    ) -> io::Result<RespValue> {
        let numkeys = keys.len().to_string();
        let mut cmd: Vec<&[u8]> = Vec::with_capacity(3 + keys.len() + args.len());
        cmd.push(b"EVAL");
        cmd.push(script.as_bytes());
        cmd.push(numkeys.as_bytes());
        for k in keys {
            cmd.push(k.as_bytes());
        }
        for a in args {
            cmd.push(a);
        }
        self.command(&cmd)
    }

    /// Executes `EVALSHA <sha1_hex> <numkeys> <keys...> <args...>`.
    pub fn evalsha(&mut self, sha: &str, keys: &[&str], args: &[&[u8]]) -> io::Result<RespValue> {
        let numkeys = keys.len().to_string();
        let mut cmd: Vec<&[u8]> = Vec::with_capacity(3 + keys.len() + args.len());
        cmd.push(b"EVALSHA");
        cmd.push(sha.as_bytes());
        cmd.push(numkeys.as_bytes());
        for k in keys {
            cmd.push(k.as_bytes());
        }
        for a in args {
            cmd.push(a);
        }
        self.command(&cmd)
    }

    /// Computes SHA-1 of `script`, tries `EVALSHA`, and transparently falls back
    /// to `EVAL` on `NOSCRIPT` error (warming the server script cache).
    pub fn evalsha_cached(
        &mut self,
        script: &str,
        keys: &[&str],
        args: &[&[u8]],
    ) -> io::Result<RespValue> {
        let sha = sha1_hex(script.as_bytes());
        match self.evalsha(&sha, keys, args)? {
            RespValue::Error(ref msg) if msg.to_ascii_uppercase().starts_with("NOSCRIPT") => {
                self.pool.evalsha_fallbacks.fetch_add(1, Ordering::Relaxed);
                self.eval_lua(script, keys, args)
            }
            other => {
                self.pool.evalsha_hits.fetch_add(1, Ordering::Relaxed);
                Ok(other)
            }
        }
    }

    /// Executes Redis `TIME` command, returning `(unix_seconds, microseconds)`.
    pub fn server_time(&mut self) -> io::Result<(u64, u32)> {
        match self.command(&[b"TIME"])? {
            RespValue::Array(items) if items.len() >= 2 => {
                let secs = parse_resp_u64(&items[0])?;
                let micros = parse_resp_u64(&items[1])? as u32;
                Ok((secs, micros))
            }
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected TIME reply: {other:?}"
            ))),
        }
    }

    /// Marks the connection broken so it is discarded on drop rather than pooled.
    pub fn mark_broken(&mut self) {
        self.broken = true;
    }
}

impl Drop for RedisPooledConn {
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

/// RAII distributed lock acquired via `SET key token NX PX ttl_ms`.
///
/// On [`Drop`] (or explicit [`RedisDistLock::release`]), runs a conditional Lua
/// script via `EVALSHA` that deletes the key **only** if its stored value still
/// equals `self.token`.
pub struct RedisDistLock {
    pool: RedisPool,
    key: String,
    token: String,
    released: bool,
}

impl RedisDistLock {
    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    /// Explicitly releases the lock if still owned by this token.
    /// Returns `Ok(true)` if released, `Ok(false)` if the token no longer matched.
    pub fn release(mut self) -> io::Result<bool> {
        self.released = true;
        self.release_inner()
    }

    fn release_inner(&self) -> io::Result<bool> {
        let res = self.pool.evalsha_cached(
            DIST_LOCK_RELEASE_LUA,
            &[self.key.as_str()],
            &[self.token.as_bytes()],
        )?;
        match res {
            RespValue::Integer(n) => Ok(n > 0),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected lock release reply: {other:?}"
            ))),
        }
    }
}

impl Drop for RedisDistLock {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.release_inner();
            self.released = true;
        }
    }
}

fn parse_resp_u64(v: &RespValue) -> io::Result<u64> {
    match v {
        RespValue::BulkString(b) => std::str::from_utf8(b)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 TIME value"))?
            .parse::<u64>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad TIME int: {e}"))),
        RespValue::SimpleString(s) => s
            .parse::<u64>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad TIME int: {e}"))),
        RespValue::Integer(n) if *n >= 0 => Ok(*n as u64),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected TIME element: {other:?}"),
        )),
    }
}

fn hex_encode_16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(32);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

// =============================================================================
// Extended Loopback Redis Mock Server (`EVAL`, `EVALSHA`, `TIME`, `SET NX PX`)
// =============================================================================

struct KvEntry {
    value: Vec<u8>,
    expires_at: Option<Instant>,
}

#[derive(Default)]
struct EcoRedisStore {
    kv: HashMap<Vec<u8>, KvEntry>,
    scripts: HashMap<String, String>,
}

impl EcoRedisStore {
    fn get_live(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        let expired = self
            .kv
            .get(key)
            .and_then(|e| e.expires_at)
            .is_some_and(|t| Instant::now() >= t);
        if expired {
            self.kv.remove(key);
            return None;
        }
        self.kv.get(key).map(|e| e.value.clone())
    }
}

/// Real loopback TCP Redis server supporting `PING`, `GET`, `SET [NX] [PX ms]`,
/// `DEL`, `INCR`, `TIME`, `EVAL`, and `EVALSHA` (with real SHA-1 cache + `NOSCRIPT`).
pub struct RedisEcoMockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accepted: Arc<AtomicUsize>,
    evalsha_hits: Arc<AtomicUsize>,
    evalsha_misses: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

impl RedisEcoMockServer {
    pub fn start() -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let store = Arc::new(Mutex::new(EcoRedisStore::default()));
        let accepted = Arc::new(AtomicUsize::new(0));
        let acc_loop = Arc::clone(&accepted);
        let evalsha_hits = Arc::new(AtomicUsize::new(0));
        let hits_loop = Arc::clone(&evalsha_hits);
        let evalsha_misses = Arc::new(AtomicUsize::new(0));
        let misses_loop = Arc::clone(&evalsha_misses);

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
                        let st = Arc::clone(&store);
                        let stop_c = Arc::clone(&stop_loop);
                        let h = Arc::clone(&hits_loop);
                        let m = Arc::clone(&misses_loop);
                        workers.push(thread::spawn(move || {
                            handle_eco_redis_conn(stream, st, stop_c, h, m);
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
            accepted,
            evalsha_hits,
            evalsha_misses,
            thread: Some(thread),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn accepted_connections(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }

    pub fn evalsha_hits(&self) -> usize {
        self.evalsha_hits.load(Ordering::SeqCst)
    }

    pub fn evalsha_misses(&self) -> usize {
        self.evalsha_misses.load(Ordering::SeqCst)
    }
}

impl Drop for RedisEcoMockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn handle_eco_redis_conn(
    stream: TcpStream,
    store: Arc<Mutex<EcoRedisStore>>,
    stop: Arc<AtomicBool>,
    evalsha_hits: Arc<AtomicUsize>,
    evalsha_misses: Arc<AtomicUsize>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(64 * 1024, stream);

    while !stop.load(Ordering::Relaxed) {
        let req = match decode_resp_value(&mut reader) {
            Ok(v) => v,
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
        let reply = eval_eco_redis_cmd(&req, &store, &evalsha_hits, &evalsha_misses);
        let wire = encode_resp_value(&reply);
        if writer.write_all(&wire).is_err() {
            break;
        }
    }
}

fn eval_eco_redis_cmd(
    req: &RespValue,
    store: &Arc<Mutex<EcoRedisStore>>,
    evalsha_hits: &Arc<AtomicUsize>,
    evalsha_misses: &Arc<AtomicUsize>,
) -> RespValue {
    let RespValue::Array(items) = req else {
        return RespValue::Error("ERR expected RESP array".to_string());
    };
    let Some(RespValue::BulkString(cmd_b)) = items.first() else {
        return RespValue::Error("ERR empty command".to_string());
    };
    let cmd = String::from_utf8_lossy(cmd_b).to_ascii_uppercase();
    let arg_bytes = |idx: usize| -> Option<&[u8]> {
        match items.get(idx) {
            Some(RespValue::BulkString(b)) => Some(b.as_slice()),
            _ => None,
        }
    };

    let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
    match cmd.as_str() {
        "PING" => RespValue::SimpleString("PONG".to_string()),
        "TIME" => {
            let dur = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            RespValue::Array(vec![
                RespValue::BulkString(dur.as_secs().to_string().into_bytes()),
                RespValue::BulkString(dur.subsec_micros().to_string().into_bytes()),
            ])
        }
        "SET" => {
            let (Some(k), Some(v)) = (arg_bytes(1), arg_bytes(2)) else {
                return RespValue::Error("ERR wrong number of arguments for SET".to_string());
            };
            let mut nx = false;
            let mut px_ms: Option<u64> = None;
            let mut idx = 3;
            while idx < items.len() {
                if let Some(opt) = arg_bytes(idx) {
                    let up = String::from_utf8_lossy(opt).to_ascii_uppercase();
                    if up == "NX" {
                        nx = true;
                        idx += 1;
                    } else if up == "PX" {
                        if let Some(ms_b) = arg_bytes(idx + 1) {
                            if let Ok(ms) = String::from_utf8_lossy(ms_b).parse::<u64>() {
                                px_ms = Some(ms);
                            }
                        }
                        idx += 2;
                    } else {
                        idx += 1;
                    }
                } else {
                    idx += 1;
                }
            }
            if nx && st.get_live(k).is_some() {
                return RespValue::Null;
            }
            let expires_at = px_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
            st.kv.insert(
                k.to_vec(),
                KvEntry {
                    value: v.to_vec(),
                    expires_at,
                },
            );
            RespValue::SimpleString("OK".to_string())
        }
        "GET" => match arg_bytes(1) {
            Some(k) => match st.get_live(k) {
                Some(v) => RespValue::BulkString(v),
                None => RespValue::Null,
            },
            None => RespValue::Error("ERR wrong number of arguments for GET".to_string()),
        },
        "DEL" => match arg_bytes(1) {
            Some(k) => {
                let existed = st.get_live(k).is_some();
                st.kv.remove(k);
                RespValue::Integer(i64::from(existed))
            }
            None => RespValue::Error("ERR wrong number of arguments for DEL".to_string()),
        },
        "INCR" => match arg_bytes(1) {
            Some(k) => {
                let cur: i64 = st
                    .get_live(k)
                    .and_then(|b| std::str::from_utf8(&b).ok().and_then(|s| s.parse().ok()))
                    .unwrap_or(0);
                let next = cur + 1;
                st.kv.insert(
                    k.to_vec(),
                    KvEntry {
                        value: next.to_string().into_bytes(),
                        expires_at: None,
                    },
                );
                RespValue::Integer(next)
            }
            None => RespValue::Error("ERR wrong number of arguments for INCR".to_string()),
        },
        "EVAL" => {
            let (Some(script_b), Some(numkeys_b)) = (arg_bytes(1), arg_bytes(2)) else {
                return RespValue::Error("ERR wrong number of arguments for EVAL".to_string());
            };
            let script = String::from_utf8_lossy(script_b).to_string();
            let numkeys = String::from_utf8_lossy(numkeys_b)
                .parse::<usize>()
                .unwrap_or(0);
            let sha = sha1_hex(script.as_bytes());
            st.scripts.insert(sha, script.clone());
            let (keys, args) = split_eval_keys_args(items, 3, numkeys);
            run_mock_lua(&script, &keys, &args, &mut st)
        }
        "EVALSHA" => {
            let (Some(sha_b), Some(numkeys_b)) = (arg_bytes(1), arg_bytes(2)) else {
                return RespValue::Error("ERR wrong number of arguments for EVALSHA".to_string());
            };
            let sha = String::from_utf8_lossy(sha_b).to_ascii_lowercase();
            let numkeys = String::from_utf8_lossy(numkeys_b)
                .parse::<usize>()
                .unwrap_or(0);
            let Some(script) = st.scripts.get(&sha).cloned() else {
                evalsha_misses.fetch_add(1, Ordering::SeqCst);
                return RespValue::Error(
                    "NOSCRIPT No matching script. Please use EVAL.".to_string(),
                );
            };
            evalsha_hits.fetch_add(1, Ordering::SeqCst);
            let (keys, args) = split_eval_keys_args(items, 3, numkeys);
            run_mock_lua(&script, &keys, &args, &mut st)
        }
        other => RespValue::Error(format!("ERR unknown command '{other}'")),
    }
}

fn split_eval_keys_args(
    items: &[RespValue],
    start: usize,
    numkeys: usize,
) -> (Vec<&[u8]>, Vec<&[u8]>) {
    let mut keys = Vec::with_capacity(numkeys);
    let mut args = Vec::new();
    for (offset, item) in items.iter().skip(start).enumerate() {
        let bytes = match item {
            RespValue::BulkString(b) => b.as_slice(),
            _ => continue,
        };
        if offset < numkeys {
            keys.push(bytes);
        } else {
            args.push(bytes);
        }
    }
    (keys, args)
}

fn run_mock_lua(script: &str, keys: &[&[u8]], args: &[&[u8]], st: &mut EcoRedisStore) -> RespValue {
    let trimmed = script.trim();
    // Canonical distributed lock conditional release script
    if trimmed.contains("GET") && trimmed.contains("DEL") && trimmed.contains("KEYS[1]") {
        let (Some(k), Some(tok)) = (keys.first(), args.first()) else {
            return RespValue::Integer(0);
        };
        if st.get_live(k).as_deref() == Some(*tok) {
            st.kv.remove(*k);
            return RespValue::Integer(1);
        }
        return RespValue::Integer(0);
    }
    // `return tonumber(ARGV[1]) + tonumber(ARGV[2])`
    if trimmed.contains("tonumber(ARGV[1])") && trimmed.contains("tonumber(ARGV[2])") {
        let a = args
            .first()
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        let b = args
            .get(1)
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        return RespValue::Integer(a + b);
    }
    // `return redis.call('INCR', KEYS[1])`
    if trimmed.contains("INCR") && trimmed.contains("KEYS[1]") {
        let Some(k) = keys.first() else {
            return RespValue::Error("ERR missing KEYS[1]".to_string());
        };
        let cur: i64 = st
            .get_live(k)
            .and_then(|b| std::str::from_utf8(&b).ok().and_then(|s| s.parse().ok()))
            .unwrap_or(0);
        let next = cur + 1;
        st.kv.insert(
            k.to_vec(),
            KvEntry {
                value: next.to_string().into_bytes(),
                expires_at: None,
            },
        );
        return RespValue::Integer(next);
    }
    // `return redis.call('GET', KEYS[1])`
    if trimmed.contains("GET") && trimmed.contains("KEYS[1]") {
        return match keys.first().and_then(|k| st.get_live(k)) {
            Some(v) => RespValue::BulkString(v),
            None => RespValue::Null,
        };
    }
    if let Some(rest) = trimmed.strip_prefix("return ") {
        if let Ok(n) = rest.trim().parse::<i64>() {
            return RespValue::Integer(n);
        }
        return RespValue::BulkString(rest.trim().trim_matches('"').as_bytes().to_vec());
    }
    RespValue::SimpleString("OK".to_string())
}
