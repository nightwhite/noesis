//! Integration tests for R2-4: Production Data & Peripheral Ecosystem Packages
//! (`noesis-pg`, `noesis-redis`, `noesis-quickjs`, `noesis-crypto-compat`).

use std::time::{Duration, Instant};

use noesis::data_std::postgres::PgConnectConfig;
use noesis::data_std::redis::RespValue;
use noesis::eco_pkgs::crypto_compat::{
    aes_128_gcm_decrypt, aes_128_gcm_encrypt, aes_192_gcm_decrypt, aes_192_gcm_encrypt,
    aes_256_gcm_decrypt, aes_256_gcm_encrypt, bcrypt_hash, bcrypt_hash_with_salt, bcrypt_verify,
    AesGcm, CryptoCompatError,
};
use noesis::eco_pkgs::pg_pool::{
    probe_libpq, sql_lint_check, PgBackendKind, PgPool, PgPoolConfig, PgRecordingMockServer,
    SqlLintCode, SqlSeverity,
};
use noesis::eco_pkgs::quickjs_sandbox::{
    probe_libquickjs, JsEngineKind, JsValue, QuickJsSandbox, SandboxConfig, SandboxError,
};
use noesis::eco_pkgs::redis_pool::{sha1_hex, RedisEcoMockServer, RedisPool, RedisPoolConfig};

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "hex string must have even length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex"))
        .collect()
}

fn decode_hex_arr<const N: usize>(s: &str) -> [u8; N] {
    let v = decode_hex(s);
    v.try_into().expect("exact hex length")
}

// =============================================================================
// 1. noesis-pg: PgPool, PgTransaction RAII Drop ROLLBACK, libpq probe, SQL lint
// =============================================================================

#[test]
fn pg_pool_reuses_connections_and_health_pings() {
    let server = PgRecordingMockServer::start().expect("start recording pg mock");
    let cfg = PgPoolConfig {
        connect: PgConnectConfig {
            addr: server.addr(),
            user: "noesis".to_string(),
            password: "secret".to_string(),
            database: "app".to_string(),
        },
        max_conns: 2,
        validate_on_checkout: false,
        acquire_timeout: Some(Duration::from_millis(50)),
    };
    let pool = PgPool::new(cfg);

    assert!(pool.health_ping().expect("health ping"));
    for i in 0..5 {
        let res = pool
            .query(&format!("SELECT {i}"))
            .expect("pooled query succeeds");
        assert!(!res.command_tag.is_empty());
    }

    let stats = pool.stats();
    assert_eq!(stats.created_conns, 1, "should reuse single connection");
    assert_eq!(stats.reused_conns, 5, "5 subsequent queries should reuse");
    assert_eq!(stats.returns, 6);
    assert_eq!(stats.health_pings, 1);
    assert_eq!(stats.idle_conns, 1);
    assert_eq!(stats.active_conns, 0);
    assert_eq!(server.accepted_connections(), 1);

    // Exhaust max_conns = 2
    let c1 = pool.get().expect("checkout 1");
    let c2 = pool.get().expect("checkout 2");
    assert_eq!(pool.stats().active_conns, 2);
    assert!(
        pool.get().is_err(),
        "3rd concurrent checkout must fail when max_conns=2"
    );
    drop(c1);
    drop(c2);
    assert_eq!(pool.stats().idle_conns, 2);
    assert_eq!(pool.stats().active_conns, 0);
}

#[test]
fn pg_transaction_commit_and_raii_drop_rollback() {
    let server = PgRecordingMockServer::start().expect("start recording pg mock");
    let pool = PgPool::connect(
        PgConnectConfig {
            addr: server.addr(),
            user: "noesis".to_string(),
            password: "secret".to_string(),
            database: "app".to_string(),
        },
        4,
    );

    // 1. Committed transaction: BEGIN -> query -> COMMIT (no ROLLBACK)
    {
        let mut tx = pool.begin().expect("begin tx 1");
        let res = tx
            .query_params("INSERT INTO kv VALUES ($1, $2)", &[Some("k1"), Some("v1")])
            .expect("insert inside tx");
        assert!(res.command_tag.starts_with("INSERT"));
        tx.commit().expect("commit tx 1");
    }

    let log_after_commit = server.recorded_sqls();
    assert_eq!(
        log_after_commit,
        vec![
            "BEGIN".to_string(),
            "INSERT INTO kv VALUES ($1, $2)".to_string(),
            "COMMIT".to_string(),
        ]
    );

    // 2. Dropped transaction (simulated early return / `?` error):
    //    BEGIN -> SELECT ... FOR UPDATE -> automatic ROLLBACK on Drop!
    {
        let mut tx = pool.begin().expect("begin tx 2");
        let _rows = tx
            .select_for_update("users", "id = $1", &[Some("42")], false)
            .expect("select for update");
        // intentionally dropped without calling tx.commit()!
    }

    let log_after_drop = server.recorded_sqls();
    assert_eq!(
        log_after_drop,
        vec![
            "BEGIN".to_string(),
            "INSERT INTO kv VALUES ($1, $2)".to_string(),
            "COMMIT".to_string(),
            "BEGIN".to_string(),
            "SELECT * FROM users WHERE id = $1 FOR UPDATE".to_string(),
            "ROLLBACK".to_string(),
        ]
    );

    // 3. Panic inside transaction still triggers automatic ROLLBACK during unwind!
    let pool_clone = pool.clone();
    let unwind = std::panic::catch_unwind(move || {
        let mut tx = pool_clone.begin().expect("begin tx 3");
        let _ = tx
            .select_for_update("jobs", "status = $1", &[Some("pending")], true)
            .expect("select for update skip locked");
        panic!("simulated business error mid-transaction");
    });
    assert!(unwind.is_err());

    let log_after_panic = server.recorded_sqls();
    assert_eq!(
        &log_after_panic[6..],
        &[
            "BEGIN".to_string(),
            "SELECT * FROM jobs WHERE status = $1 FOR UPDATE SKIP LOCKED".to_string(),
            "ROLLBACK".to_string(),
        ]
    );

    // Connection was cleanly returned and reused across all 3 transactions!
    assert_eq!(server.accepted_connections(), 1);
    assert_eq!(pool.stats().created_conns, 1);
    assert_eq!(pool.stats().reused_conns, 2);
}

#[test]
fn pg_libpq_probe_and_sql_lint_check() {
    let probe = probe_libpq();
    // Default execution backend in noesis-pg is always safe zero-dep PureRustWire
    // unless explicitly opted into FFI; probe accurately reports library presence.
    assert_eq!(probe.default_backend, PgBackendKind::PureRustWire);

    // Clean parameterized query with FOR UPDATE -> zero diagnostics!
    let clean = sql_lint_check("SELECT * FROM users WHERE id = $1 FOR UPDATE", 1);
    assert!(clean.is_empty(), "expected clean SQL, got: {clean:?}");

    // Clean DELETE with WHERE -> zero diagnostics!
    let clean_del = sql_lint_check("DELETE FROM users WHERE id = $1", 1);
    assert!(
        clean_del.is_empty(),
        "expected clean DELETE with WHERE, got: {clean_del:?}"
    );

    // $2 when only 1 param bound -> PlaceholderOutOfRange Error
    let oor = sql_lint_check("SELECT * FROM users WHERE id = $1 AND org = $2", 1);
    assert!(
        oor.iter()
            .any(|d| d.code == SqlLintCode::PlaceholderOutOfRange
                && d.severity == SqlSeverity::Error),
        "expected PlaceholderOutOfRange, got: {oor:?}"
    );

    // $0 is invalid in PostgreSQL -> InvalidZeroPlaceholder Error
    let zero = sql_lint_check("SELECT * FROM users WHERE id = $0", 1);
    assert!(
        zero.iter()
            .any(|d| d.code == SqlLintCode::InvalidZeroPlaceholder
                && d.severity == SqlSeverity::Error),
        "expected InvalidZeroPlaceholder, got: {zero:?}"
    );

    // Gap in placeholders ($1 and $3 without $2) -> PlaceholderGap Warning
    let gap = sql_lint_check("SELECT * FROM users WHERE a = $1 AND b = $3", 3);
    assert!(
        gap.iter().any(|d| d.code == SqlLintCode::PlaceholderGap),
        "expected PlaceholderGap, got: {gap:?}"
    );

    // Unguarded DELETE / UPDATE without WHERE -> UnguardedMutation Warning
    let del_warn = sql_lint_check("DELETE FROM users", 0);
    assert!(
        del_warn
            .iter()
            .any(|d| d.code == SqlLintCode::UnguardedMutation
                && d.severity == SqlSeverity::Warning),
        "expected UnguardedMutation for DELETE, got: {del_warn:?}"
    );
    let upd_warn = sql_lint_check("UPDATE users SET active = false", 0);
    assert!(
        upd_warn
            .iter()
            .any(|d| d.code == SqlLintCode::UnguardedMutation),
        "expected UnguardedMutation for UPDATE, got: {upd_warn:?}"
    );

    // Unbalanced quotes & parens
    let quote_err = sql_lint_check("SELECT * FROM users WHERE name = 'alice", 0);
    assert!(
        quote_err
            .iter()
            .any(|d| d.code == SqlLintCode::UnbalancedQuote && d.severity == SqlSeverity::Error),
        "expected UnbalancedQuote, got: {quote_err:?}"
    );
    let paren_err = sql_lint_check("SELECT * FROM users WHERE (id = $1", 1);
    assert!(
        paren_err
            .iter()
            .any(|d| d.code == SqlLintCode::UnbalancedParen && d.severity == SqlSeverity::Error),
        "expected UnbalancedParen, got: {paren_err:?}"
    );

    // Suspicious raw string interpolation markers
    let interp_rust = sql_lint_check("SELECT * FROM users WHERE name = '{}'", 0);
    assert!(
        interp_rust
            .iter()
            .any(|d| d.code == SqlLintCode::SuspiciousInterpolation),
        "expected SuspiciousInterpolation for {{}}, got: {interp_rust:?}"
    );
    let interp_js = sql_lint_check("SELECT * FROM users WHERE id = ${userId}", 0);
    assert!(
        interp_js
            .iter()
            .any(|d| d.code == SqlLintCode::SuspiciousInterpolation),
        "expected SuspiciousInterpolation for ${{...}}, got: {interp_js:?}"
    );
}

// =============================================================================
// 2. noesis-redis: RedisPool, SHA-1, EVALSHA NOSCRIPT fallback, TIME, DistLock
// =============================================================================

#[test]
fn redis_sha1_vectors() {
    assert_eq!(sha1_hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
    assert_eq!(
        sha1_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
    );
}

#[test]
fn redis_pool_reuse_evalsha_warmup_time_and_dist_lock() {
    let server = RedisEcoMockServer::start().expect("start eco redis mock");
    let pool = RedisPool::new(RedisPoolConfig {
        addr: server.addr(),
        max_conns: 2,
        acquire_timeout: Some(Duration::from_millis(50)),
    });

    // Connection reuse across commands
    assert_eq!(pool.ping().expect("ping"), "PONG");
    pool.set("greeting", b"noesis").expect("set");
    assert_eq!(pool.get("greeting").expect("get"), Some(b"noesis".to_vec()));
    assert_eq!(pool.stats().created_conns, 1);
    assert_eq!(pool.stats().reused_conns, 2);
    assert_eq!(server.accepted_connections(), 1);

    // EVALSHA with cold cache -> NOSCRIPT -> automatic EVAL fallback & cache warmup!
    let add_script = "return tonumber(ARGV[1]) + tonumber(ARGV[2])";
    let r1 = pool
        .evalsha_cached(add_script, &[], &[b"13", b"29"])
        .expect("evalsha_cached cold");
    assert_eq!(r1, RespValue::Integer(42));
    assert_eq!(server.evalsha_misses(), 1);
    assert_eq!(server.evalsha_hits(), 0);
    assert_eq!(pool.stats().evalsha_fallbacks, 1);
    assert_eq!(pool.stats().evalsha_hits, 0);

    // Second call with same script hits warm EVALSHA directly!
    let r2 = pool
        .evalsha_cached(add_script, &[], &[b"100".as_slice(), b"23".as_slice()])
        .expect("evalsha_cached warm");
    assert_eq!(r2, RespValue::Integer(123));
    assert_eq!(server.evalsha_misses(), 1);
    assert_eq!(server.evalsha_hits(), 1);
    assert_eq!(pool.stats().evalsha_fallbacks, 1);
    assert_eq!(pool.stats().evalsha_hits, 1);

    // Direct eval_lua also works
    let r3 = pool
        .eval_lua("return redis.call('INCR', KEYS[1])", &["hits"], &[])
        .expect("eval_lua incr");
    assert_eq!(r3, RespValue::Integer(1));

    // TIME command
    let (secs, micros) = pool.server_time().expect("server_time");
    assert!(secs > 1_700_000_000, "unexpected unix secs: {secs}");
    assert!(micros < 1_000_000, "micros out of range: {micros}");

    // RedisDistLock RAII acquire, contention check, and automatic conditional Drop release
    {
        let lock1 = pool
            .try_lock("lock:job:7", 5_000)
            .expect("try_lock 1")
            .expect("should acquire lock");
        assert_eq!(lock1.key(), "lock:job:7");
        assert!(!lock1.token().is_empty());

        // Second caller cannot acquire while held
        let contended = pool.try_lock("lock:job:7", 5_000).expect("try_lock 2");
        assert!(contended.is_none(), "lock must be mutually exclusive");
        // lock1 dropped here -> conditional Lua DEL releases key!
    }

    assert_eq!(
        pool.get("lock:job:7").expect("get after drop"),
        None,
        "RAII Drop must release lock"
    );

    // Token-checked safety: if another owner overwrote the key, dropping stale lock does NOT delete it!
    {
        let stale_lock = pool
            .try_lock("lock:job:8", 5_000)
            .expect("try_lock 8")
            .expect("acquire 8");
        // Simulate TTL expiry + new owner taking over the key
        pool.set("lock:job:8", b"other-owner-token")
            .expect("overwrite lock token");
        drop(stale_lock);
    }
    assert_eq!(
        pool.get("lock:job:8").expect("get job 8"),
        Some(b"other-owner-token".to_vec()),
        "stale lock Drop must NOT delete another owner's token"
    );
}

// =============================================================================
// 3. noesis-quickjs: Sandbox evaluation + Timeout / StackOverflow / MemoryLimit
// =============================================================================

#[test]
fn quickjs_eval_fib_and_transforms() {
    let probe = probe_libquickjs();
    assert_eq!(probe.default_engine, JsEngineKind::BuiltinDeterministic);

    let mut sb = QuickJsSandbox::new(SandboxConfig::default());

    let fib = sb
        .eval(
            r#"
            function fib(n) {
                if (n <= 1) return n;
                return fib(n - 1) + fib(n - 2);
            }
            fib(10);
            "#,
        )
        .expect("fib(10)");
    assert_eq!(fib, JsValue::Number(55.0));

    let transformed = sb
        .eval(
            r#"
            const nums = [1, 2, 3, 4, 5, 6];
            const out = nums.filter(x => x % 2 === 1).map(x => x * 10);
            out.join("-");
            "#,
        )
        .expect("array filter/map/join");
    assert_eq!(transformed, JsValue::String("10-30-50".to_string()));

    let obj_res = sb
        .eval(
            r#"
            let user = { name: "noesis", score: 20 };
            let sum = 0;
            for (let i = 1; i <= 5; i++) {
                sum += i;
            }
            user.name.toUpperCase() + ":" + (user.score + sum);
            "#,
        )
        .expect("object/string/loop");
    assert_eq!(obj_res, JsValue::String("NOESIS:35".to_string()));
}

#[test]
fn quickjs_enforces_timeout_stack_and_memory_limits() {
    // 1. Infinite loop -> Timeout
    let mut sb_timeout = QuickJsSandbox::new(SandboxConfig {
        max_memory_bytes: 256 * 1024,
        max_stack_depth: 64,
        timeout: Duration::from_millis(40),
        max_steps: None,
    });
    let t0 = Instant::now();
    let err = sb_timeout
        .eval("while (true) {}")
        .expect_err("infinite loop must time out");
    assert!(
        matches!(err, SandboxError::Timeout { .. }),
        "expected Timeout, got {err:?}"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "timeout should abort promptly"
    );

    // 2. Infinite recursion -> StackOverflow
    let mut sb_stack = QuickJsSandbox::new(SandboxConfig {
        max_memory_bytes: 256 * 1024,
        max_stack_depth: 24,
        timeout: Duration::from_secs(2),
        max_steps: None,
    });
    let err = sb_stack
        .eval("function recurse(n) { return recurse(n + 1); } recurse(0);")
        .expect_err("infinite recursion must hit StackOverflow");
    assert!(
        matches!(err, SandboxError::StackOverflow { .. }),
        "expected StackOverflow, got {err:?}"
    );

    // 3. String doubling bomb -> MemoryLimitExceeded
    let mut sb_mem1 = QuickJsSandbox::new(SandboxConfig {
        max_memory_bytes: 16 * 1024,
        max_stack_depth: 64,
        timeout: Duration::from_secs(2),
        max_steps: None,
    });
    let err = sb_mem1
        .eval("let s = '0123456789abcdef'; while (true) { s = s + s; }")
        .expect_err("string bomb must hit MemoryLimitExceeded");
    assert!(
        matches!(err, SandboxError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded, got {err:?}"
    );

    // 4. Array growth bomb -> MemoryLimitExceeded
    let mut sb_mem2 = QuickJsSandbox::new(SandboxConfig {
        max_memory_bytes: 16 * 1024,
        max_stack_depth: 64,
        timeout: Duration::from_secs(2),
        max_steps: None,
    });
    let err = sb_mem2
        .eval("let a = []; for (let i = 0; i < 100000; i++) { a.push('0123456789abcdef'); }")
        .expect_err("array bomb must hit MemoryLimitExceeded");
    assert!(
        matches!(err, SandboxError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded, got {err:?}"
    );

    // 5. String repeat bomb -> MemoryLimitExceeded
    let mut sb_mem3 = QuickJsSandbox::new(SandboxConfig {
        max_memory_bytes: 16 * 1024,
        max_stack_depth: 64,
        timeout: Duration::from_secs(2),
        max_steps: None,
    });
    let err = sb_mem3
        .eval("'a'.repeat(1000000)")
        .expect_err("repeat bomb must hit MemoryLimitExceeded");
    assert!(
        matches!(err, SandboxError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded, got {err:?}"
    );
}

// =============================================================================
// 4. noesis-crypto-compat: NIST SP 800-38D AES-128/192/256-GCM & OpenBSD $2b$ bcrypt
// =============================================================================

#[test]
fn aes_gcm_nist_sp_800_38d_kat_vectors() {
    // --- AES-128-GCM Test Case 1 (empty plaintext, empty AAD) ---
    let k128_z = [0u8; 16];
    let iv_z = [0u8; 12];
    let (ct, tag) = aes_128_gcm_encrypt(&k128_z, &iv_z, b"", b"");
    assert!(ct.is_empty());
    assert_eq!(
        tag,
        decode_hex_arr::<16>("58e2fccefa7e3061367f1d57a4e7455a")
    );
    assert_eq!(
        aes_128_gcm_decrypt(&k128_z, &iv_z, b"", &ct, &tag).unwrap(),
        b""
    );

    // --- AES-128-GCM Test Case 2 (16-byte zero plaintext) ---
    let (ct, tag) = aes_128_gcm_encrypt(&k128_z, &iv_z, b"", &[0u8; 16]);
    assert_eq!(ct, decode_hex("0388dace60b6a392f328c2b971b2fe78"));
    assert_eq!(
        tag,
        decode_hex_arr::<16>("ab6e47d42cec13bdf53a67b21257bddf")
    );
    assert_eq!(
        aes_128_gcm_decrypt(&k128_z, &iv_z, b"", &ct, &tag).unwrap(),
        vec![0u8; 16]
    );

    // --- AES-128-GCM Test Case 3 (64-byte plaintext, empty AAD) ---
    let k128 = decode_hex_arr::<16>("feffe9928665731c6d6a8f9467308308");
    let iv = decode_hex_arr::<12>("cafebabefacedbaddecaf888");
    let pt3 = decode_hex(
        "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
         1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255",
    );
    let (ct, tag) = aes_128_gcm_encrypt(&k128, &iv, b"", &pt3);
    assert_eq!(
        ct,
        decode_hex(
            "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
             21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985"
        )
    );
    assert_eq!(
        tag,
        decode_hex_arr::<16>("4d5c2af327cd64a62cf35abd2ba6fab4")
    );
    assert_eq!(
        aes_128_gcm_decrypt(&k128, &iv, b"", &ct, &tag).unwrap(),
        pt3
    );

    // --- AES-128-GCM Test Case 4 (60-byte plaintext + 20-byte AAD) ---
    let aad4 = decode_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
    let pt4 = decode_hex(
        "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
         1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
    );
    let (ct, tag) = aes_128_gcm_encrypt(&k128, &iv, &aad4, &pt4);
    assert_eq!(
        ct,
        decode_hex(
            "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
             21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
        )
    );
    assert_eq!(
        tag,
        decode_hex_arr::<16>("5bc94fbc3221a5db94fae95ae7121a47")
    );
    assert_eq!(
        aes_128_gcm_decrypt(&k128, &iv, &aad4, &ct, &tag).unwrap(),
        pt4
    );

    // --- AES-192-GCM Test Case 7 & Test Case 10 ---
    let k192_z = [0u8; 24];
    let (ct, tag) = aes_192_gcm_encrypt(&k192_z, &iv_z, b"", b"");
    assert!(ct.is_empty());
    assert_eq!(
        tag,
        decode_hex_arr::<16>("cd33b28ac773f74ba00ed1f312572435")
    );
    assert_eq!(
        aes_192_gcm_decrypt(&k192_z, &iv_z, b"", &ct, &tag).unwrap(),
        b""
    );

    let k192 = decode_hex_arr::<24>("feffe9928665731c6d6a8f9467308308feffe9928665731c");
    let (ct, tag) = aes_192_gcm_encrypt(&k192, &iv, &aad4, &pt4);
    assert_eq!(
        ct,
        decode_hex(
            "3980ca0b3c00e841eb06fac4872a2757859e1ceaa6efd984628593b40ca1e19c\
             7d773d00c144c525ac619d18c84a3f4718e2448b2fe324d9ccda2710"
        )
    );
    assert_eq!(
        tag,
        decode_hex_arr::<16>("2519498e80f1478f37ba55bd6d27618c")
    );
    assert_eq!(
        aes_192_gcm_decrypt(&k192, &iv, &aad4, &ct, &tag).unwrap(),
        pt4
    );

    // --- AES-256-GCM Test Case 13 & Test Case 16 ---
    let k256_z = [0u8; 32];
    let (ct, tag) = aes_256_gcm_encrypt(&k256_z, &iv_z, b"", b"");
    assert!(ct.is_empty());
    assert_eq!(
        tag,
        decode_hex_arr::<16>("530f8afbc74536b9a963b4f1c4cb738b")
    );
    assert_eq!(
        aes_256_gcm_decrypt(&k256_z, &iv_z, b"", &ct, &tag).unwrap(),
        b""
    );

    let k256 =
        decode_hex_arr::<32>("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308");
    let (ct, tag) = aes_256_gcm_encrypt(&k256, &iv, &aad4, &pt4);
    assert_eq!(
        ct,
        decode_hex(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
             8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
        )
    );
    assert_eq!(
        tag,
        decode_hex_arr::<16>("76fc6ece0f4e1768cddf8853bb2d551b")
    );
    assert_eq!(
        aes_256_gcm_decrypt(&k256, &iv, &aad4, &ct, &tag).unwrap(),
        pt4
    );

    // --- Generic AesGcm wrapper & non-96-bit IV (NIST TC 5: 64-bit IV) ---
    let iv64 = decode_hex("cafebabefacedbad");
    let gcm = AesGcm::new(&k128).expect("AesGcm::new 128");
    let (ct5, tag5) = gcm.encrypt(&iv64, &aad4, &pt4);
    assert_eq!(
        ct5,
        decode_hex(
            "61353b4c2806934a777ff51fa22a4755699b2a714fcdc6f83766e5f97b6c7423\
             73806900e49f24b22b097544d4896b424989b5e1ebac0f07c23f4598"
        )
    );
    assert_eq!(
        tag5,
        decode_hex_arr::<16>("3612d2e79e3b0785561be14aaca2fccb")
    );
    assert_eq!(gcm.decrypt(&iv64, &aad4, &ct5, &tag5).unwrap(), pt4);
}

#[test]
fn aes_gcm_rejects_1bit_tampering() {
    let keys: Vec<Vec<u8>> = vec![vec![0x42; 16], vec![0x42; 24], vec![0x42; 32]];
    let nonce = [0x11u8; 12];
    let aad = b"header:v1";
    let pt = b"confidential payload for noesis";

    for key in keys {
        let gcm = AesGcm::new(&key).expect("valid key len");
        let (ct, tag) = gcm.encrypt(&nonce, aad, pt);
        assert_eq!(gcm.decrypt(&nonce, aad, &ct, &tag).unwrap(), pt);

        // 1-bit tampered ciphertext
        let mut bad_ct = ct.clone();
        bad_ct[7] ^= 0x01;
        assert_eq!(
            gcm.decrypt(&nonce, aad, &bad_ct, &tag),
            Err(CryptoCompatError::AuthenticationFailed)
        );

        // 1-bit tampered AAD
        let mut bad_aad = aad.to_vec();
        bad_aad[0] ^= 0x80;
        assert_eq!(
            gcm.decrypt(&nonce, &bad_aad, &ct, &tag),
            Err(CryptoCompatError::AuthenticationFailed)
        );

        // 1-bit tampered tag
        let mut bad_tag = tag;
        bad_tag[15] ^= 0x04;
        assert_eq!(
            gcm.decrypt(&nonce, aad, &ct, &bad_tag),
            Err(CryptoCompatError::AuthenticationFailed)
        );

        // 1-bit tampered nonce
        let mut bad_nonce = nonce;
        bad_nonce[3] ^= 0x02;
        assert_eq!(
            gcm.decrypt(&bad_nonce, aad, &ct, &tag),
            Err(CryptoCompatError::AuthenticationFailed)
        );
    }
}

#[test]
fn bcrypt_2b_openbsd_vectors_and_verify() {
    // Official OpenBSD $2b$ test vectors (cross-verified against libxcrypt)
    let vectors: &[(&[u8], &str)] = &[
        (
            b"",
            "$2b$06$DCq7YPn5Rq63x1Lad4cll.TV4S6ytwfsfvkgY8jIucDrjc8deX1s.",
        ),
        (
            b"a",
            "$2b$06$m0CrhHm10qJ3lXRY.5zDGO3rS2KdeeWLuGmsfGlMfOxih58VYVfxe",
        ),
        (
            b"abc",
            "$2b$06$If6bvum7DFjUnE9p2uDeDu0YHzrHM6tf.iqN8.yx.jNN1ILEf7h0i",
        ),
        (
            b"abcdefghijklmnopqrstuvwxyz",
            "$2b$06$.rCVZVOThsIa97pEDOxvGuRRgzG64bvtJ0938xuqzv18d3ZpQhstC",
        ),
        (
            b"~`!@#$%^&*()      ~`!@#$%^&*()PNBFRD",
            "$2b$06$fPIsBO8qRqkjj273rfaOI.HNpGhbQJGQIEQyEx5WouC103M57xL1i",
        ),
    ];

    for &(pw, expected) in vectors {
        assert!(
            bcrypt_verify(pw, expected).expect("verify known vector"),
            "OpenBSD $2b$ vector failed for pw={:?}",
            String::from_utf8_lossy(pw)
        );
        assert!(
            !bcrypt_verify(b"wrong-password!", expected).expect("reject wrong pw"),
            "must reject wrong password"
        );
    }

    // 72-byte truncation parity with OpenBSD $2b$
    let pw72 = vec![b'A'; 72];
    let pw73 = vec![b'A'; 73];
    let salt = [0x5au8; 16];
    let h72 = bcrypt_hash_with_salt(&pw72, 5, &salt).expect("hash 72");
    let h73 = bcrypt_hash_with_salt(&pw73, 5, &salt).expect("hash 73");
    assert_eq!(h72, h73, "$2b$ truncates passwords at 72 bytes");

    // Random-salt bcrypt_hash + bcrypt_verify roundtrip
    let hashed = bcrypt_hash(b"noesis-super-secret", 6).expect("bcrypt_hash");
    assert!(hashed.starts_with("$2b$06$"), "unexpected prefix: {hashed}");
    assert_eq!(hashed.len(), 60, "modular crypt string must be 60 chars");
    assert!(bcrypt_verify(b"noesis-super-secret", &hashed).unwrap());
    assert!(!bcrypt_verify(b"noesis-super-secreT", &hashed).unwrap());
}
