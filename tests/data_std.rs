use std::fs::{self, OpenOptions};
use std::io::Write;

use noesis::data_std::kv::{KvOptions, NoesisKv};
use noesis::data_std::postgres::{PgClient, PgConnectConfig, PgMockServer};
use noesis::data_std::redis::{RedisClient, RedisMockServer, RespValue};

#[test]
fn noesis_kv_acid_wal_crash_recovery_prefix_scan_and_compaction() {
    let tmp = std::env::temp_dir().join(format!(
        "noesis_kv_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();
    let wal_path = tmp.join("store.nkv");

    // 1. Write, overwrite, delete, and batch commit
    {
        let mut kv = NoesisKv::open(&wal_path, KvOptions::durable()).expect("open fresh kv");
        kv.put(b"user:1", b"alice").unwrap();
        kv.put(b"user:2", b"bob").unwrap();
        kv.put(b"user:3", b"carol").unwrap();
        kv.put(b"user:2", b"bob_v2").unwrap();
        kv.delete(b"user:3").unwrap();
        kv.put_batch(&[
            (b"cfg:mode".as_slice(), b"fast".as_slice()),
            (b"cfg:ver".as_slice(), b"1.2".as_slice()),
        ])
        .unwrap();
        assert_eq!(kv.get(b"user:2"), Some(b"bob_v2".as_slice()));
        assert_eq!(kv.get(b"user:3"), None);
        let users = kv.scan_prefix(b"user:");
        assert_eq!(users.len(), 2);
        assert_eq!(users[0], (b"user:1".to_vec(), b"alice".to_vec()));
        assert_eq!(users[1], (b"user:2".to_vec(), b"bob_v2".to_vec()));
    }

    // 2. Simulate crash with a corrupted/torn WAL tail record appended to disk!
    {
        let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(b"NKV1\x01\x05\x00\x00\x00\x05\x00\x00\x00torn_")
            .unwrap();
        f.sync_all().unwrap();
    }

    // 3. Reopen: must recover all committed records and cleanly truncate the torn tail!
    {
        let mut kv = NoesisKv::open(&wal_path, KvOptions::durable()).expect("recover kv");
        assert!(kv.stats().truncated_tail_bytes > 0);
        assert_eq!(kv.get(b"user:1"), Some(b"alice".as_slice()));
        assert_eq!(kv.get(b"user:2"), Some(b"bob_v2".as_slice()));
        assert_eq!(kv.get(b"user:3"), None);
        assert_eq!(kv.get(b"cfg:ver"), Some(b"1.2".as_slice()));

        // Compact WAL and verify disk file shrinks & survives reopen
        let before = fs::metadata(&wal_path).unwrap().len();
        kv.compact().expect("compact wal");
        let after = fs::metadata(&wal_path).unwrap().len();
        assert!(after <= before, "compacted WAL should not grow");
    }

    {
        let kv = NoesisKv::open(&wal_path, KvOptions::durable()).expect("reopen compacted kv");
        assert_eq!(kv.stats().truncated_tail_bytes, 0);
        assert_eq!(kv.len(), 4);
        assert_eq!(kv.get(b"user:1"), Some(b"alice".as_slice()));
        assert_eq!(kv.get(b"cfg:mode"), Some(b"fast".as_slice()));
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn redis_resp3_client_commands_and_pipelining_over_live_tcp() {
    let srv = RedisMockServer::start().expect("start loopback RESP3 server");
    let mut cli = RedisClient::connect(srv.addr()).expect("connect redis");

    assert_eq!(cli.ping().unwrap(), "PONG");
    cli.set("k1", b"hello_noesis").unwrap();
    assert_eq!(cli.get("k1").unwrap(), Some(b"hello_noesis".to_vec()));
    assert_eq!(cli.incr("counter").unwrap(), 1);
    assert_eq!(cli.incr("counter").unwrap(), 2);
    cli.hset("profile:1", "lang", b"noesis").unwrap();
    assert_eq!(
        cli.hget("profile:1", "lang").unwrap(),
        Some(b"noesis".to_vec())
    );
    assert_eq!(cli.del("k1").unwrap(), 1);
    assert_eq!(cli.get("k1").unwrap(), None);

    // 100-command pipeline batch in a single roundtrip!
    let mut cmds: Vec<Vec<Vec<u8>>> = Vec::new();
    for i in 0..50 {
        cmds.push(vec![
            b"SET".to_vec(),
            format!("pipe:{i}").into_bytes(),
            format!("val:{i}").into_bytes(),
        ]);
    }
    for i in 0..50 {
        cmds.push(vec![b"GET".to_vec(), format!("pipe:{i}").into_bytes()]);
    }
    let replies = cli.pipeline(&cmds).expect("pipeline 100 commands");
    assert_eq!(replies.len(), 100);
    assert_eq!(replies[0], RespValue::SimpleString("OK".to_string()));
    assert_eq!(replies[99], RespValue::BulkString(b"val:49".to_vec()));

    srv.shutdown();
}

#[test]
fn postgres_v3_scram_sha256_auth_simple_and_extended_parameterized_queries() {
    let srv = PgMockServer::start("noesis_user", "super_secret_pw", "noesis_db")
        .expect("start loopback PG v3 server");

    // Wrong password must fail SCRAM-SHA-256 verification!
    let bad = PgClient::connect(&PgConnectConfig {
        addr: srv.addr(),
        user: "noesis_user".to_string(),
        password: "wrong_password".to_string(),
        database: "noesis_db".to_string(),
    });
    assert!(bad.is_err(), "wrong SCRAM-SHA-256 password must fail");

    // Correct password completes full RFC 7677 SCRAM-SHA-256 handshake!
    let mut pg = PgClient::connect(&PgConnectConfig {
        addr: srv.addr(),
        user: "noesis_user".to_string(),
        password: "super_secret_pw".to_string(),
        database: "noesis_db".to_string(),
    })
    .expect("SCRAM-SHA-256 auth should succeed");

    // Simple Query
    let r1 = pg.query("SELECT 1 AS id, 'noesis' AS lang").unwrap();
    assert_eq!(r1.columns, vec!["id", "lang"]);
    assert_eq!(r1.rows.len(), 1);
    assert_eq!(
        r1.rows[0],
        vec![Some("1".to_string()), Some("noesis".to_string())]
    );

    // Extended Protocol: INSERT + parameterized SELECT ($1)
    pg.query_params(
        "INSERT INTO kv VALUES ($1, $2)",
        &[Some("alpha"), Some("42")],
    )
    .unwrap();
    let r2 = pg
        .query_params("SELECT key, val FROM kv WHERE key = $1", &[Some("alpha")])
        .unwrap();
    assert_eq!(r2.columns, vec!["key", "val"]);
    assert_eq!(r2.rows.len(), 1);
    assert_eq!(
        r2.rows[0],
        vec![Some("alpha".to_string()), Some("42".to_string())]
    );

    srv.shutdown();
}
