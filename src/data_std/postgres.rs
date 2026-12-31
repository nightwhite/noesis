//! Zero-Dependency PostgreSQL Wire Protocol v3.0 Client with RFC 7677 `SCRAM-SHA-256`
//! Authentication, Simple & Extended Parameterized Queries (`noesis::data_std::postgres`).
//!
//! Built strictly on `noesis::sec_std::crypto` (`sha256`, `hmac_sha256`, `ct_eq`) and
//! `noesis::sec_std::csprng` with zero external Cargo dependencies.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::sec_std::crypto::{ct_eq, hmac_sha256, sha256};

/// Connection parameters for [`PgClient::connect`].
#[derive(Debug, Clone)]
pub struct PgConnectConfig {
    pub addr: SocketAddr,
    pub user: String,
    pub password: String,
    pub database: String,
}

/// Result set returned by a PostgreSQL simple or extended query.
#[derive(Debug, Clone, Default)]
pub struct PgQueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Option<String>>>,
    pub command_tag: String,
}

/// Zero-dependency PostgreSQL v3.0 TCP wire client.
pub struct PgClient {
    stream: TcpStream,
}

impl PgClient {
    /// Connects to a PostgreSQL v3.0 server, performing `AuthenticationOk`,
    /// `CleartextPassword`, or full RFC 7677 `SCRAM-SHA-256` SASL authentication.
    pub fn connect(cfg: &PgConnectConfig) -> io::Result<Self> {
        let mut stream = TcpStream::connect(cfg.addr)?;
        let _ = stream.set_nodelay(true);

        // Send StartupMessage (protocol 3.0 = 0x0003_0000)
        let mut body = Vec::new();
        body.extend_from_slice(&196608u32.to_be_bytes());
        body.extend_from_slice(b"user\0");
        body.extend_from_slice(cfg.user.as_bytes());
        body.push(0);
        body.extend_from_slice(b"database\0");
        body.extend_from_slice(cfg.database.as_bytes());
        body.push(0);
        body.push(0);
        let len = (body.len() + 4) as u32;
        stream.write_all(&len.to_be_bytes())?;
        stream.write_all(&body)?;
        stream.flush()?;

        let mut scram_state: Option<ScramClientState> = None;

        loop {
            let (tag, payload) = read_pg_msg(&mut stream)?;
            match tag {
                b'R' => {
                    if payload.len() < 4 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "short Auth msg"));
                    }
                    let auth_code = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                    match auth_code {
                        0 => {} // AuthenticationOk
                        3 => {
                            // CleartextPassword
                            let mut pw = cfg.password.as_bytes().to_vec();
                            pw.push(0);
                            write_pg_msg(&mut stream, b'p', &pw)?;
                        }
                        10 => {
                            // AuthenticationSASL: pick SCRAM-SHA-256
                            let mechs = String::from_utf8_lossy(&payload[4..]);
                            if !mechs.contains("SCRAM-SHA-256") {
                                return Err(io::Error::other(
                                    "server does not offer SCRAM-SHA-256",
                                ));
                            }
                            let st = ScramClientState::new(&cfg.user, &cfg.password);
                            let client_first = st.client_first_message();
                            let mut resp = Vec::new();
                            resp.extend_from_slice(b"SCRAM-SHA-256\0");
                            resp.extend_from_slice(&(client_first.len() as u32).to_be_bytes());
                            resp.extend_from_slice(client_first.as_bytes());
                            write_pg_msg(&mut stream, b'p', &resp)?;
                            scram_state = Some(st);
                        }
                        11 => {
                            // AuthenticationSASLContinue
                            let server_first =
                                std::str::from_utf8(&payload[4..]).map_err(|_| {
                                    io::Error::new(io::ErrorKind::InvalidData, "bad UTF-8 in SASL")
                                })?;
                            let st = scram_state.as_mut().ok_or_else(|| {
                                io::Error::other("unexpected SASLContinue without state")
                            })?;
                            let client_final = st.handle_server_first(server_first)?;
                            write_pg_msg(&mut stream, b'p', client_final.as_bytes())?;
                        }
                        12 => {
                            // AuthenticationSASLFinal: verify server signature!
                            let server_final =
                                std::str::from_utf8(&payload[4..]).map_err(|_| {
                                    io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "bad UTF-8 in SASLFinal",
                                    )
                                })?;
                            let st = scram_state.as_ref().ok_or_else(|| {
                                io::Error::other("unexpected SASLFinal without state")
                            })?;
                            st.verify_server_final(server_final)?;
                        }
                        other => {
                            return Err(io::Error::other(format!(
                                "unsupported PG auth method {other}"
                            )));
                        }
                    }
                }
                b'S' | b'K' => {} // ParameterStatus / BackendKeyData
                b'Z' => return Ok(Self { stream }),
                b'E' => return Err(io::Error::other(parse_pg_error(&payload))),
                _ => {}
            }
        }
    }

    /// Executes a PostgreSQL Simple Query (`'Q'`).
    pub fn query(&mut self, sql: &str) -> io::Result<PgQueryResult> {
        let mut payload = sql.as_bytes().to_vec();
        payload.push(0);
        write_pg_msg(&mut self.stream, b'Q', &payload)?;
        self.read_query_response()
    }

    /// Executes a PostgreSQL Extended Protocol parameterized query (`Parse` + `Bind` + `Execute` + `Sync`).
    pub fn query_params(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> io::Result<PgQueryResult> {
        // Parse ('P'): stmt="", query=sql, ntypes=0
        let mut parse = Vec::new();
        parse.push(0);
        parse.extend_from_slice(sql.as_bytes());
        parse.push(0);
        parse.extend_from_slice(&0u16.to_be_bytes());
        write_pg_msg(&mut self.stream, b'P', &parse)?;

        // Bind ('B'): portal="", stmt="", nfmt=0, nparams, params..., nresfmt=0
        let mut bind = Vec::new();
        bind.push(0);
        bind.push(0);
        bind.extend_from_slice(&0u16.to_be_bytes());
        bind.extend_from_slice(&(params.len() as u16).to_be_bytes());
        for p in params {
            match p {
                Some(s) => {
                    bind.extend_from_slice(&(s.len() as i32).to_be_bytes());
                    bind.extend_from_slice(s.as_bytes());
                }
                None => bind.extend_from_slice(&(-1i32).to_be_bytes()),
            }
        }
        bind.extend_from_slice(&0u16.to_be_bytes());
        write_pg_msg(&mut self.stream, b'B', &bind)?;

        // Describe Portal ('D'): 'P', portal=""
        write_pg_msg(&mut self.stream, b'D', &[b'P', 0])?;
        // Execute ('E'): portal="", max_rows=0
        write_pg_msg(&mut self.stream, b'E', &[0, 0, 0, 0, 0])?;
        // Sync ('S')
        write_pg_msg(&mut self.stream, b'S', &[])?;

        self.read_query_response()
    }

    fn read_query_response(&mut self) -> io::Result<PgQueryResult> {
        let mut result = PgQueryResult::default();
        let mut pending_err: Option<String> = None;

        loop {
            let (tag, payload) = read_pg_msg(&mut self.stream)?;
            match tag {
                b'T' => {
                    result.columns = parse_row_description(&payload);
                }
                b'D' => {
                    result.rows.push(parse_data_row(&payload));
                }
                b'C' => {
                    result.command_tag = read_cstr(&payload, 0).0;
                }
                b'E' => {
                    pending_err = Some(parse_pg_error(&payload));
                }
                b'Z' => {
                    if let Some(err) = pending_err {
                        return Err(io::Error::other(err));
                    }
                    return Ok(result);
                }
                _ => {} // '1' ParseComplete, '2' BindComplete, 'n' NoData, etc.
            }
        }
    }
}

// =============================================================================
// RFC 7677 SCRAM-SHA-256 + PBKDF2-HMAC-SHA256 + Base64 (Zero External Deps)
// =============================================================================

fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha256(password, &salt_block);
    let mut out = u;
    for _ in 1..iterations {
        u = hmac_sha256(password, &u);
        for (o, b) in out.iter_mut().zip(u.iter()) {
            *o ^= *b;
        }
    }
    out
}

fn xor32(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = a[i] ^ b[i];
    }
    out
}

struct ScramClientState {
    user: String,
    password: String,
    client_nonce: String,
    expected_server_sig: Option<[u8; 32]>,
}

impl ScramClientState {
    fn new(user: &str, password: &str) -> Self {
        let mut nonce_raw = [0u8; 18];
        let _ = crate::sec_std::csprng::fill_bytes(&mut nonce_raw);
        Self {
            user: user.to_string(),
            password: password.to_string(),
            client_nonce: b64_encode(&nonce_raw),
            expected_server_sig: None,
        }
    }

    fn client_first_bare(&self) -> String {
        format!("n={},r={}", self.user, self.client_nonce)
    }

    fn client_first_message(&self) -> String {
        format!("n,,{}", self.client_first_bare())
    }

    fn handle_server_first(&mut self, server_first: &str) -> io::Result<String> {
        let mut r_nonce = "";
        let mut salt_b64 = "";
        let mut iters = 0u32;
        for part in server_first.split(',') {
            if let Some(v) = part.strip_prefix("r=") {
                r_nonce = v;
            } else if let Some(v) = part.strip_prefix("s=") {
                salt_b64 = v;
            } else if let Some(v) = part.strip_prefix("i=") {
                iters = v.parse::<u32>().unwrap_or(0);
            }
        }
        if !r_nonce.starts_with(&self.client_nonce) || salt_b64.is_empty() || iters == 0 {
            return Err(io::Error::other("malformed SCRAM-SHA-256 server-first"));
        }
        let salt = b64_decode(salt_b64)?;
        let salted_pw = pbkdf2_hmac_sha256(self.password.as_bytes(), &salt, iters);
        let client_key = hmac_sha256(&salted_pw, b"Client Key");
        let stored_key = sha256(&client_key);
        let server_key = hmac_sha256(&salted_pw, b"Server Key");

        let client_final_no_proof = format!("c=biws,r={r_nonce}");
        let auth_msg = format!(
            "{},{server_first},{client_final_no_proof}",
            self.client_first_bare()
        );
        let client_sig = hmac_sha256(&stored_key, auth_msg.as_bytes());
        let client_proof = xor32(&client_key, &client_sig);
        let server_sig = hmac_sha256(&server_key, auth_msg.as_bytes());
        self.expected_server_sig = Some(server_sig);

        Ok(format!(
            "{client_final_no_proof},p={}",
            b64_encode(&client_proof)
        ))
    }

    fn verify_server_final(&self, server_final: &str) -> io::Result<()> {
        let Some(v_b64) = server_final.strip_prefix("v=") else {
            return Err(io::Error::other(format!(
                "SCRAM-SHA-256 server-final error: {server_final}"
            )));
        };
        let got = b64_decode(v_b64)?;
        let exp = self
            .expected_server_sig
            .ok_or_else(|| io::Error::other("missing expected server signature"))?;
        if got.len() != 32 || !ct_eq(&got, &exp) {
            return Err(io::Error::other("SCRAM-SHA-256 server signature mismatch"));
        }
        Ok(())
    }
}

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHA[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHA[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_decode(s: &str) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity((s.len() * 3) / 4);
    let mut vals = [0u8; 4];
    let mut idx = 0usize;
    let mut pad = 0usize;
    for b in s.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = if b == b'=' {
            pad += 1;
            0
        } else if let Some(pos) = B64_ALPHA.iter().position(|&c| c == b) {
            pos as u8
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid base64 byte",
            ));
        };
        vals[idx] = v;
        idx += 1;
        if idx == 4 {
            let n = (u32::from(vals[0]) << 18)
                | (u32::from(vals[1]) << 12)
                | (u32::from(vals[2]) << 6)
                | u32::from(vals[3]);
            out.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xFF) as u8);
            }
            if pad < 1 {
                out.push((n & 0xFF) as u8);
            }
            idx = 0;
            pad = 0;
        }
    }
    Ok(out)
}

// =============================================================================
// PostgreSQL Wire Codec Helpers
// =============================================================================

fn write_pg_msg(stream: &mut TcpStream, tag: u8, payload: &[u8]) -> io::Result<()> {
    let len = (payload.len() + 4) as u32;
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(tag);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(payload);
    stream.write_all(&frame)?;
    stream.flush()
}

fn read_pg_msg(stream: &mut TcpStream) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_be_bytes(hdr[1..5].try_into().unwrap()) as usize;
    if len < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PG msg len",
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

fn parse_row_description(payload: &[u8]) -> Vec<String> {
    if payload.len() < 2 {
        return Vec::new();
    }
    let count = u16::from_be_bytes(payload[0..2].try_into().unwrap()) as usize;
    let mut cols = Vec::with_capacity(count);
    let mut pos = 2usize;
    for _ in 0..count {
        if pos >= payload.len() {
            break;
        }
        let (name, next) = read_cstr(payload, pos);
        cols.push(name);
        pos = next + 18; // skip table_oid(4)+attr(2)+type_oid(4)+typlen(2)+atttypmod(4)+fmt(2)
    }
    cols
}

fn parse_data_row(payload: &[u8]) -> Vec<Option<String>> {
    if payload.len() < 2 {
        return Vec::new();
    }
    let count = u16::from_be_bytes(payload[0..2].try_into().unwrap()) as usize;
    let mut row = Vec::with_capacity(count);
    let mut pos = 2usize;
    for _ in 0..count {
        if pos + 4 > payload.len() {
            break;
        }
        let len = i32::from_be_bytes(payload[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if len < 0 {
            row.push(None);
        } else {
            let l = len as usize;
            let end = (pos + l).min(payload.len());
            row.push(Some(
                String::from_utf8_lossy(&payload[pos..end]).to_string(),
            ));
            pos = end;
        }
    }
    row
}

fn parse_pg_error(payload: &[u8]) -> String {
    let mut pos = 0usize;
    while pos < payload.len() {
        let code = payload[pos];
        if code == 0 {
            break;
        }
        let (msg, next) = read_cstr(payload, pos + 1);
        if code == b'M' {
            return msg;
        }
        pos = next;
    }
    "PostgreSQL error".to_string()
}

// =============================================================================
// Real Loopback PostgreSQL v3.0 + SCRAM-SHA-256 Verification Server
// =============================================================================

/// Live loopback PostgreSQL v3.0 wire server implementing real RFC 7677 `SCRAM-SHA-256`
/// cryptographic verification, Simple Query, and Extended Protocol parameterized queries.
pub struct PgMockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl PgMockServer {
    pub fn start(user: &str, password: &str, database: &str) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let expected_user = user.to_string();
        let expected_pw = password.to_string();
        let expected_db = database.to_string();
        let kv_table: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));

        let thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_loop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nodelay(true);
                        let u = expected_user.clone();
                        let p = expected_pw.clone();
                        let d = expected_db.clone();
                        let tbl = Arc::clone(&kv_table);
                        let stop_c = Arc::clone(&stop_loop);
                        workers.push(thread::spawn(move || {
                            handle_pg_conn(stream, &u, &p, &d, tbl, stop_c)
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
            thread: Some(thread),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for PgMockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn handle_pg_conn(
    mut stream: TcpStream,
    expected_user: &str,
    expected_pw: &str,
    _expected_db: &str,
    kv_table: Arc<Mutex<HashMap<String, String>>>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    // 1. Read StartupMessage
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

    // 2. Perform real RFC 7677 SCRAM-SHA-256 handshake
    let mut sasl_offer = 10u32.to_be_bytes().to_vec();
    sasl_offer.extend_from_slice(b"SCRAM-SHA-256\0\0");
    if write_pg_msg(&mut stream, b'R', &sasl_offer).is_err() {
        return;
    }

    let Ok((b'p', init_payload)) = read_pg_msg(&mut stream) else {
        return;
    };
    let (mech, pos) = read_cstr(&init_payload, 0);
    if mech != "SCRAM-SHA-256" || pos + 4 > init_payload.len() {
        let _ = send_pg_error(&mut stream, "unsupported SASL mechanism");
        return;
    }
    let cfirst_len = u32::from_be_bytes(init_payload[pos..pos + 4].try_into().unwrap()) as usize;
    let client_first = String::from_utf8_lossy(&init_payload[pos + 4..pos + 4 + cfirst_len]);
    let bare = client_first.strip_prefix("n,,").unwrap_or(&client_first);
    let mut client_user = "";
    let mut client_nonce = "";
    for part in bare.split(',') {
        if let Some(v) = part.strip_prefix("n=") {
            client_user = v;
        } else if let Some(v) = part.strip_prefix("r=") {
            client_nonce = v;
        }
    }
    if client_user != expected_user {
        let _ = send_pg_error(&mut stream, "password authentication failed");
        return;
    }

    let salt = b"noesis_pg_salt16";
    let iters = 4096u32;
    let combined_nonce = format!("{client_nonce}NoesisSrvNonce99");
    let server_first = format!("r={combined_nonce},s={},i={iters}", b64_encode(salt));
    let mut cont = 11u32.to_be_bytes().to_vec();
    cont.extend_from_slice(server_first.as_bytes());
    if write_pg_msg(&mut stream, b'R', &cont).is_err() {
        return;
    }

    let Ok((b'p', cfinal_payload)) = read_pg_msg(&mut stream) else {
        return;
    };
    let client_final = String::from_utf8_lossy(&cfinal_payload);
    let Some((no_proof, proof_b64)) = client_final.rsplit_once(",p=") else {
        let _ = send_pg_error(&mut stream, "malformed SCRAM client-final");
        return;
    };
    let Ok(client_proof) = b64_decode(proof_b64) else {
        let _ = send_pg_error(&mut stream, "bad SCRAM proof base64");
        return;
    };

    let salted_pw = pbkdf2_hmac_sha256(expected_pw.as_bytes(), salt, iters);
    let exp_client_key = hmac_sha256(&salted_pw, b"Client Key");
    let stored_key = sha256(&exp_client_key);
    let server_key = hmac_sha256(&salted_pw, b"Server Key");
    let auth_msg = format!("{bare},{server_first},{no_proof}");
    let client_sig = hmac_sha256(&stored_key, auth_msg.as_bytes());
    if client_proof.len() != 32 {
        let _ = send_pg_error(&mut stream, "password authentication failed");
        return;
    }
    let mut proof_arr = [0u8; 32];
    proof_arr.copy_from_slice(&client_proof);
    let recovered_key = xor32(&proof_arr, &client_sig);
    if !ct_eq(&sha256(&recovered_key), &stored_key) {
        let _ = send_pg_error(&mut stream, "password authentication failed for user");
        return;
    }

    let server_sig = hmac_sha256(&server_key, auth_msg.as_bytes());
    let mut fin = 12u32.to_be_bytes().to_vec();
    fin.extend_from_slice(format!("v={}", b64_encode(&server_sig)).as_bytes());
    let _ = write_pg_msg(&mut stream, b'R', &fin);
    let _ = write_pg_msg(&mut stream, b'R', &0u32.to_be_bytes()); // AuthenticationOk
    let _ = write_pg_msg(&mut stream, b'Z', b"I"); // ReadyForQuery

    // 3. Query loop (Simple & Extended protocol)
    let _ = stream.set_read_timeout(Some(Duration::from_millis(40)));
    let mut last_sql = String::new();
    let mut last_params: Vec<Option<String>> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let (tag, payload) = match read_pg_msg(&mut stream) {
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
                exec_mock_sql(&mut stream, &sql, &[], &kv_table);
                let _ = write_pg_msg(&mut stream, b'Z', b"I");
            }
            b'P' => {
                let (_, pos) = read_cstr(&payload, 0);
                let (sql, _) = read_cstr(&payload, pos);
                last_sql = sql;
                let _ = write_pg_msg(&mut stream, b'1', &[]);
            }
            b'B' => {
                let (_, p1) = read_cstr(&payload, 0);
                let (_, mut pos) = read_cstr(&payload, p1);
                let nfmt = u16::from_be_bytes(payload[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2 + nfmt * 2;
                let nparams =
                    u16::from_be_bytes(payload[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                last_params.clear();
                for _ in 0..nparams {
                    let plen = i32::from_be_bytes(payload[pos..pos + 4].try_into().unwrap());
                    pos += 4;
                    if plen < 0 {
                        last_params.push(None);
                    } else {
                        let l = plen as usize;
                        last_params.push(Some(
                            String::from_utf8_lossy(&payload[pos..pos + l]).to_string(),
                        ));
                        pos += l;
                    }
                }
                let _ = write_pg_msg(&mut stream, b'2', &[]);
            }
            b'D' => {}
            b'E' => {
                exec_mock_sql(&mut stream, &last_sql, &last_params, &kv_table);
            }
            b'S' => {
                let _ = write_pg_msg(&mut stream, b'Z', b"I");
            }
            b'X' => break,
            _ => {}
        }
    }
}

fn send_pg_error(stream: &mut TcpStream, msg: &str) -> io::Result<()> {
    let mut p = Vec::new();
    p.push(b'S');
    p.extend_from_slice(b"FATAL\0");
    p.push(b'M');
    p.extend_from_slice(msg.as_bytes());
    p.push(0);
    p.push(0);
    write_pg_msg(stream, b'E', &p)
}

fn send_row_desc(stream: &mut TcpStream, cols: &[&str]) {
    let mut p = Vec::new();
    p.extend_from_slice(&(cols.len() as u16).to_be_bytes());
    for c in cols {
        p.extend_from_slice(c.as_bytes());
        p.push(0);
        p.extend_from_slice(&[0u8; 18]);
    }
    let _ = write_pg_msg(stream, b'T', &p);
}

fn send_data_row(stream: &mut TcpStream, vals: &[Option<&str>]) {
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
    let _ = write_pg_msg(stream, b'D', &p);
}

fn exec_mock_sql(
    stream: &mut TcpStream,
    sql: &str,
    params: &[Option<String>],
    kv: &Arc<Mutex<HashMap<String, String>>>,
) {
    let up = sql.trim().to_ascii_uppercase();
    if up.starts_with("INSERT INTO KV") {
        let k = params.first().and_then(|x| x.clone()).unwrap_or_default();
        let v = params.get(1).and_then(|x| x.clone()).unwrap_or_default();
        kv.lock().unwrap().insert(k, v);
        let _ = write_pg_msg(stream, b'C', b"INSERT 0 1\0");
    } else if up.starts_with("SELECT KEY, VAL FROM KV") {
        let k = params.first().and_then(|x| x.clone()).unwrap_or_default();
        send_row_desc(stream, &["key", "val"]);
        if let Some(v) = kv.lock().unwrap().get(&k).cloned() {
            send_data_row(stream, &[Some(k.as_str()), Some(v.as_str())]);
        }
        let _ = write_pg_msg(stream, b'C', b"SELECT 1\0");
    } else {
        send_row_desc(stream, &["id", "lang"]);
        send_data_row(stream, &[Some("1"), Some("noesis")]);
        let _ = write_pg_msg(stream, b'C', b"SELECT 1\0");
    }
}
