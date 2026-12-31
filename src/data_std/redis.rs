//! Zero-Dependency Redis RESP2/RESP3 Wire Protocol Client & Loopback Test Server (`noesis::data_std::redis`).

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Typed Redis RESP2 / RESP3 value.
#[derive(Debug, Clone, PartialEq)]
pub enum RespValue {
    SimpleString(String),
    Error(String),
    Integer(i64),
    BulkString(Vec<u8>),
    Null,
    Array(Vec<RespValue>),
    Boolean(bool),
    Double(f64),
}

/// Encodes a RESP array command (e.g. `["SET", "k", "v"]`) into wire bytes.
pub fn encode_resp_command(args: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(args.len() * 16 + 16);
    out.extend_from_slice(format!("*{}\r\n", args.len()).as_bytes());
    for a in args {
        out.extend_from_slice(format!("${}\r\n", a.len()).as_bytes());
        out.extend_from_slice(a);
        out.extend_from_slice(b"\r\n");
    }
    out
}

/// Encodes a [`RespValue`] into RESP2/RESP3 wire bytes.
pub fn encode_resp_value(val: &RespValue) -> Vec<u8> {
    match val {
        RespValue::SimpleString(s) => format!("+{s}\r\n").into_bytes(),
        RespValue::Error(e) => format!("-{e}\r\n").into_bytes(),
        RespValue::Integer(n) => format!(":{n}\r\n").into_bytes(),
        RespValue::Null => b"$-1\r\n".to_vec(),
        RespValue::BulkString(b) => {
            let mut out = format!("${}\r\n", b.len()).into_bytes();
            out.extend_from_slice(b);
            out.extend_from_slice(b"\r\n");
            out
        }
        RespValue::Boolean(b) => (if *b { "#t\r\n" } else { "#f\r\n" }).as_bytes().to_vec(),
        RespValue::Double(d) => format!(",{d}\r\n").into_bytes(),
        RespValue::Array(items) => {
            let mut out = format!("*{}\r\n", items.len()).into_bytes();
            for it in items {
                out.extend_from_slice(&encode_resp_value(it));
            }
            out
        }
    }
}

fn read_crlf_line<R: BufRead>(r: &mut R) -> io::Result<String> {
    let mut line = String::new();
    let n = r.read_line(&mut line)?;
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "connection closed by Redis server",
        ));
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(line)
}

/// Decodes one RESP2/RESP3 frame from a buffered stream.
pub fn decode_resp_value<R: BufRead>(r: &mut R) -> io::Result<RespValue> {
    let line = read_crlf_line(r)?;
    let mut chars = line.chars();
    let prefix = chars
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty RESP frame prefix"))?;
    let rest = &line[prefix.len_utf8()..];
    match prefix {
        '+' => Ok(RespValue::SimpleString(rest.to_string())),
        '-' => Ok(RespValue::Error(rest.to_string())),
        ':' => {
            let n = rest.parse::<i64>().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad RESP int: {e}"))
            })?;
            Ok(RespValue::Integer(n))
        }
        '_' => Ok(RespValue::Null),
        '#' => Ok(RespValue::Boolean(rest == "t")),
        ',' => {
            let d = rest.parse::<f64>().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad RESP double: {e}"))
            })?;
            Ok(RespValue::Double(d))
        }
        '$' => {
            let len = rest.parse::<isize>().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad RESP bulk len: {e}"),
                )
            })?;
            if len < 0 {
                return Ok(RespValue::Null);
            }
            let mut buf = vec![0u8; len as usize];
            r.read_exact(&mut buf)?;
            let mut crlf = [0u8; 2];
            r.read_exact(&mut crlf)?;
            Ok(RespValue::BulkString(buf))
        }
        '*' => {
            let count = rest.parse::<isize>().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad RESP array len: {e}"),
                )
            })?;
            if count < 0 {
                return Ok(RespValue::Null);
            }
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(decode_resp_value(r)?);
            }
            Ok(RespValue::Array(items))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported RESP prefix `{other}`"),
        )),
    }
}

/// Zero-dependency Redis RESP2/RESP3 TCP client with full command pipelining.
pub struct RedisClient {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl RedisClient {
    pub fn connect(addr: SocketAddr) -> io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let writer = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::with_capacity(64 * 1024, stream),
            writer,
        })
    }

    pub fn command(&mut self, args: &[&[u8]]) -> io::Result<RespValue> {
        let wire = encode_resp_command(args);
        self.writer.write_all(&wire)?;
        decode_resp_value(&mut self.reader)
    }

    /// Sends a batch of commands in a single TCP flush and reads all responses in order.
    pub fn pipeline(&mut self, commands: &[Vec<Vec<u8>>]) -> io::Result<Vec<RespValue>> {
        let mut wire = Vec::with_capacity(commands.len() * 32);
        for cmd in commands {
            let refs: Vec<&[u8]> = cmd.iter().map(|v| v.as_slice()).collect();
            wire.extend_from_slice(&encode_resp_command(&refs));
        }
        self.writer.write_all(&wire)?;
        self.writer.flush()?;
        let mut out = Vec::with_capacity(commands.len());
        for _ in 0..commands.len() {
            out.push(decode_resp_value(&mut self.reader)?);
        }
        Ok(out)
    }

    pub fn ping(&mut self) -> io::Result<String> {
        match self.command(&[b"PING"])? {
            RespValue::SimpleString(s) => Ok(s),
            RespValue::BulkString(b) => Ok(String::from_utf8_lossy(&b).to_string()),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected PING reply: {other:?}"
            ))),
        }
    }

    pub fn set(&mut self, key: &str, val: &[u8]) -> io::Result<()> {
        match self.command(&[b"SET", key.as_bytes(), val])? {
            RespValue::SimpleString(ref s) if s == "OK" => Ok(()),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!("unexpected SET reply: {other:?}"))),
        }
    }

    pub fn get(&mut self, key: &str) -> io::Result<Option<Vec<u8>>> {
        match self.command(&[b"GET", key.as_bytes()])? {
            RespValue::Null => Ok(None),
            RespValue::BulkString(b) => Ok(Some(b)),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!("unexpected GET reply: {other:?}"))),
        }
    }

    pub fn del(&mut self, key: &str) -> io::Result<i64> {
        match self.command(&[b"DEL", key.as_bytes()])? {
            RespValue::Integer(n) => Ok(n),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!("unexpected DEL reply: {other:?}"))),
        }
    }

    pub fn incr(&mut self, key: &str) -> io::Result<i64> {
        match self.command(&[b"INCR", key.as_bytes()])? {
            RespValue::Integer(n) => Ok(n),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected INCR reply: {other:?}"
            ))),
        }
    }

    pub fn hset(&mut self, key: &str, field: &str, val: &[u8]) -> io::Result<i64> {
        match self.command(&[b"HSET", key.as_bytes(), field.as_bytes(), val])? {
            RespValue::Integer(n) => Ok(n),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected HSET reply: {other:?}"
            ))),
        }
    }

    pub fn hget(&mut self, key: &str, field: &str) -> io::Result<Option<Vec<u8>>> {
        match self.command(&[b"HGET", key.as_bytes(), field.as_bytes()])? {
            RespValue::Null => Ok(None),
            RespValue::BulkString(b) => Ok(Some(b)),
            RespValue::Error(e) => Err(io::Error::other(e)),
            other => Err(io::Error::other(format!(
                "unexpected HGET reply: {other:?}"
            ))),
        }
    }
}

#[derive(Default)]
struct RedisStore {
    kv: HashMap<Vec<u8>, Vec<u8>>,
    hashes: HashMap<Vec<u8>, HashMap<Vec<u8>, Vec<u8>>>,
}

/// Real loopback TCP Redis RESP2/RESP3 server for deterministic tests & pipelining benchmarks.
pub struct RedisMockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl RedisMockServer {
    pub fn start() -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let store = Arc::new(Mutex::new(RedisStore::default()));

        let thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_loop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nodelay(true);
                        let st = Arc::clone(&store);
                        let stop_c = Arc::clone(&stop_loop);
                        workers.push(thread::spawn(move || handle_redis_conn(stream, st, stop_c)));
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

impl Drop for RedisMockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn handle_redis_conn(stream: TcpStream, store: Arc<Mutex<RedisStore>>, stop: Arc<AtomicBool>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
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
        let reply = eval_redis_cmd(&req, &store);
        let wire = encode_resp_value(&reply);
        if writer.write_all(&wire).is_err() {
            break;
        }
    }
}

fn eval_redis_cmd(req: &RespValue, store: &Arc<Mutex<RedisStore>>) -> RespValue {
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

    let mut st = store.lock().expect("redis store lock");
    match cmd.as_str() {
        "PING" => RespValue::SimpleString("PONG".to_string()),
        "SET" => match (arg_bytes(1), arg_bytes(2)) {
            (Some(k), Some(v)) => {
                st.kv.insert(k.to_vec(), v.to_vec());
                RespValue::SimpleString("OK".to_string())
            }
            _ => RespValue::Error("ERR wrong number of arguments for SET".to_string()),
        },
        "GET" => match arg_bytes(1) {
            Some(k) => match st.kv.get(k) {
                Some(v) => RespValue::BulkString(v.clone()),
                None => RespValue::Null,
            },
            None => RespValue::Error("ERR wrong number of arguments for GET".to_string()),
        },
        "DEL" => match arg_bytes(1) {
            Some(k) => RespValue::Integer(i64::from(st.kv.remove(k).is_some())),
            None => RespValue::Error("ERR wrong number of arguments for DEL".to_string()),
        },
        "INCR" => match arg_bytes(1) {
            Some(k) => {
                let cur: i64 = st
                    .kv
                    .get(k)
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let next = cur + 1;
                st.kv.insert(k.to_vec(), next.to_string().into_bytes());
                RespValue::Integer(next)
            }
            None => RespValue::Error("ERR wrong number of arguments for INCR".to_string()),
        },
        "HSET" => match (arg_bytes(1), arg_bytes(2), arg_bytes(3)) {
            (Some(k), Some(f), Some(v)) => {
                let h = st.hashes.entry(k.to_vec()).or_default();
                let is_new = h.insert(f.to_vec(), v.to_vec()).is_none();
                RespValue::Integer(i64::from(is_new))
            }
            _ => RespValue::Error("ERR wrong number of arguments for HSET".to_string()),
        },
        "HGET" => match (arg_bytes(1), arg_bytes(2)) {
            (Some(k), Some(f)) => match st.hashes.get(k).and_then(|h| h.get(f)) {
                Some(v) => RespValue::BulkString(v.clone()),
                None => RespValue::Null,
            },
            _ => RespValue::Error("ERR wrong number of arguments for HGET".to_string()),
        },
        other => RespValue::Error(format!("ERR unknown command '{other}'")),
    }
}
