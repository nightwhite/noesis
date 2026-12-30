//! Integration tests for Issue #34 (`[M6/PR-4]`):
//! `noesis::std` Network, File, HTTP/1.1 Protocol, Time & Structured Logging Standard Library.

use std::fs;
use std::io::{self, Cursor, Read};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use noesis::io_pal::{clock_monotonic_ns, ArenaExecutor, BackendKind, CompletionRing, OwnedBuf};
use noesis::mcp::json::{parse_json, JsonValue};
use noesis::net_std::{
    civil_from_days, days_from_civil, decode_chunked_in_place, is_leap_year, parse_request,
    parse_request_owned, parse_response, percent_decode, read_file_owned,
    scan_json_structural_tape, write_file_owned, write_response_into_buf, ArenaHttpRequestTask,
    AsyncTcpListener, AsyncTcpStream, BufferedLineScanner, FileRingReader, FileRingWriter,
    HttpClient, HttpLimits, HttpMethod, HttpParseError, HttpResponse, HttpResponseWriter,
    HttpRouter, HttpServer, HttpServerConfig, HttpStatus, HttpVersion, LogField, LogLevel,
    LogValue, MonotonicInstant, RingFileRead, StructuredLogger, UdpEndpoint, UnixDomainListener,
    UnixDomainStream, UtcTimestamp,
};

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/noesis_std_net_{tag}_{}_{}.{ext}",
        std::process::id(),
        clock_monotonic_ns()
    ))
}

/// Helper `io::Read` implementation that intentionally delivers at most `max_chunk` bytes
/// per `read()` call to exercise partial reads and boundary splits in `BufferedLineScanner`.
struct TrickleReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_chunk: usize,
}

impl<'a> TrickleReader<'a> {
    fn new(data: &'a [u8], max_chunk: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_chunk: max_chunk.max(1),
        }
    }
}

impl Read for TrickleReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_chunk);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

// =============================================================================
// 1. std::net Tests (Async TCP, UDP, Unix Domain Sockets)
// =============================================================================

#[test]
fn net_async_tcp_roundtrip_over_completion_ring_zero_copy() {
    let listener = AsyncTcpListener::bind_loopback(0).expect("bind loopback TCP listener");
    let port = listener.port();
    assert!(port > 0);
    assert_eq!(
        listener.local_addr(),
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)
    );

    let server_thread = thread::spawn(move || {
        let mut ring = CompletionRing::new(16).expect("server ring");
        let stream = listener.accept_on(&mut ring).expect("accept_on");

        let rx = OwnedBuf::new(256);
        let rx_addr = rx.raw_addr();
        let rx_tok = rx.token_id();
        let (rx, n) = stream.read_owned(&mut ring, rx).expect("server read_owned");
        assert_eq!(
            rx.raw_addr(),
            rx_addr,
            "read must preserve OwnedBuf raw_addr"
        );
        assert_eq!(
            rx.token_id(),
            rx_tok,
            "read must preserve OwnedBuf token_id"
        );
        assert_eq!(&rx.as_slice()[..n], b"hello-completion-ring-tcp");

        let mut tx = rx;
        tx.write_bytes(b"ack:hello-completion-ring-tcp").unwrap();
        let tx = stream
            .write_all_owned(&mut ring, tx)
            .expect("server write_all_owned");
        assert_eq!(
            tx.raw_addr(),
            rx_addr,
            "write must reuse exact same OwnedBuf"
        );

        // Wait for client's clean EOF after shutdown_write.
        let (eof_buf, eof_n) = stream.read_owned(&mut ring, tx).expect("eof read");
        assert_eq!(eof_n, 0);
        assert_eq!(eof_buf.raw_addr(), rx_addr);
    });

    let mut client_ring = CompletionRing::new(16).expect("client ring");
    let client = AsyncTcpStream::connect_loopback(port).expect("connect_loopback");

    let tx = OwnedBuf::from_bytes(b"hello-completion-ring-tcp");
    let tx_addr = tx.raw_addr();
    let tx_tok = tx.token_id();
    let tx = client
        .write_all_owned(&mut client_ring, tx)
        .expect("client write_all_owned");
    assert_eq!(tx.raw_addr(), tx_addr);
    assert_eq!(tx.token_id(), tx_tok);

    let rx = OwnedBuf::new(256);
    let rx_addr = rx.raw_addr();
    let (rx, n) = client
        .read_owned(&mut client_ring, rx)
        .expect("client read_owned");
    assert_eq!(rx.raw_addr(), rx_addr);
    assert_eq!(&rx.as_slice()[..n], b"ack:hello-completion-ring-tcp");

    client.shutdown_write().expect("shutdown_write");
    server_thread.join().expect("server thread clean exit");
}

#[cfg(target_os = "linux")]
#[test]
fn net_async_tcp_epoll_fallback_parity() {
    let listener = AsyncTcpListener::bind_loopback(0).expect("bind TCP listener");
    let port = listener.port();

    let server_thread = thread::spawn(move || {
        let mut ring = CompletionRing::new_epoll_fallback(16).expect("epoll fallback ring");
        assert_eq!(ring.backend_kind(), BackendKind::EpollFallback);
        let stream = listener.accept_on(&mut ring).expect("epoll accept_on");

        let rx = OwnedBuf::new(128);
        let addr = rx.raw_addr();
        let (mut rx, n) = stream.read_owned(&mut ring, rx).expect("epoll read_owned");
        assert_eq!(rx.raw_addr(), addr);
        assert_eq!(&rx.as_slice()[..n], b"epoll-parity-ping");

        rx.write_bytes(b"epoll-parity-pong").unwrap();
        let rx = stream
            .write_all_owned(&mut ring, rx)
            .expect("epoll write_all_owned");
        assert_eq!(rx.raw_addr(), addr);
    });

    let mut ring = CompletionRing::new_epoll_fallback(16).expect("client epoll ring");
    let client = AsyncTcpStream::connect_loopback(port).expect("connect_loopback");
    let tx = OwnedBuf::from_bytes(b"epoll-parity-ping");
    let _ = client.write_all_owned(&mut ring, tx).unwrap();

    let rx = OwnedBuf::new(128);
    let (rx, n) = client.read_owned(&mut ring, rx).unwrap();
    assert_eq!(&rx.as_slice()[..n], b"epoll-parity-pong");
    server_thread.join().unwrap();
}

#[test]
fn net_udp_endpoint_loopback_ephemeral_datagram_exchange() {
    let server = UdpEndpoint::bind_loopback(0).expect("bind server UDP ephemeral");
    let client = UdpEndpoint::bind_loopback(0).expect("bind client UDP ephemeral");
    assert!(server.port() > 0);
    assert!(client.port() > 0);
    assert_ne!(server.port(), client.port());

    let server_addr = server.local_addr();
    let client_addr = client.local_addr();

    // Non-blocking try_recv_from on empty socket returns Ok(None).
    let mut scratch = [0u8; 64];
    assert_eq!(server.try_recv_from(&mut scratch).unwrap(), None);

    // Send datagram client -> server and receive via CompletionRing zero-copy OwnedBuf.
    let payload = b"udp-datagram-zero-copy-noesis";
    let sent = client.send_to(payload, server_addr).expect("UDP send_to");
    assert_eq!(sent, payload.len());

    let mut ring = CompletionRing::new(16).expect("UDP ring");
    let rx = OwnedBuf::new(128);
    let rx_addr = rx.raw_addr();
    let rx_tok = rx.token_id();
    let (rx, n, peer) = server
        .recv_from_owned(&mut ring, rx)
        .expect("UDP recv_from_owned");
    assert_eq!(rx.raw_addr(), rx_addr);
    assert_eq!(rx.token_id(), rx_tok);
    assert_eq!(&rx.as_slice()[..n], payload);
    assert_eq!(peer, client_addr);

    // Reply server -> client via send_to_owned and verify client.recv_from.
    let reply = OwnedBuf::from_bytes(b"udp-pong-42");
    let reply_addr = reply.raw_addr();
    let (reply, reply_n) = server
        .send_to_owned(reply, peer)
        .expect("UDP send_to_owned");
    assert_eq!(reply.raw_addr(), reply_addr);
    assert_eq!(reply_n, 11);

    let (got_n, from) = client.recv_from(&mut scratch).expect("client recv_from");
    assert_eq!(&scratch[..got_n], b"udp-pong-42");
    assert_eq!(from, server_addr);
}

#[test]
fn net_unix_domain_socket_ipc_roundtrip_and_drop_cleanup() {
    let sock_path = tmp_path("unix_ipc", "sock");
    let _ = fs::remove_file(&sock_path);

    // Overlong path cleanly rejected with InvalidInput.
    let too_long = PathBuf::from(format!("/tmp/{}.sock", "a".repeat(200)));
    let err = UnixDomainListener::bind(&too_long).expect_err("overlong sun_path must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

    {
        let listener = UnixDomainListener::bind(&sock_path).expect("bind AF_UNIX listener");
        assert!(
            sock_path.exists(),
            "socket path must exist on filesystem while listener is alive"
        );
        assert_eq!(listener.path(), sock_path.as_path());

        let connect_path = sock_path.clone();
        let client_thread = thread::spawn(move || {
            let mut ring = CompletionRing::new(16).expect("unix client ring");
            let stream = UnixDomainStream::connect(&connect_path).expect("connect AF_UNIX");

            let tx = OwnedBuf::from_bytes(b"unix-ipc-zero-copy-msg");
            let tx_addr = tx.raw_addr();
            let tx = stream
                .write_all_owned(&mut ring, tx)
                .expect("unix write_all_owned");
            assert_eq!(tx.raw_addr(), tx_addr);

            let rx = OwnedBuf::new(128);
            let rx_addr = rx.raw_addr();
            let (rx, n) = stream.read_owned(&mut ring, rx).expect("unix read_owned");
            assert_eq!(rx.raw_addr(), rx_addr);
            assert_eq!(&rx.as_slice()[..n], b"unix-ipc-reply-ok");
        });

        let mut ring = CompletionRing::new(16).expect("unix server ring");
        let server_stream = listener.accept_on(&mut ring).expect("unix accept_on");

        let rx = OwnedBuf::new(128);
        let rx_addr = rx.raw_addr();
        let (mut rx, n) = server_stream
            .read_owned(&mut ring, rx)
            .expect("server unix read");
        assert_eq!(rx.raw_addr(), rx_addr);
        assert_eq!(&rx.as_slice()[..n], b"unix-ipc-zero-copy-msg");

        rx.write_bytes(b"unix-ipc-reply-ok").unwrap();
        let rx = server_stream
            .write_all_owned(&mut ring, rx)
            .expect("server unix write");
        assert_eq!(rx.raw_addr(), rx_addr);

        client_thread.join().unwrap();
    }

    // Automatic cleanup on Drop must remove the socket file.
    assert!(
        !sock_path.exists(),
        "UnixDomainListener::drop must automatically unlink {}",
        sock_path.display()
    );
}

// =============================================================================
// 2. std::fs Tests (Zero-Copy CompletionRing File I/O & BufferedLineScanner)
// =============================================================================

#[test]
fn fs_zero_copy_write_and_read_file_owned_via_completion_ring() {
    let path = tmp_path("small_file", "bin");
    let mut ring = CompletionRing::new(16).expect("fs ring");

    let payload = b"Noesis zero-copy CompletionRing file I/O payload!\nLine 2.";
    let tx = OwnedBuf::from_bytes(payload);
    let tx_addr = tx.raw_addr();
    let tx_tok = tx.token_id();

    let returned = write_file_owned(&mut ring, &path, tx).expect("write_file_owned");
    assert_eq!(
        returned.raw_addr(),
        tx_addr,
        "write_file_owned preserves raw_addr"
    );
    assert_eq!(
        returned.token_id(),
        tx_tok,
        "write_file_owned preserves token_id"
    );
    assert_eq!(returned.as_slice(), payload);

    let read_back = read_file_owned(&mut ring, &path).expect("read_file_owned");
    assert_eq!(read_back.as_slice(), payload);

    // Empty file roundtrip.
    let empty_tx = OwnedBuf::new(0);
    let empty_ret = write_file_owned(&mut ring, &path, empty_tx).expect("write empty file");
    assert!(empty_ret.is_empty());
    let empty_read = read_file_owned(&mut ring, &path).expect("read empty file");
    assert!(empty_read.is_empty());

    let _ = fs::remove_file(&path);
}

#[test]
fn fs_multi_chunk_large_file_over_64kib_completion_ring() {
    let path = tmp_path("large_file_196k", "bin");
    let mut ring = CompletionRing::new(32).expect("fs ring");

    // 196 KiB deterministic pattern (> 3x 64 KiB).
    let total_len: usize = 196 * 1024 + 317;
    let expected: Vec<u8> = (0..total_len)
        .map(|i: usize| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8)
        .collect();

    // 1. Whole-file write_file_owned + read_file_owned over >64 KiB file.
    let buf = OwnedBuf::from_bytes(&expected);
    let orig_addr = buf.raw_addr();
    let returned = write_file_owned(&mut ring, &path, buf).expect("write >64KiB owned");
    assert_eq!(returned.raw_addr(), orig_addr);

    let loaded = read_file_owned(&mut ring, &path).expect("read >64KiB owned");
    assert_eq!(loaded.len(), expected.len());
    assert_eq!(loaded.as_slice(), expected.as_slice());

    // 2. Explicit multi-chunk FileRingWriter (32 KiB chunks) + FileRingReader (24 KiB chunks).
    let chunked_path = tmp_path("chunked_196k", "bin");
    let mut writer =
        FileRingWriter::with_chunk_size(&chunked_path, 32 * 1024).expect("FileRingWriter");
    let written = writer
        .write_all_chunked(&mut ring, &expected)
        .expect("write_all_chunked");
    writer.fsync().expect("fsync");
    assert_eq!(written, expected.len());
    assert_eq!(writer.bytes_written(), expected.len() as u64);
    assert!(
        writer.chunks_written() >= 7,
        "196 KiB+ in 32 KiB chunks must span >= 7 ring ops, got {}",
        writer.chunks_written()
    );
    drop(writer);

    let mut reader =
        FileRingReader::with_chunk_size(&chunked_path, 24 * 1024).expect("FileRingReader");
    let read_buf = reader.read_all_owned(&mut ring).expect("read_all_owned");
    assert!(reader.is_eof());
    assert_eq!(reader.bytes_read(), expected.len() as u64);
    assert!(
        reader.chunks_read() >= 9,
        "196 KiB+ in 24 KiB chunks must span >= 9 ring ops, got {}",
        reader.chunks_read()
    );
    assert_eq!(read_buf.as_slice(), expected.as_slice());

    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&chunked_path);
}

#[test]
fn fs_buffered_line_scanner_lf_crlf_and_no_trailing_newline() {
    let input = b"alpha\nbeta\r\n\ngamma\r\ndelta-no-eol";
    let mut scanner = BufferedLineScanner::new(Cursor::new(input.as_slice()), 64);
    let base = scanner.buffer_raw_addr();
    let end = base + scanner.buffer_capacity();

    let mut collected = Vec::new();
    while let Some(line) = scanner.next_line().expect("next_line") {
        // Verify zero-copy provenance directly inside the reusable OwnedBuf.
        if !line.is_empty() {
            let ptr = line.as_ptr() as usize;
            assert!(
                ptr >= base && ptr < end,
                "yielded slice {ptr:#x} must borrow inside OwnedBuf [{base:#x}, {end:#x})"
            );
        }
        collected.push(std::str::from_utf8(line).unwrap().to_string());
    }
    assert_eq!(
        collected,
        vec!["alpha", "beta", "", "gamma", "delta-no-eol"]
    );
    assert_eq!(scanner.spill_count(), 0);
    assert_eq!(scanner.lines_yielded(), 5);

    // Empty file yields None immediately.
    let mut empty = BufferedLineScanner::new(Cursor::new(&[][..]), 32);
    assert_eq!(empty.next_line().unwrap(), None);
    assert_eq!(empty.lines_yielded(), 0);

    // Custom delimiter scanning (`b','`).
    let mut csv = BufferedLineScanner::new(Cursor::new(&b"one,two,,four"[..]), 16);
    let mut fields = Vec::new();
    while let Some(tok) = csv.next_delimited(b',').unwrap() {
        fields.push(std::str::from_utf8(tok).unwrap().to_string());
    }
    assert_eq!(fields, vec!["one", "two", "", "four"]);
}

#[test]
fn fs_buffered_line_scanner_partial_reads_boundary_splits_and_ring_source() {
    // Tiny 8-byte buffer + 2-byte trickle reads forces:
    // - lines crossing buffer boundaries (`"second"`),
    // - `\r\n` split right across a read boundary AND an overflow boundary (`"1234567\r\n"`),
    // - an oversized line exceeding the 8-byte fixed buffer (`"oversized-line-past-8-bytes"`).
    let data = b"first\nsecond\r\n1234567\r\noversized-line-past-8-bytes\r\ntail";
    let mut scanner = BufferedLineScanner::new(TrickleReader::new(data, 2), 8);

    let mut lines = Vec::new();
    while let Some(line) = scanner.next_line_str().expect("next_line_str") {
        lines.push(line.to_string());
    }
    assert_eq!(
        lines,
        vec![
            "first",
            "second",
            "1234567",
            "oversized-line-past-8-bytes",
            "tail"
        ]
    );
    assert!(
        scanner.spill_count() >= 1,
        "oversized line must trigger overflow spill cleanly"
    );

    // Verify max_line_len protection rejects excessively long lines.
    let mut capped = BufferedLineScanner::new(Cursor::new(&b"this-line-is-way-too-long\n"[..]), 8)
        .with_max_line_len(12);
    let err = capped.next_line().expect_err("must enforce max_line_len");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // Verify RingFileRead streaming through CompletionRing into BufferedLineScanner.
    let path = tmp_path("ring_scan", "txt");
    let mut ring = CompletionRing::new(16).expect("ring");
    let content = b"ring-line-1\r\nring-line-2\nring-line-3";
    let _ = write_file_owned(&mut ring, &path, OwnedBuf::from_bytes(content)).unwrap();

    let mut fr = FileRingReader::with_chunk_size(&path, 10).expect("open ring reader");
    let mut ring_scanner = BufferedLineScanner::new(RingFileRead::new(&mut fr, &mut ring), 16);
    let mut ring_lines = Vec::new();
    while let Some(line) = ring_scanner.next_line_str().unwrap() {
        ring_lines.push(line.to_string());
    }
    assert_eq!(
        ring_lines,
        vec!["ring-line-1", "ring-line-2", "ring-line-3"]
    );
    let _ = fs::remove_file(&path);
}

// =============================================================================
// 3. std::http Zero-Copy Parser, Chunked Decoder, JSON Tape & Response Writer
// =============================================================================

#[test]
fn http_zero_copy_get_parser_headers_and_query_params() {
    let raw = b"GET /api/v1/search?q=noesis%20lang&limit=25&verbose HTTP/1.1\r\n\
                Host: localhost:8080\r\n\
                X-Custom-Trace:   trace-9981  \r\n\
                Accept: application/json\r\n\
                Connection: keep-alive\r\n\r\n";
    let buf = OwnedBuf::from_bytes(raw);
    let base = buf.raw_addr();
    let end = base + buf.len();

    let parsed = parse_request_owned(&buf, HttpLimits::default()).expect("parse GET");
    assert_eq!(parsed.consumed, raw.len());
    let req = &parsed.request;

    assert_eq!(req.method(), HttpMethod::Get);
    assert_eq!(req.version(), HttpVersion::Http11);
    assert_eq!(req.path(), "/api/v1/search");
    assert_eq!(req.query(), Some("q=noesis%20lang&limit=25&verbose"));
    assert!(req.keep_alive());
    assert!(req.is_body_zero_copy());
    assert!(req.body().is_empty());

    // Zero-copy pointer provenance proof: every parsed slice lives inside `buf`.
    let path_ptr = req.path().as_ptr() as usize;
    assert!(path_ptr >= base && path_ptr < end);
    let host_val = req.header("HOST").expect("case-insensitive Host lookup");
    assert_eq!(host_val, "localhost:8080");
    let host_ptr = host_val.as_ptr() as usize;
    assert!(host_ptr >= base && host_ptr < end);
    assert_eq!(req.header("x-custom-trace"), Some("trace-9981"));
    assert_eq!(req.header("Missing-Header"), None);

    // Zero-copy query parameters + percent decoding.
    assert_eq!(req.query_param("limit"), Some("25"));
    assert_eq!(req.query_param("verbose"), Some(""));
    assert_eq!(
        percent_decode(req.query_param("q").unwrap(), false).unwrap(),
        "noesis lang"
    );
}

#[test]
fn http_post_json_body_validation_and_zero_unsafe_tape() {
    // Payload > 64 bytes with escaped quotes and backslashes to exercise the 64-byte
    // branchless SIMD-style block scanner AND the scalar tail in `scan_json_structural_tape`.
    let json_body = r#"{"service":"noesis-std","escaped":"quote:\" and slash:\\ ok","nums":[1,2,3,42],"nested":{"ok":true}}"#;
    assert!(json_body.len() > 64);

    let raw = format!(
        "POST /v1/events HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
        json_body.len(),
        json_body
    );
    let buf = OwnedBuf::from_bytes(raw.as_bytes());
    let base = buf.raw_addr();
    let end = base + buf.len();

    let parsed = parse_request_owned(&buf, HttpLimits::default()).expect("parse POST JSON");
    let req = &parsed.request;
    assert_eq!(req.method(), HttpMethod::Post);
    assert!(req.is_json_content_type());
    assert!(req.is_body_zero_copy());
    let body_ptr = req.body().as_ptr() as usize;
    assert!(body_ptr >= base && body_ptr < end);

    let (val, tape) = req
        .validate_json_body()
        .expect("valid RFC 8259 JSON must pass");
    assert!(!tape.unclosed_string);
    assert_eq!(tape.bytes_scanned, json_body.len());
    // Out-of-string structural tokens:
    // `{` `:` `,` `:` `,` `:` `[` `,` `,` `,` `]` `,` `:` `{` `:` `}` `}` = 17
    assert_eq!(tape.structural_offsets.len(), 17);
    assert_eq!(
        val.get("service").and_then(JsonValue::as_str),
        Some("noesis-std")
    );
    assert_eq!(
        val.get("escaped").and_then(JsonValue::as_str),
        Some("quote:\" and slash:\\ ok")
    );

    // Unclosed string detected directly by zero-unsafe structural tape scanner.
    let bad_tape = scan_json_structural_tape(br#"{"unterminated":"hello\"#);
    assert!(bad_tape.unclosed_string);

    // Malformed JSON rejected with InvalidJsonBody (400).
    let bad_raw = b"POST /v1/events HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n{\"bad\": [1,2,]}";
    let bad_parsed = parse_request(bad_raw, HttpLimits::default()).unwrap();
    let err = bad_parsed
        .request
        .validate_json_body()
        .expect_err("trailing comma JSON must be rejected");
    assert_eq!(err.status_code(), 400);
}

#[test]
fn http_methods_put_delete_head_and_keep_alive_semantics() {
    let put_raw =
        b"PUT /items/7 HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: 3\r\n\r\nabc";
    let put = parse_request(put_raw, HttpLimits::default()).unwrap();
    assert_eq!(put.request.method(), HttpMethod::Put);
    assert!(!put.request.keep_alive());
    assert_eq!(put.request.body(), b"abc");

    let del_raw = b"DELETE /items/7 HTTP/1.1\r\nHost: local\r\n\r\n";
    let del = parse_request(del_raw, HttpLimits::default()).unwrap();
    assert_eq!(del.request.method(), HttpMethod::Delete);
    assert!(del.request.keep_alive());

    let head_raw = b"HEAD /health HTTP/1.0\r\n\r\n";
    let head = parse_request(head_raw, HttpLimits::default()).unwrap();
    assert_eq!(head.request.method(), HttpMethod::Head);
    assert_eq!(head.request.version(), HttpVersion::Http10);
    assert!(!head.request.keep_alive());

    let http10_ka = b"GET /ping HTTP/1.0\r\nConnection: keep-alive\r\n\r\n";
    let ka = parse_request(http10_ka, HttpLimits::default()).unwrap();
    assert!(ka.request.keep_alive());
}

#[test]
fn http_chunked_transfer_encoding_and_in_place_decoder() {
    let raw = b"POST /upload HTTP/1.1\r\n\
                Host: localhost\r\n\
                Transfer-Encoding: chunked\r\n\r\n\
                5;ext=1\r\nhello\r\n\
                7\r\n, world\r\n\
                0\r\n\
                X-Checksum: deadbeef\r\n\r\n\
                GET /next HTTP/1.1\r\nHost: localhost\r\n\r\n";

    let parsed = parse_request(raw, HttpLimits::default()).expect("parse chunked");
    assert!(parsed.request.is_chunked());
    assert_eq!(parsed.request.body(), b"hello, world");

    // Verify exact `consumed` boundary lands directly on the pipelined next request.
    let next = parse_request(&raw[parsed.consumed..], HttpLimits::default())
        .expect("parse pipelined request after chunked");
    assert_eq!(next.request.method(), HttpMethod::Get);
    assert_eq!(next.request.path(), "/next");

    // Zero-allocation in-place chunked decoding inside an OwnedBuf.
    let mut wire = OwnedBuf::from_bytes(b"4\r\nNoes\r\n2\r\nis\r\n0\r\n\r\n");
    let wire_addr = wire.raw_addr();
    let (decoded_len, consumed) =
        decode_chunked_in_place(wire.as_mut_slice(), 1024).expect("in-place chunked decode");
    assert_eq!(wire.raw_addr(), wire_addr);
    assert_eq!(consumed, wire.len());
    assert_eq!(&wire.as_slice()[..decoded_len], b"Noesis");
}

#[test]
fn http_keep_alive_pipelining_multiple_requests_in_single_owned_buf() {
    let pipeline = concat!(
        "GET /one?k=1 HTTP/1.1\r\nHost: local\r\n\r\n",
        "POST /two HTTP/1.1\r\nHost: local\r\nContent-Length: 9\r\n\r\n{\"n\":123}",
        "DELETE /three HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n"
    );
    let buf = OwnedBuf::from_bytes(pipeline.as_bytes());
    let mut offset = 0usize;

    let r1 = parse_request(&buf.as_slice()[offset..], HttpLimits::default()).unwrap();
    assert_eq!(r1.request.method(), HttpMethod::Get);
    assert_eq!(r1.request.path(), "/one");
    assert_eq!(r1.request.query_param("k"), Some("1"));
    assert!(r1.request.keep_alive());
    offset += r1.consumed;

    let r2 = parse_request(&buf.as_slice()[offset..], HttpLimits::default()).unwrap();
    assert_eq!(r2.request.method(), HttpMethod::Post);
    assert_eq!(r2.request.path(), "/two");
    assert_eq!(
        r2.request
            .json()
            .unwrap()
            .get("n")
            .and_then(JsonValue::as_i64),
        Some(123)
    );
    assert!(r2.request.keep_alive());
    offset += r2.consumed;

    let r3 = parse_request(&buf.as_slice()[offset..], HttpLimits::default()).unwrap();
    assert_eq!(r3.request.method(), HttpMethod::Delete);
    assert_eq!(r3.request.path(), "/three");
    assert!(!r3.request.keep_alive());
    offset += r3.consumed;

    assert_eq!(offset, buf.len());
}

#[test]
fn http_malformed_request_rejection_400_413_431() {
    let limits = HttpLimits {
        max_header_bytes: 256,
        max_headers: 4,
        max_body_bytes: 32,
    };

    // 400 Bad Request cases (RFC 9110 / 9112 smuggling & syntax protection).
    let bad_400_cases: &[(&str, &[u8])] = &[
        ("missing Host on HTTP/1.1", b"GET / HTTP/1.1\r\n\r\n"),
        (
            "duplicate Host",
            b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
        ),
        (
            "whitespace before header colon",
            b"GET / HTTP/1.1\r\nHost : a\r\n\r\n",
        ),
        (
            "both Transfer-Encoding and Content-Length",
            b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n0\r\n\r\n",
        ),
        (
            "conflicting duplicate Content-Length",
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc",
        ),
        ("invalid HTTP version", b"GET / HTTP/9.9\r\nHost: a\r\n\r\n"),
        ("invalid method", b"BREW / HTTP/1.1\r\nHost: a\r\n\r\n"),
        ("non-origin target", b"GET http://evil HTTP/1.1\r\nHost: a\r\n\r\n"),
        (
            "non-numeric Content-Length",
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: abc\r\n\r\n",
        ),
    ];
    for (name, raw) in bad_400_cases {
        let err = parse_request(raw, limits)
            .expect_err(&format!("case `{name}` must be rejected with 400"));
        assert_eq!(err.status_code(), 400, "case `{name}` got {err:?}");
    }

    // 413 Payload Too Large (Content-Length & chunked).
    let big_cl = b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 100\r\n\r\n";
    let err_413 = parse_request(big_cl, limits).expect_err("must reject 413");
    assert_eq!(err_413.status_code(), 413);
    assert!(matches!(
        err_413,
        HttpParseError::PayloadTooLarge {
            size: 100,
            limit: 32
        }
    ));

    let big_chunked = format!(
        "POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n21\r\n{}\r\n0\r\n\r\n",
        "x".repeat(33)
    );
    let err_413_chunk =
        parse_request(big_chunked.as_bytes(), limits).expect_err("chunked > limit must be 413");
    assert_eq!(err_413_chunk.status_code(), 413);

    // 431 Request Header Fields Too Large (byte limit & header count limit).
    let huge_hdr = format!(
        "GET / HTTP/1.1\r\nHost: a\r\nX-Pad: {}\r\n\r\n",
        "A".repeat(300)
    );
    let err_431_bytes =
        parse_request(huge_hdr.as_bytes(), limits).expect_err("oversized headers must be 431");
    assert_eq!(err_431_bytes.status_code(), 431);

    let too_many_hdrs = b"GET / HTTP/1.1\r\nHost: a\r\nH1: 1\r\nH2: 2\r\nH3: 3\r\nH4: 4\r\n\r\n";
    let err_431_count =
        parse_request(too_many_hdrs, limits).expect_err("excessive header count must be 431");
    assert_eq!(err_431_count.status_code(), 431);

    // Incomplete input returns Incomplete cleanly.
    assert_eq!(
        parse_request(b"GET / HTTP/1.1\r\nHost: a\r\n", limits).unwrap_err(),
        HttpParseError::Incomplete
    );
}

#[test]
fn http_zero_copy_response_writer_into_owned_buf() {
    let mut buf = OwnedBuf::new(1024);
    let orig_addr = buf.raw_addr();
    let orig_tok = buf.token_id();

    let payload = JsonValue::object([
        ("status", JsonValue::from("ok")),
        ("count", JsonValue::from(7i64)),
    ]);
    let resp =
        HttpResponse::json_value(HttpStatus::CREATED, &payload).with_header("X-Engine", "noesis");
    let n = write_response_into_buf(&resp, true, false, &mut buf).expect("write response");
    assert_eq!(buf.raw_addr(), orig_addr);
    assert_eq!(buf.token_id(), orig_tok);
    assert_eq!(buf.len(), n);

    let parsed = parse_response(buf.as_slice(), false, HttpLimits::default()).expect("parse resp");
    assert_eq!(parsed.consumed, n);
    assert_eq!(parsed.response.status, 201);
    assert_eq!(parsed.response.reason, "Created");
    assert_eq!(parsed.response.header("x-engine"), Some("noesis"));
    assert!(parsed.response.keep_alive());
    assert_eq!(
        parse_json(std::str::from_utf8(parsed.response.body()).unwrap()).unwrap(),
        payload
    );

    // HEAD response preserves Content-Length while omitting body bytes, reusing same OwnedBuf.
    let head_n = write_response_into_buf(&resp, false, true, &mut buf).expect("write HEAD");
    assert_eq!(buf.raw_addr(), orig_addr);
    let parsed_head = parse_response(buf.as_slice(), true, HttpLimits::default()).unwrap();
    assert_eq!(parsed_head.consumed, head_n);
    assert_eq!(
        parsed_head.response.header("content-length"),
        Some(resp.body.len().to_string().as_str())
    );
    assert!(parsed_head.response.body().is_empty());
    assert!(!parsed_head.response.keep_alive());

    // Direct streaming HttpResponseWriter into the same OwnedBuf.
    let mut w = HttpResponseWriter::new(&mut buf);
    w.write_status(HttpStatus::OK)
        .unwrap()
        .write_header("Content-Type", "text/plain")
        .unwrap()
        .write_content_length(4)
        .unwrap()
        .finish_with_body(b"pong")
        .unwrap();
    assert_eq!(buf.raw_addr(), orig_addr);
    assert!(buf.as_slice().ends_with(b"\r\n\r\npong"));
}

// =============================================================================
// 4. Live Loopback HttpServer + HttpClient End-to-End Tests
// =============================================================================

fn build_test_router() -> HttpRouter {
    HttpRouter::new()
        .get("/health", |_req| {
            HttpResponse::json_value(
                HttpStatus::OK,
                &JsonValue::object([("ok", JsonValue::from(true))]),
            )
        })
        .get("/greet", |req| {
            let who = req.query_param("name").unwrap_or("world");
            let val = JsonValue::object([
                ("greeting", JsonValue::from(format!("hello, {who}"))),
                (
                    "trace",
                    JsonValue::from(req.header("x-trace-id").unwrap_or("none")),
                ),
            ]);
            HttpResponse::json_value(HttpStatus::OK, &val)
        })
        .post("/echo-json", |req| {
            let (val, tape) = match req.validate_json_body() {
                Ok(v) => v,
                Err(e) => return HttpResponse::bad_request(&e.to_string()),
            };
            let reply = JsonValue::object([
                ("echo", val),
                (
                    "structural_tokens",
                    JsonValue::from(tape.structural_offsets.len()),
                ),
            ]);
            HttpResponse::json_value(HttpStatus::OK, &reply)
        })
        .put("/kv", |req| {
            let val = req.json().unwrap_or(JsonValue::Null);
            HttpResponse::json_value(HttpStatus::CREATED, &JsonValue::object([("stored", val)]))
        })
        .delete("/kv", |_req| HttpResponse::new(HttpStatus::NO_CONTENT))
}

#[test]
fn http_live_loopback_server_concurrent_get_post_json_routes() {
    let server = HttpServer::bind_loopback(0, build_test_router()).expect("bind HttpServer");
    let port = server.port();
    let mut handle = server.start().expect("start HttpServer");

    let mut threads = Vec::new();
    for worker_id in 0..8usize {
        threads.push(thread::spawn(move || {
            let mut client = HttpClient::connect_loopback(port).expect("connect client");

            let r1 = client
                .request(
                    HttpMethod::Get,
                    &format!("/greet?name=worker{worker_id}"),
                    &[("X-Trace-Id", &format!("t-{worker_id}"))],
                    b"",
                )
                .expect("GET /greet");
            assert_eq!(r1.status, 200);
            let j1 = r1.json().expect("parse GET json");
            assert_eq!(
                j1.get("greeting").and_then(JsonValue::as_str),
                Some(format!("hello, worker{worker_id}").as_str())
            );
            assert_eq!(
                j1.get("trace").and_then(JsonValue::as_str),
                Some(format!("t-{worker_id}").as_str())
            );

            let body = format!(r#"{{"worker":{worker_id},"items":[10,20,30]}}"#);
            let r2 = client
                .post_json("/echo-json", &body)
                .expect("POST /echo-json");
            assert_eq!(r2.status, 200);
            let j2 = r2.json().expect("parse POST json");
            assert_eq!(
                j2.get("echo")
                    .and_then(|v| v.get("worker"))
                    .and_then(JsonValue::as_usize),
                Some(worker_id)
            );
            assert!(
                j2.get("structural_tokens")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0)
                    >= 7
            );

            let r3 = client.put_json("/kv", r#"{"k":"v"}"#).expect("PUT /kv");
            assert_eq!(r3.status, 201);

            let r4 = client.delete("/kv").expect("DELETE /kv");
            assert_eq!(r4.status, 204);
            assert!(r4.body.is_empty());

            let r5 = client.head("/health").expect("HEAD /health");
            assert_eq!(r5.status, 200);
            assert!(r5.body.is_empty());
            assert!(
                r5.header("content-length")
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
                    > 0
            );
        }));
    }

    for t in threads {
        t.join().expect("worker thread must succeed");
    }
    assert_eq!(handle.requests_served(), 40);

    handle.shutdown();
    assert_eq!(handle.active_connections(), 0);
}

#[test]
fn http_live_loopback_keep_alive_connection_reuse_and_pipelining() {
    let server = HttpServer::bind_loopback(0, build_test_router()).expect("bind HttpServer");
    let port = server.port();
    let mut handle = server.start().expect("start HttpServer");

    // 1. Sequential keep-alive reuse over ONE single TCP connection.
    let mut client = HttpClient::connect_loopback(port).expect("connect");
    for i in 0..10u64 {
        let resp = if i % 2 == 0 {
            client.get("/health").expect("keep-alive GET")
        } else {
            client
                .post_json("/echo-json", &format!(r#"{{"seq":{i}}}"#))
                .expect("keep-alive POST")
        };
        assert_eq!(resp.status, 200);
        assert!(resp.keep_alive);
    }
    assert_eq!(
        client.connection_count(),
        1,
        "all 10 requests must reuse a single TCP connection"
    );
    assert_eq!(client.requests_on_current_conn(), 10);
    assert_eq!(handle.connections_accepted(), 1);
    assert_eq!(handle.requests_served(), 10);

    // 2. Raw HTTP/1.1 pipelined burst (2 requests in 1 write) over a single AsyncTcpStream.
    let mut ring = CompletionRing::new(16).expect("pipeline ring");
    let raw_stream = AsyncTcpStream::connect_loopback(port).expect("connect raw");
    let burst = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n\
                  GET /greet?name=pipelined HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let _ = raw_stream
        .write_all_owned(&mut ring, OwnedBuf::from_bytes(burst))
        .unwrap();

    let mut all_bytes = Vec::new();
    let mut rx = OwnedBuf::new(4096);
    loop {
        let (returned, n) = raw_stream.read_owned(&mut ring, rx).unwrap();
        rx = returned;
        if n == 0 {
            break;
        }
        all_bytes.extend_from_slice(&rx.as_slice()[..n]);
    }
    let p1 = parse_response(&all_bytes, false, HttpLimits::default()).expect("1st pipelined resp");
    assert_eq!(p1.response.status, 200);
    let p2 = parse_response(&all_bytes[p1.consumed..], false, HttpLimits::default())
        .expect("2nd pipelined resp");
    assert_eq!(p2.response.status, 200);
    assert!(std::str::from_utf8(p2.response.body())
        .unwrap()
        .contains("hello, pipelined"));

    // Graceful shutdown must complete promptly even with `client`'s keep-alive socket still open!
    let t0 = MonotonicInstant::now();
    handle.shutdown();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "graceful shutdown should wake idle keep-alive workers immediately"
    );
}

#[test]
fn http_live_loopback_404_405_invalid_json_chunked_and_limit_errors() {
    let cfg = HttpServerConfig {
        limits: HttpLimits {
            max_header_bytes: 512,
            max_headers: 16,
            max_body_bytes: 128,
        },
        validate_json_bodies: true,
        initial_buf_size: 4096,
    };
    let server = HttpServer::with_config(0, build_test_router(), cfg).expect("bind server");
    let port = server.port();
    let mut handle = server.start().expect("start server");

    let mut client = HttpClient::connect_loopback(port).expect("connect");

    // 404 Not Found
    let r404 = client.get("/does-not-exist").expect("GET 404");
    assert_eq!(r404.status, 404);
    assert_eq!(
        r404.json()
            .unwrap()
            .get("error")
            .and_then(JsonValue::as_str),
        Some("not_found")
    );

    // 405 Method Not Allowed (POST to GET-only /health)
    let r405 = client.post_json("/health", "{}").expect("POST /health");
    assert_eq!(r405.status, 405);

    // Automatic JSON validation rejects malformed `application/json` with 400 Bad Request
    let r_bad_json = client
        .post_json("/echo-json", r#"{"broken": [1, 2"#)
        .expect("POST invalid JSON");
    assert_eq!(r_bad_json.status, 400);

    // Chunked POST accepted & decoded on live server
    let chunked_req = b"POST /echo-json HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{\"chunk\":\r\n5\r\ntrue}\r\n0\r\n\r\n";
    let r_chunk = client.send_raw(chunked_req).expect("chunked POST");
    assert_eq!(r_chunk.status, 200);
    assert_eq!(
        r_chunk
            .json()
            .unwrap()
            .get("echo")
            .and_then(|v| v.get("chunk"))
            .and_then(JsonValue::as_bool),
        Some(true)
    );

    // 413 Payload Too Large over live socket
    let mut c413 = HttpClient::connect_loopback(port).unwrap();
    let big_body = "x".repeat(256);
    let r413 = c413
        .request(HttpMethod::Post, "/echo-json", &[], big_body.as_bytes())
        .expect("413 response");
    assert_eq!(r413.status, 413);

    // 431 Header Fields Too Large over live socket
    let mut c431 = HttpClient::connect_loopback(port).unwrap();
    let huge_hdr = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: {}\r\n\r\n",
        "H".repeat(600)
    );
    let r431 = c431.send_raw(huge_hdr.as_bytes()).expect("431 response");
    assert_eq!(r431.status, 431);

    // 400 Bad Request (missing Host) over live socket
    let mut c400 = HttpClient::connect_loopback(port).unwrap();
    let r400 = c400
        .send_raw(b"GET /health HTTP/1.1\r\n\r\n")
        .expect("400 response");
    assert_eq!(r400.status, 400);

    handle.shutdown();
}

// =============================================================================
// 5. std::time & std::log Tests
// =============================================================================

#[test]
fn time_monotonic_instant_advances_and_duration_ops() {
    let t0 = MonotonicInstant::now();
    thread::sleep(Duration::from_millis(5));
    let t1 = MonotonicInstant::now();
    assert!(t1 >= t0);
    let delta = t1
        .checked_duration_since(t0)
        .expect("t1 must not precede t0");
    assert!(delta >= Duration::from_millis(3));
    assert_eq!(t0.checked_duration_since(t1), None);
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
    assert_eq!(t0.add_ms(10).as_nanos(), t0.as_nanos() + 10_000_000);
}

#[test]
fn time_utc_timestamp_hinnant_iso8601_epoch_and_leap_years() {
    // Known Unix epoch & Gregorian leap-year dates verified against exact Unix timestamps.
    assert_eq!(
        UtcTimestamp::from_unix_secs(0).to_iso8601(),
        "1970-01-01T00:00:00Z"
    );
    assert_eq!(
        UtcTimestamp::from_unix_secs(951_782_400).to_iso8601(),
        "2000-02-29T00:00:00Z"
    );
    assert_eq!(
        UtcTimestamp::from_unix_secs(1_709_164_800).to_iso8601(),
        "2024-02-29T00:00:00Z"
    );
    assert_eq!(
        UtcTimestamp::from_unix_secs(1_798_588_800).to_iso8601(),
        "2026-12-30T00:00:00Z"
    );

    // Subsecond millisecond and nanosecond formatting + full time-of-day.
    let ts_ms = UtcTimestamp::from_ymd_hms(2024, 2, 29, 23, 59, 59, 500_000_000).unwrap();
    assert_eq!(ts_ms.to_iso8601(), "2024-02-29T23:59:59.500Z");

    let ts_ns = UtcTimestamp::from_ymd_hms(2026, 12, 30, 14, 4, 9, 123_456_789).unwrap();
    assert_eq!(ts_ns.to_iso8601(), "2026-12-30T14:04:09.123456789Z");

    // Pre-epoch timestamp (1969-12-31T23:59:59Z) and Gregorian century leap-year rules.
    assert_eq!(
        UtcTimestamp::from_unix_secs(-1).to_iso8601(),
        "1969-12-31T23:59:59Z"
    );
    assert!(!is_leap_year(1900));
    assert!(is_leap_year(2000));
    assert!(is_leap_year(2024));
    assert!(!is_leap_year(2100));
    assert!(UtcTimestamp::from_ymd_hms(1900, 2, 29, 0, 0, 0, 0).is_none());
    assert!(UtcTimestamp::from_ymd_hms(2100, 2, 29, 0, 0, 0, 0).is_none());
    assert!(UtcTimestamp::from_ymd_hms(2000, 2, 29, 0, 0, 0, 0).is_some());

    // Exhaustive Hinnant roundtrip across 200+ years (every day from 1900-01-01 to 2100-12-31).
    let start_day = days_from_civil(1900, 1, 1);
    let end_day = days_from_civil(2100, 12, 31);
    for d in start_day..=end_day {
        let (y, m, day) = civil_from_days(d);
        assert_eq!(days_from_civil(y, m, day), d);
    }

    // Current system clock produces a plausible modern UTC timestamp.
    let now = UtcTimestamp::now();
    assert!(now.to_civil().year >= 2024);
}

#[test]
fn log_structured_json_rfc8259_valid_and_atomic_level_filtering() {
    let logger = StructuredLogger::json(LogLevel::Info, 16);
    assert_eq!(logger.level(), LogLevel::Info);

    // Trace & Debug filtered out atomically.
    assert!(!logger.trace("net", "trace hidden", &[]));
    assert!(!logger.debug("net", "debug hidden", &[]));

    // Info / Warn / Error emitted with rich structured fields including JSON escape edge cases.
    let fixed_ts = UtcTimestamp::from_ymd_hms(2026, 12, 30, 14, 4, 9, 0).unwrap();
    assert!(logger.log_at(
        fixed_ts,
        LogLevel::Info,
        "http.server",
        "accepted \"request\"\nwith\\slash\t\x01ctrl",
        &[
            LogField::str("method", "POST"),
            LogField::int("delta", -42),
            LogField::uint("bytes", 65536),
            LogField::float("latency_ms", 1.25),
            LogField::float("nan_guard", f64::NAN),
            LogField::bool("keep_alive", true),
            LogField::new("opt", LogValue::Null),
        ],
    ));

    // Dynamically raise level to Warn -> Info is now filtered out, Error passes.
    logger.set_level(LogLevel::Warn);
    assert_eq!(logger.level(), LogLevel::Warn);
    assert!(!logger.info("http", "now filtered", &[]));
    assert!(logger.warn("http", "slow response", &[LogField::uint("ms", 420)]));
    assert!(logger.error("http", "socket reset", &[LogField::int("errno", 104)]));

    // Off mutes everything.
    logger.set_level(LogLevel::Off);
    assert!(!logger.error("http", "muted", &[]));

    let stats = logger.stats();
    assert_eq!(stats.logged, 3);
    assert_eq!(stats.filtered, 4);
    assert_eq!(stats.buffered, 3);

    let entries = logger.snapshot();
    assert_eq!(entries.len(), 3);

    // Every emitted JSON log line must parse cleanly under strict RFC 8259 JSON!
    for line in &entries {
        let parsed = parse_json(line)
            .unwrap_or_else(|e| panic!("log line is not valid RFC 8259 JSON: {e}\nline={line}"));
        assert!(parsed.get("ts").and_then(JsonValue::as_str).is_some());
        assert!(parsed.get("level").and_then(JsonValue::as_str).is_some());
        assert!(parsed.get("msg").and_then(JsonValue::as_str).is_some());
    }

    let first = parse_json(&entries[0]).unwrap();
    assert_eq!(
        first.get("ts").and_then(JsonValue::as_str),
        Some("2026-12-30T14:04:09Z")
    );
    assert_eq!(first.get("level").and_then(JsonValue::as_str), Some("INFO"));
    assert_eq!(
        first.get("target").and_then(JsonValue::as_str),
        Some("http.server")
    );
    assert_eq!(
        first.get("msg").and_then(JsonValue::as_str),
        Some("accepted \"request\"\nwith\\slash\t\x01ctrl")
    );
    assert_eq!(first.get("delta").and_then(JsonValue::as_i64), Some(-42));
    assert_eq!(first.get("bytes").and_then(JsonValue::as_u64), Some(65536));
    assert_eq!(
        first.get("keep_alive").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert!(first.get("nan_guard").unwrap().is_null());
    assert!(first.get("opt").unwrap().is_null());
}

#[test]
fn log_structured_text_format_bounded_ring_overwrite_and_multithread() {
    // 1. Bounded ring-buffer overwrite semantics + text formatting.
    let logger = StructuredLogger::text(LogLevel::Trace, 8);
    let ts = UtcTimestamp::from_ymd_hms(2026, 12, 30, 12, 0, 0, 0).unwrap();
    for seq in 0..25u64 {
        assert!(logger.log_at(
            ts,
            LogLevel::Info,
            "ring",
            "event",
            &[LogField::uint("seq", seq)],
        ));
    }

    let stats = logger.stats();
    assert_eq!(stats.logged, 25);
    assert_eq!(stats.overwritten, 17);
    assert_eq!(stats.buffered, 8);
    assert_eq!(stats.capacity, 8);

    let lines = logger.drain();
    assert_eq!(lines.len(), 8);
    assert_eq!(logger.stats().buffered, 0);
    for (idx, line) in lines.iter().enumerate() {
        let expected_seq = 17 + idx;
        assert_eq!(
            line,
            &format!("2026-12-30T12:00:00Z INFO [ring] event seq={expected_seq}")
        );
    }

    // 2. Multi-threaded concurrent structured JSON logging into a shared bounded ring.
    let shared = Arc::new(StructuredLogger::json(LogLevel::Debug, 64));
    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let log_c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            for i in 0..50u64 {
                log_c.debug(
                    "mt",
                    "tick",
                    &[LogField::uint("tid", tid), LogField::uint("i", i)],
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let mt_stats = shared.stats();
    assert_eq!(mt_stats.logged, 200);
    assert_eq!(mt_stats.buffered, 64);
    assert_eq!(mt_stats.overwritten, 136);
    for line in shared.snapshot() {
        parse_json(&line).expect("concurrent JSON log entry must be valid RFC 8259");
    }
}

#[test]
fn http_arena_executor_zero_heap_alloc_concurrent_coro_clients() {
    let server = HttpServer::bind_loopback(0, build_test_router()).expect("bind HttpServer");
    let port = server.port();
    let mut handle = server.start().expect("start HttpServer");

    let mut exec = ArenaExecutor::with_ring_entries(16 * 1024, 16, 64).expect("ArenaExecutor");
    let mut slots = Vec::new();
    let mut task_ids = Vec::new();

    for i in 0..4usize {
        let slot = Arc::new(Mutex::new(None));
        let task = ArenaHttpRequestTask::get_loopback(
            port,
            &format!("/greet?name=coro{i}"),
            Arc::clone(&slot),
        )
        .expect("create ArenaHttpRequestTask");
        let id = exec.spawn(task).expect("spawn inside bounded arena");
        slots.push((i, slot));
        task_ids.push(id);
    }

    let stats = exec.run_until_complete().expect("run_until_complete");
    assert_eq!(stats.heap_allocs_per_task, 0);
    assert_eq!(stats.tasks_spawned, 4);
    assert_eq!(stats.tasks_completed, 4);

    for id in task_ids {
        assert_eq!(exec.task_result(id), Some(200));
    }
    for (i, slot) in slots {
        let resp = slot
            .lock()
            .unwrap()
            .take()
            .expect("slot populated")
            .expect("HTTP response ok");
        assert_eq!(resp.status, 200);
        let json = resp.json().expect("valid JSON");
        assert_eq!(
            json.get("greeting").and_then(JsonValue::as_str),
            Some(format!("hello, coro{i}").as_str())
        );
    }

    handle.shutdown();
}
