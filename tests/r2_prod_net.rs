//! Integration & TDD test suite for R2-3 (`noesis::prod_net`):
//! - Dynamic OpenSSL/BoringSSL FFI loader w/ X.509 CA chain, SNI, ALPN & `sec_std::tls13` fallback
//! - Zero-dep RFC 7540 HTTP/2 framing engine, HPACK, flow control, & multiplexed `H2Server`/`H2Client`
//! - Server-Sent Events (`SseEvent`, `SseWriter`, `SseClient`) & RFC 6455 WebSocket (`WsConnection`)
//! - Hardened `ProdHttpServer` with Slowloris header timeout & max-header-bytes protection
//! - Outbound `ProdHttpClient` with keep-alive connection pooling, HTTP proxy, & `SsrfPolicy`
//! - Pure `!N3` `stdlib/prod_http.noe` (WebSocket XOR unmask + HTTP CRLF-CRLF scanner) verified + JIT

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

use noesis::jit::JitModule;
use noesis::nir::lower_n2_module;
use noesis::prod_net::h2::{
    hpack_decode, hpack_encode, FlowControlWindow, H2Client, H2Frame, H2Response, H2Server,
    H2_CLIENT_PREFACE,
};
use noesis::prod_net::http_prod::{
    ProdHttpClient, ProdHttpClientConfig, ProdHttpError, ProdHttpServer, ProdHttpServerConfig,
    ProdResponse, SsrfPolicy,
};
use noesis::prod_net::sse_ws::{
    compute_ws_accept_key, SseClient, SseEvent, WsConnection, WsFrame, WsOpcode,
};
use noesis::prod_net::tls_ffi::{
    decode_alpn_wire, OpenSslContext, TlsConfig, TlsProvider, TlsStream, TlsVerifyMode,
};
use noesis::sec_std::TlsServerIdentity;
use noesis::sys::frontend::n3::{is_n3_source, lower_n3_to_n2};
use noesis::sys::{parse_sys_noe, verify_sys_module};

// =============================================================================
// 1. OpenSSL Dynamic FFI Probe, TlsConfig (SNI/ALPN/X.509) & Fallback Handshake
// =============================================================================

#[test]
fn test_openssl_dynamic_ffi_probe_and_tls_config() {
    let provider = TlsProvider::probe();
    assert!(provider.supports_sni);
    assert!(provider.supports_alpn);

    let cfg = TlsConfig::new("api.example.com");
    assert_eq!(cfg.sni_hostname.as_deref(), Some("api.example.com"));
    assert_eq!(
        cfg.alpn_protocols,
        vec!["h2".to_string(), "http/1.1".to_string()]
    );
    assert_eq!(cfg.verify_mode, TlsVerifyMode::VerifyPeerAndHostname);
    assert!(cfg.use_system_ca_roots);

    // RFC 7301 ALPN wire encoding: length-prefixed protocol tokens.
    let wire = cfg.encode_alpn_wire().expect("encode ALPN wire");
    assert_eq!(wire, b"\x02h2\x08http/1.1");
    let decoded = decode_alpn_wire(&wire).expect("decode ALPN wire");
    assert_eq!(decoded, vec!["h2".to_string(), "http/1.1".to_string()]);

    // If system OpenSSL/BoringSSL is present on this host, exercise live SSL_CTX_new,
    // SSL_CTX_set_default_verify_paths, SSL_CTX_set_verify, SSL_CTX_set_alpn_protos,
    // SSL_set_tlsext_host_name, and X509_VERIFY_PARAM_set1_host!
    if provider.openssl_available {
        assert!(provider.supports_x509_ca_verify);
        let report =
            OpenSslContext::probe_client_setup(&cfg).expect("live OpenSSL client context setup");
        assert!(report.default_ca_paths_loaded);
        assert!(report.alpn_configured);
        assert!(report.sni_configured);
        assert!(report.hostname_verify_configured);
        assert_eq!(report.verify_mode, TlsVerifyMode::VerifyPeerAndHostname);
    }

    // Live loopback handshake over the zero-dep `sec_std::tls13` fallback path.
    let identity = TlsServerIdentity::generate("localhost").expect("generate Ed25519 identity");
    let server_pub = identity.public_key();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind TLS loopback");
    let addr = listener.local_addr().unwrap();

    let server_handle = thread::spawn(move || {
        let (sock, _) = listener.accept().expect("accept TLS client");
        let mut tls = TlsStream::accept_server_ed25519(sock, &identity)
            .expect("server TLS 1.3 fallback handshake");
        let mut buf = [0u8; 64];
        let n = tls.read(&mut buf).expect("server TLS read");
        assert_eq!(&buf[..n], b"ping-over-prod-tls");
        tls.write_all(b"pong-over-prod-tls")
            .expect("server TLS write");
        tls.flush().expect("server TLS flush");
    });

    let client_sock = TcpStream::connect(addr).expect("connect TLS loopback");
    let client_cfg = TlsConfig::new("localhost")
        .with_pinned_ed25519_key(server_pub)
        .with_pure_rust_fallback(true);
    let mut client_tls =
        TlsStream::connect_client(client_sock, &client_cfg).expect("client TLS fallback handshake");
    assert_eq!(client_tls.backend(), "sec_std::tls13");
    client_tls
        .write_all(b"ping-over-prod-tls")
        .expect("client TLS write");
    client_tls.flush().expect("client TLS flush");

    let mut reply = [0u8; 64];
    let n = client_tls.read(&mut reply).expect("client TLS read");
    assert_eq!(&reply[..n], b"pong-over-prod-tls");

    server_handle.join().expect("server TLS thread");
}

// =============================================================================
// 2. Live Loopback HTTP/2 (Preface, SETTINGS ACK, PING/PONG, Multiplexed Streams)
// =============================================================================

#[test]
fn test_h2_frames_hpack_and_live_loopback_multiplexing() {
    assert_eq!(H2_CLIENT_PREFACE, b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n");

    // Verify HPACK static table + literal round-trip.
    let headers = vec![
        (":method".to_string(), "GET".to_string()),
        (":scheme".to_string(), "https".to_string()),
        (":path".to_string(), "/v1/multiplex".to_string()),
        (":authority".to_string(), "localhost".to_string()),
        ("x-custom-trace".to_string(), "trace-98765".to_string()),
    ];
    let encoded = hpack_encode(&headers);
    let decoded = hpack_decode(&encoded).expect("decode HPACK block");
    assert_eq!(decoded, headers);

    // Verify all 7 RFC 7540 frame types roundtrip cleanly.
    let frames = vec![
        H2Frame::Data {
            stream_id: 1,
            data: b"hello-h2".to_vec(),
            end_stream: true,
        },
        H2Frame::Headers {
            stream_id: 3,
            header_block: encoded.clone(),
            end_stream: false,
            end_headers: true,
        },
        H2Frame::RstStream {
            stream_id: 5,
            error_code: 0x8,
        },
        H2Frame::Settings {
            ack: false,
            entries: vec![(0x3, 128), (0x4, 65_535)],
        },
        H2Frame::Ping {
            ack: false,
            opaque: *b"12345678",
        },
        H2Frame::GoAway {
            last_stream_id: 3,
            error_code: 0,
            debug_data: b"graceful".to_vec(),
        },
        H2Frame::WindowUpdate {
            stream_id: 0,
            increment: 32_768,
        },
    ];
    for frame in &frames {
        let mut wire = Vec::new();
        frame.write_to(&mut wire).expect("encode H2 frame");
        let mut cursor = std::io::Cursor::new(&wire);
        let parsed = H2Frame::read_from(&mut cursor).expect("decode H2 frame");
        assert_eq!(&parsed, frame);
    }

    // Verify flow-control window accounting.
    let mut win = FlowControlWindow::default();
    win.consume_send(1024).expect("consume send window");
    assert_eq!(win.send_window(), 65_535 - 1024);
    win.credit_send(1024).expect("credit send window");
    assert_eq!(win.send_window(), 65_535);

    // Live loopback H2Server + H2Client test with preface, SETTINGS ACK, PING/PONG,
    // and 2 multiplexed streams (stream 1 & stream 3).
    let server = H2Server::bind_loopback(|req| match req.path.as_str() {
        "/alpha" => H2Response {
            stream_id: req.stream_id,
            status: 200,
            headers: vec![
                ("content-type".to_string(), "text/plain".to_string()),
                ("x-stream-tag".to_string(), "alpha-ok".to_string()),
            ],
            body: format!(
                "alpha:sid={}:hdr={}",
                req.stream_id,
                req.header("x-req").unwrap_or("none")
            )
            .into_bytes(),
        },
        "/beta" => H2Response {
            stream_id: req.stream_id,
            status: 201,
            headers: vec![
                ("content-type".to_string(), "application/json".to_string()),
                ("x-stream-tag".to_string(), "beta-ok".to_string()),
            ],
            body: format!(
                "{{\"sid\":{},\"body\":\"{}\"}}",
                req.stream_id,
                String::from_utf8_lossy(&req.body)
            )
            .into_bytes(),
        },
        _ => H2Response {
            stream_id: req.stream_id,
            status: 404,
            headers: Vec::new(),
            body: b"not found".to_vec(),
        },
    })
    .expect("start loopback H2Server");

    let mut client = H2Client::connect(server.addr()).expect("connect H2Client");
    assert!(client.settings_acked());

    // PING -> PONG round-trip
    let pong = client.ping(*b"NOESIS2!").expect("H2 PING/PONG");
    assert_eq!(&pong, b"NOESIS2!");

    // Multiplex 2 concurrent streams: open stream 1 AND stream 3 before finishing either!
    let s1 = client
        .open_stream("GET", "/alpha", &[("x-req", "one")], false)
        .expect("open stream 1");
    let s3 = client
        .open_stream("POST", "/beta", &[("x-req", "two")], false)
        .expect("open stream 3");
    assert_eq!(s1, 1);
    assert_eq!(s3, 3);

    // Interleave DATA frames across stream 3 and stream 1.
    client
        .send_data(s3, b"part1-", false)
        .expect("send s3 data chunk 1");
    client
        .send_data(s1, b"", true)
        .expect("close s1 with empty END_STREAM");
    client
        .send_data(s3, b"part2", true)
        .expect("send s3 data chunk 2 + END_STREAM");

    let responses = client
        .collect_responses(&[s1, s3])
        .expect("collect multiplexed responses");
    let r1 = responses.get(&1).expect("stream 1 response");
    let r3 = responses.get(&3).expect("stream 3 response");

    assert_eq!(r1.status, 200);
    assert_eq!(r1.header("x-stream-tag"), Some("alpha-ok"));
    assert_eq!(r1.body, b"alpha:sid=1:hdr=one");

    assert_eq!(r3.status, 201);
    assert_eq!(r3.header("x-stream-tag"), Some("beta-ok"));
    assert_eq!(r3.body, br#"{"sid":3,"body":"part1-part2"}"#);

    client.send_goaway(0).expect("send GOAWAY");
    server.shutdown();
}

// =============================================================================
// 3. Live Loopback Server-Sent Events (SSE) Streaming
// =============================================================================

#[test]
fn test_sse_live_loopback_incremental_streaming() {
    let mut server = ProdHttpServer::bind_loopback(ProdHttpServerConfig::default())
        .expect("bind ProdHttpServer for SSE");
    server.sse_route("/events", |_req, writer| {
        for idx in 1..=4u64 {
            let ev = SseEvent::new(format!("payload-{idx}"))
                .with_id(idx.to_string())
                .with_event(format!("tick-{idx}"))
                .with_retry_ms(2500);
            writer.send_event(&ev).expect("send SSE event");
            thread::sleep(Duration::from_millis(10));
        }
    });
    let handle = server.start().expect("start SSE server");

    let mut client = SseClient::connect(&handle.addr().to_string(), "/events")
        .expect("connect SseClient to /events");

    let mut received = Vec::new();
    while let Some(ev) = client.next_event().expect("read SSE event") {
        received.push(ev);
        if received.len() == 4 {
            break;
        }
    }

    assert_eq!(received.len(), 4);
    for (i, ev) in received.iter().enumerate() {
        let idx = i + 1;
        assert_eq!(ev.id.as_deref(), Some(idx.to_string().as_str()));
        assert_eq!(ev.event.as_deref(), Some(format!("tick-{idx}").as_str()));
        assert_eq!(ev.data, format!("payload-{idx}"));
        assert_eq!(ev.retry_ms, Some(2500));
    }

    handle.shutdown();
}

// =============================================================================
// 4. Live Loopback RFC 6455 WebSocket Upgrade, Echo, Ping/Pong & Close
// =============================================================================

#[test]
fn test_websocket_rfc6455_upgrade_echo_ping_pong_and_close() {
    // Official RFC 6455 Section 1.3 handshake key verification vector.
    assert_eq!(
        compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );

    let mut server = ProdHttpServer::bind_loopback(ProdHttpServerConfig::default())
        .expect("bind ProdHttpServer for WebSocket");
    server.ws_route("/ws", |_req, ws| {
        while let Ok(frame) = ws.recv_frame() {
            match frame.opcode {
                WsOpcode::Text => {
                    // Client-to-server frames MUST be masked per RFC 6455 Section 5.1.
                    assert!(frame.mask.is_some(), "client text frame must be masked");
                    let text = String::from_utf8_lossy(&frame.payload);
                    let reply = format!("echo:{text}");
                    if ws.send_text(&reply).is_err() {
                        break;
                    }
                }
                WsOpcode::Binary => {
                    if ws.send_binary(&frame.payload).is_err() {
                        break;
                    }
                }
                WsOpcode::Ping => {
                    if ws.send_pong(&frame.payload).is_err() {
                        break;
                    }
                }
                WsOpcode::Close => {
                    let _ = ws.send_close(1000, "goodbye");
                    break;
                }
                _ => {}
            }
        }
    });
    let handle = server.start().expect("start WebSocket server");

    let mut ws = WsConnection::connect(&handle.addr().to_string(), "/ws")
        .expect("WebSocket 101 Switching Protocols handshake");
    assert!(
        ws.accept_key().is_some(),
        "negotiated Sec-WebSocket-Accept must be recorded"
    );

    // 1. Masked client text frames echoed back unmasked by server
    ws.send_text("hello-rfc6455").expect("send WS text 1");
    let r1 = ws.recv_frame().expect("recv WS echo 1");
    assert_eq!(r1.opcode, WsOpcode::Text);
    assert_eq!(r1.payload, b"echo:hello-rfc6455");

    // 2. Medium (>125 bytes) payload exercising 16-bit extended payload length
    let big_msg = "N".repeat(300);
    ws.send_text(&big_msg).expect("send WS big text");
    let r2 = ws.recv_frame().expect("recv WS big echo");
    assert_eq!(r2.opcode, WsOpcode::Text);
    assert_eq!(r2.payload, format!("echo:{big_msg}").into_bytes());

    // 3. Ping -> Pong control frame exchange
    ws.send_ping(b"hb-99").expect("send WS ping");
    let pong = ws.recv_frame().expect("recv WS pong");
    assert_eq!(pong.opcode, WsOpcode::Pong);
    assert_eq!(pong.payload, b"hb-99");

    // 4. Clean Close handshake
    ws.send_close(1000, "client-done").expect("send WS close");
    let close = ws.recv_frame().expect("recv WS close");
    assert_eq!(close.opcode, WsOpcode::Close);
    assert!(close.payload.len() >= 2);
    assert_eq!(
        u16::from_be_bytes([close.payload[0], close.payload[1]]),
        1000
    );

    // Also unit-test direct masked frame encode/decode round-trip.
    let masked = WsFrame::text("secret-frame").with_mask([0x37, 0xfa, 0x21, 0x3d]);
    let wire = masked.encode();
    let mut cur = std::io::Cursor::new(&wire);
    let decoded = WsFrame::decode(&mut cur).expect("decode masked frame");
    assert_eq!(decoded.opcode, WsOpcode::Text);
    assert_eq!(decoded.mask, Some([0x37, 0xfa, 0x21, 0x3d]));
    assert_eq!(decoded.payload, b"secret-frame");

    handle.shutdown();
}

// =============================================================================
// 5. Slowloris Header-Read Timeout & Max-Header-Bytes Protection
// =============================================================================

#[test]
fn test_slowloris_header_timeout_disconnects_with_408_fast() {
    let cfg = ProdHttpServerConfig {
        header_timeout: Duration::from_millis(150),
        max_header_bytes: 1024,
        ..ProdHttpServerConfig::default()
    };
    let mut server = ProdHttpServer::bind_loopback(cfg).expect("bind Slowloris test server");
    server.route("GET", "/", |_req| ProdResponse::ok_text("alive"));
    let handle = server.start().expect("start Slowloris test server");

    // Slowloris attacker: sends partial headers without terminating `\r\n\r\n` and stalls.
    let mut attacker = TcpStream::connect(handle.addr()).expect("connect raw TCP");
    attacker
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let start = Instant::now();
    attacker
        .write_all(b"GET / HTTP/1.1\r\nHost: x")
        .expect("send partial headers");
    attacker.flush().unwrap();

    let mut resp = Vec::new();
    let _ = attacker.read_to_end(&mut resp);
    let elapsed = start.elapsed();

    let resp_str = String::from_utf8_lossy(&resp);
    assert!(
        resp_str.starts_with("HTTP/1.1 408 Request Timeout"),
        "expected 408 Request Timeout, got: {resp_str:?} (elapsed={elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_millis(500),
        "Slowloris client must be disconnected in < 500ms, took {elapsed:?}"
    );
    assert!(handle.slowloris_timeouts() >= 1);

    // Oversized header attack (> max_header_bytes = 1024) -> 431 Request Header Fields Too Large
    let mut huge = TcpStream::connect(handle.addr()).expect("connect oversized header client");
    huge.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let big_hdr = format!("GET / HTTP/1.1\r\nX-Pad: {}\r\n\r\n", "A".repeat(2048));
    let _ = huge.write_all(big_hdr.as_bytes());
    let mut resp431 = Vec::new();
    let _ = huge.read_to_end(&mut resp431);
    let resp431_str = String::from_utf8_lossy(&resp431);
    assert!(
        resp431_str.starts_with("HTTP/1.1 431"),
        "expected 431 Request Header Fields Too Large, got: {resp431_str:?}"
    );

    handle.shutdown();
}

// =============================================================================
// 6. Outbound ProdHttpClient: Keep-Alive Pool Reuse, Proxy & SSRF Policy
// =============================================================================

#[test]
fn test_prod_http_client_keepalive_pool_reuse_proxy_and_ssrf_policy() {
    // Direct SsrfPolicy unit checks across all blocked ranges.
    let default_policy = SsrfPolicy::default();
    let blocked_ips: &[IpAddr] = &[
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(172, 16, 5, 4)),
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V6("fc00::1".parse().unwrap()),
        IpAddr::V6("fd12:3456::1".parse().unwrap()),
        IpAddr::V6("fe80::1".parse().unwrap()),
        IpAddr::V6("::ffff:169.254.169.254".parse().unwrap()),
    ];
    for &ip in blocked_ips {
        assert!(
            matches!(
                default_policy.check_ip(ip),
                Err(ProdHttpError::SsrfBlocked(_))
            ),
            "default SsrfPolicy must block {ip}"
        );
    }
    assert!(default_policy
        .check_ip(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)))
        .is_ok());

    // Start loopback ProdHttpServer with middleware hook + JSON route.
    let mut server = ProdHttpServer::bind_loopback(ProdHttpServerConfig::default())
        .expect("bind ProdHttpServer for client pool test");
    server.add_middleware(|_req, resp| {
        resp.headers
            .push(("X-Prod-Middleware".to_string(), "active".to_string()));
    });
    server.route("GET", "/api/ping", |_req| {
        ProdResponse::ok_json(r#"{"status":"ok","engine":"noesis-prod-net"}"#)
    });
    let handle = server.start().expect("start client pool test server");
    let loopback_url = format!("http://{}/api/ping", handle.addr());

    // 1. Default ProdHttpClient MUST reject loopback, AWS metadata, and RFC1918 BEFORE dialing!
    let strict_client = ProdHttpClient::new();
    for blocked_url in [
        loopback_url.as_str(),
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.0.1/",
        "http://[::1]:8080/",
    ] {
        let err = strict_client
            .get(blocked_url)
            .expect_err("default SsrfPolicy must reject private/loopback/metadata URL");
        assert!(
            matches!(err, ProdHttpError::SsrfBlocked(_)),
            "expected SsrfBlocked for {blocked_url}, got {err:?}"
        );
    }
    assert_eq!(
        strict_client.pool_stats().connections_created,
        0,
        "SSRF-rejected requests must never dial a TCP connection"
    );

    // 2. Test-override client allows loopback (while still blocking 169.254.169.254 & 10.0.0.1)
    //    and reuses a single keep-alive TCP connection across 3 requests!
    let pooled_client = ProdHttpClient::with_config(ProdHttpClientConfig {
        ssrf_policy: SsrfPolicy::allow_loopback_for_tests(),
        ..ProdHttpClientConfig::default()
    });
    assert!(matches!(
        pooled_client.get("http://169.254.169.254/latest/meta-data/"),
        Err(ProdHttpError::SsrfBlocked(_))
    ));
    assert!(matches!(
        pooled_client.get("http://10.0.0.1/"),
        Err(ProdHttpError::SsrfBlocked(_))
    ));

    for _ in 0..3 {
        let resp = pooled_client.get(&loopback_url).expect("pooled GET");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.header("x-prod-middleware"), Some("active"));
        assert_eq!(resp.body, br#"{"status":"ok","engine":"noesis-prod-net"}"#);
    }
    let stats = pooled_client.pool_stats();
    assert_eq!(
        stats.connections_created, 1,
        "expected exactly 1 TCP connection created, got {stats:?}"
    );
    assert!(
        stats.connections_reused >= 2,
        "expected >= 2 keep-alive pool reuses across 3 requests, got {stats:?}"
    );

    // 3. Optional HTTP proxy forwarding test (client sends absolute-form URI to proxy).
    let proxy_listener = TcpListener::bind("127.0.0.1:0").expect("bind mock proxy");
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let proxy_thread = thread::spawn(move || {
        let (mut sock, _) = proxy_listener.accept().expect("accept proxy client");
        let mut buf = [0u8; 1024];
        let n = sock.read(&mut buf).expect("read proxy request");
        let req_str = String::from_utf8_lossy(&buf[..n]);
        assert!(
            req_str.starts_with("GET http://127.0.0.1:"),
            "proxy request must use absolute-form URI, got: {req_str}"
        );
        sock.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 9\r\nConnection: close\r\n\r\nvia-proxy",
        )
        .expect("write proxy response");
    });

    let proxy_client = ProdHttpClient::with_config(ProdHttpClientConfig {
        ssrf_policy: SsrfPolicy::allow_loopback_for_tests(),
        proxy: Some(format!("http://{proxy_addr}")),
        ..ProdHttpClientConfig::default()
    });
    let proxied = proxy_client
        .get(&loopback_url)
        .expect("GET via configured HTTP proxy");
    assert_eq!(proxied.status, 200);
    assert_eq!(proxied.body, b"via-proxy");
    proxy_thread.join().expect("proxy thread");

    handle.shutdown();
}

// =============================================================================
// 7. Pure `!N3` stdlib/prod_http.noe: Lower + Formal Verify + JIT Bit-Exact
// =============================================================================

#[test]
fn test_stdlib_prod_http_n3_verify_and_jit_bit_exact() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/stdlib/prod_http.noe"))
        .expect("read stdlib/prod_http.noe");

    assert!(is_n3_source(&src), "stdlib/prod_http.noe must be !N3");
    let code_lines: String = src
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code_lines.contains("unsafe") && !code_lines.contains("trusted"),
        "stdlib/prod_http.noe must be pure zero-unsafe !N3"
    );

    let n2 = lower_n3_to_n2(&src).expect("lower stdlib/prod_http.noe to !N2");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered !N2");
    let cert = verify_sys_module(&sys_mod).expect("formal Octagon bounds verification");
    assert!(
        cert.total_eliminated_bounds_checks() >= 4,
        "expected >= 4 proven bounds checks eliminated, got {}",
        cert.total_eliminated_bounds_checks()
    );

    let nir = lower_n2_module(&sys_mod).expect("lower to NIR");
    let jit = JitModule::compile(&nir).expect("compile stdlib/prod_http.noe via JIT");

    // 1. Test `ws_unmask_payload(payload: mut<u8>, mask: ro<u8>) -> usize`
    let jit_unmask: unsafe extern "C" fn(*mut u8, usize, *const u8, usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("ws_unmask_payload").expect("ws_unmask_payload")) };

    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    for len in [0usize, 1, 2, 3, 4, 5, 7, 13, 64, 257] {
        let mut buf: Vec<u8> = (0..len).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
        let mut expected = buf.clone();
        for (i, b) in expected.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
        let processed =
            unsafe { jit_unmask(buf.as_mut_ptr(), buf.len(), mask.as_ptr(), mask.len()) };
        assert_eq!(processed, len);
        assert_eq!(buf, expected, "ws_unmask_payload mismatch for len={len}");
    }
    // Mask shorter than 4 bytes must safely return 0 and not mutate payload.
    let mut untouched = vec![1u8, 2, 3, 4];
    let short_mask = [0xffu8, 0xaa];
    let ret_short = unsafe {
        jit_unmask(
            untouched.as_mut_ptr(),
            untouched.len(),
            short_mask.as_ptr(),
            short_mask.len(),
        )
    };
    assert_eq!(ret_short, 0);
    assert_eq!(untouched, vec![1, 2, 3, 4]);

    // 2. Test `http_find_header_end(buf: ro<u8>) -> i64` (returns byte index right after `\r\n\r\n`, or -1)
    let jit_find_hdr: unsafe extern "C" fn(*const u8, usize) -> i64 = unsafe {
        std::mem::transmute(
            jit.fn_ptr("http_find_header_end")
                .expect("http_find_header_end"),
        )
    };

    let cases: &[(&[u8], i64)] = &[
        (b"", -1),
        (b"\r\n\r", -1),
        (b"\r\n\r\n", 4),
        (b"GET / HTTP/1.1\r\nHost: x", -1),
        (b"GET / HTTP/1.1\r\nHost: x\r\n\r\n", 27),
        (b"GET / HTTP/1.1\r\nHost: x\r\n\r\nBODY", 27),
        (b"A\r\nB\r\n\rC\r\n\r\nD", 12),
    ];
    for &(input, expected) in cases {
        let rust_ref = input
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| (p + 4) as i64)
            .unwrap_or(-1);
        assert_eq!(rust_ref, expected);
        let got = unsafe { jit_find_hdr(input.as_ptr(), input.len()) };
        assert_eq!(
            got,
            expected,
            "http_find_header_end mismatch for {:?}",
            String::from_utf8_lossy(input)
        );
    }
}
