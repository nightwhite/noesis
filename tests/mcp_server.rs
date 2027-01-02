use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::mcp::{
    parse_json, run_stdio_loop, JsonValue, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_PARSE_ERROR, MCP_PROTOCOL_VERSION, NOESIS_VERSION, SKILL_MD,
    SKILL_RESOURCE_URI,
};
use noesis::{decode_noeb_v2, parse_noe};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "noesis_mcp_test_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn noesis_bin() -> &'static str {
    env!("CARGO_BIN_EXE_noesis")
}

/// Live child-process client for `noesis mcp` supporting both newline and Content-Length framing.
struct McpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl McpClient {
    fn spawn() -> Self {
        let mut child = Command::new(noesis_bin())
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `noesis mcp`");
        let stdin = child.stdin.take().expect("take child stdin");
        let stdout = BufReader::new(child.stdout.take().expect("take child stdout"));
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn send_line(&mut self, line: &str) {
        self.stdin
            .write_all(line.as_bytes())
            .expect("write line to mcp stdin");
        self.stdin.write_all(b"\n").expect("write newline");
        self.stdin.flush().expect("flush mcp stdin");
    }

    fn recv_line_json(&mut self) -> JsonValue {
        let mut buf = String::new();
        let n = self
            .stdout
            .read_line(&mut buf)
            .expect("read line from mcp stdout");
        assert!(n > 0, "unexpected EOF from `noesis mcp`");
        parse_json(buf.trim()).expect("MCP stdout line must be valid RFC 8259 JSON")
    }

    fn request_line(&mut self, req: &JsonValue) -> JsonValue {
        self.send_line(&req.to_json_string());
        self.recv_line_json()
    }

    fn send_framed(&mut self, body: &str, with_content_type: bool) {
        let header = if with_content_type {
            format!(
                "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
        } else {
            format!("Content-Length: {}\r\n\r\n", body.len())
        };
        self.stdin
            .write_all(header.as_bytes())
            .expect("write Content-Length header");
        self.stdin
            .write_all(body.as_bytes())
            .expect("write Content-Length body");
        self.stdin.flush().expect("flush framed mcp stdin");
    }

    fn recv_framed_json(&mut self) -> JsonValue {
        let mut content_len: Option<usize> = None;
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .expect("read framed header");
            assert!(n > 0, "unexpected EOF reading Content-Length headers");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if content_len.is_some() {
                    break;
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_len = Some(rest.trim().parse().expect("valid Content-Length"));
            }
        }
        let len = content_len.expect("Content-Length header present");
        let mut body = vec![0u8; len];
        self.stdout
            .read_exact(&mut body)
            .expect("read framed body bytes");
        let text = String::from_utf8(body).expect("framed body UTF-8");
        parse_json(&text).expect("framed body valid JSON")
    }

    fn initialize_newline(&mut self) -> JsonValue {
        let resp = self.request_line(&JsonValue::object([
            ("jsonrpc", JsonValue::from("2.0")),
            ("id", JsonValue::Int(1)),
            ("method", JsonValue::from("initialize")),
            (
                "params",
                JsonValue::object([
                    ("protocolVersion", JsonValue::from(MCP_PROTOCOL_VERSION)),
                    (
                        "clientInfo",
                        JsonValue::object([
                            ("name", JsonValue::from("test-client")),
                            ("version", JsonValue::from("1.0.0")),
                        ]),
                    ),
                ]),
            ),
        ]));
        self.send_line(
            &JsonValue::object([
                ("jsonrpc", JsonValue::from("2.0")),
                ("method", JsonValue::from("notifications/initialized")),
            ])
            .to_json_string(),
        );
        resp
    }

    fn call_tool(&mut self, id: i64, name: &str, arguments: JsonValue) -> JsonValue {
        self.request_line(&JsonValue::object([
            ("jsonrpc", JsonValue::from("2.0")),
            ("id", JsonValue::Int(id)),
            ("method", JsonValue::from("tools/call")),
            (
                "params",
                JsonValue::object([("name", JsonValue::from(name)), ("arguments", arguments)]),
            ),
        ]))
    }

    fn shutdown(mut self) {
        drop(self.stdin);
        let status = self.child.wait().expect("wait for `noesis mcp` exit");
        assert!(
            status.success(),
            "`noesis mcp` exited with non-zero status: {status}"
        );
    }
}

fn tool_text(resp: &JsonValue) -> &str {
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error: {}",
        resp.to_json_string()
    );
    resp.get("result")
        .and_then(|r| r.get("content"))
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("text"))
        .and_then(JsonValue::as_str)
        .expect("tool response must contain result.content[0].text")
}

fn tool_json(resp: &JsonValue) -> JsonValue {
    parse_json(tool_text(resp)).expect("tool text must be valid JSON")
}

// ===========================================================================
// 1 & 2. Strict RFC 8259 JSON Parser & Serializer Tests
// ===========================================================================

#[test]
fn json_parser_strict_rfc8259_primitives_escapes_and_surrogates() {
    let raw = r#"
    {
      "null_v": null,
      "t": true,
      "f": false,
      "zero": 0,
      "neg": -42,
      "i64_min": -9223372036854775808,
      "i64_max": 9223372036854775807,
      "u64_max": 18446744073709551615,
      "float": -12.34567,
      "sci": 6.022E+23,
      "tiny": 1.25e-10,
      "escapes": "quote:\" slash:\\ fwd:\/ bs:\b ff:\f nl:\n cr:\r tab:\t",
      "greek": "\u039d\u03cc\u03b7\u03c3\u03b9\u03c2",
      "rocket": "\uD83D\uDE80",
      "nested": [1, {"a": [true, false, null, "ok"]}, []]
    }
    "#;

    let parsed = parse_json(raw).expect("valid RFC 8259 JSON must parse");
    assert!(parsed.get("null_v").unwrap().is_null());
    assert_eq!(parsed.get("t").unwrap().as_bool(), Some(true));
    assert_eq!(parsed.get("f").unwrap().as_bool(), Some(false));
    assert_eq!(parsed.get("zero").unwrap().as_i64(), Some(0));
    assert_eq!(parsed.get("neg").unwrap().as_i64(), Some(-42));
    assert_eq!(parsed.get("i64_min").unwrap().as_i64(), Some(i64::MIN));
    assert_eq!(parsed.get("i64_max").unwrap().as_i64(), Some(i64::MAX));
    assert_eq!(parsed.get("u64_max").unwrap().as_u64(), Some(u64::MAX));
    assert!((parsed.get("float").unwrap().as_f64().unwrap() + 12.34567).abs() < 1e-12);
    assert!((parsed.get("sci").unwrap().as_f64().unwrap() - 6.022e23).abs() < 1e19);
    assert!((parsed.get("tiny").unwrap().as_f64().unwrap() - 1.25e-10).abs() < 1e-18);
    assert_eq!(
        parsed.get("escapes").unwrap().as_str(),
        Some("quote:\" slash:\\ fwd:/ bs:\x08 ff:\x0c nl:\n cr:\r tab:\t")
    );
    assert_eq!(parsed.get("greek").unwrap().as_str(), Some("Νόησις"));
    assert_eq!(parsed.get("rocket").unwrap().as_str(), Some("🚀"));

    // Serialize -> re-parse lossless roundtrip
    let serialized = parsed.to_json_string();
    assert!(
        !serialized.contains('\n'),
        "compact JSON must be single-line"
    );
    let reparsed = parse_json(&serialized).expect("serialized JSON must re-parse cleanly");
    assert_eq!(parsed, reparsed);
}

#[test]
fn json_parser_rejects_non_rfc8259_edge_cases() {
    let invalid_cases = [
        "",
        "   ",
        "01",
        "-01",
        "+1",
        "1.",
        ".5",
        "1e",
        "1e+",
        "NaN",
        "Infinity",
        "-Infinity",
        "[1,]",
        r#"{"a":1,}"#,
        r#"{a:1}"#,
        "\"raw\nnewline\"",
        "\"raw\x00nul\"",
        r#""\a""#,
        r#""\x41""#,
        r#""\u123""#,
        r#""\u123G""#,
        r#""\uD83D""#,       // lone high surrogate
        r#""\uDE80""#,       // lone low surrogate
        r#""\uD83D\u0041""#, // high surrogate followed by non-low surrogate
        "123 trailing",
        "[1, 2",
        r#"{"a": 1"#,
    ];
    for case in invalid_cases {
        assert!(
            parse_json(case).is_err(),
            "RFC 8259 parser must reject invalid JSON: {case:?}"
        );
    }

    // Excessive nesting depth guard (> 256)
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    assert!(
        parse_json(&deep).is_err(),
        "deeply nested JSON beyond depth limit must fail cleanly"
    );
}

// ===========================================================================
// 3, 4, 5. Live `noesis mcp` Stdio Lifecycle, Both Framings & Error Codes
// ===========================================================================

#[test]
fn mcp_stdio_session_lifecycle_and_discovery_newline_framing() {
    let mut client = McpClient::spawn();

    let init = client.initialize_newline();
    assert_eq!(init.get("jsonrpc").unwrap().as_str(), Some("2.0"));
    assert_eq!(init.get("id").unwrap().as_i64(), Some(1));
    let res = init.get("result").unwrap();
    assert_eq!(
        res.get("protocolVersion").unwrap().as_str(),
        Some(MCP_PROTOCOL_VERSION)
    );
    assert_eq!(
        res.get("serverInfo").unwrap().get("name").unwrap().as_str(),
        Some("noesis")
    );
    assert_eq!(
        res.get("serverInfo")
            .unwrap()
            .get("version")
            .unwrap()
            .as_str(),
        Some(NOESIS_VERSION)
    );
    assert!(res.get("capabilities").unwrap().get("tools").is_some());
    assert!(res.get("capabilities").unwrap().get("resources").is_some());
    assert!(res.get("capabilities").unwrap().get("prompts").is_some());

    // `notifications/initialized` emitted NO response, so `ping` (id=2) comes back immediately!
    let ping = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(2)),
        ("method", JsonValue::from("ping")),
    ]));
    assert_eq!(ping.get("id").unwrap().as_i64(), Some(2));
    assert_eq!(ping.get("result").unwrap().as_object().unwrap().len(), 0);

    // `tools/list` exposes all 7 required tools
    let tools_resp = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(3)),
        ("method", JsonValue::from("tools/list")),
    ]));
    let tools = tools_resp
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_array()
        .unwrap();
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t.get("name").unwrap().as_str().unwrap())
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "noesis_check",
            "noesis_mask",
            "noesis_jit_run",
            "noesis_build",
            "noesis_tune",
            "noesis_lens",
            "noesis_skills",
            "noesis_web_build",
        ]
    );
    for t in tools {
        assert!(!t.get("description").unwrap().as_str().unwrap().is_empty());
        assert_eq!(
            t.get("inputSchema").unwrap().get("type").unwrap().as_str(),
            Some("object")
        );
    }

    // `resources/list` & `resources/read` of `noesis://skills/SKILL.md`
    let res_list = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(4)),
        ("method", JsonValue::from("resources/list")),
    ]));
    let resources = res_list
        .get("result")
        .unwrap()
        .get("resources")
        .unwrap()
        .as_array()
        .unwrap();
    assert!(resources
        .iter()
        .any(|r| r.get("uri").unwrap().as_str() == Some(SKILL_RESOURCE_URI)));

    let skill_read = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(5)),
        ("method", JsonValue::from("resources/read")),
        (
            "params",
            JsonValue::object([("uri", JsonValue::from(SKILL_RESOURCE_URI))]),
        ),
    ]));
    let contents = skill_read
        .get("result")
        .unwrap()
        .get("contents")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(
        contents[0].get("uri").unwrap().as_str(),
        Some(SKILL_RESOURCE_URI)
    );
    assert_eq!(
        contents[0].get("mimeType").unwrap().as_str(),
        Some("text/markdown")
    );
    assert_eq!(contents[0].get("text").unwrap().as_str(), Some(SKILL_MD));

    // `prompts/list` & `prompts/get`
    let prompts_list = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(6)),
        ("method", JsonValue::from("prompts/list")),
    ]));
    let prompts = prompts_list
        .get("result")
        .unwrap()
        .get("prompts")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(prompts.len(), 2);

    let prompt_get = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(7)),
        ("method", JsonValue::from("prompts/get")),
        (
            "params",
            JsonValue::object([
                ("name", JsonValue::from("synthesize_noesis_kernel")),
                (
                    "arguments",
                    JsonValue::object([
                        ("task", JsonValue::from("branchless CSV scanner")),
                        ("target", JsonValue::from("aarch64")),
                    ]),
                ),
            ]),
        ),
    ]));
    let msg_text = prompt_get
        .get("result")
        .unwrap()
        .get("messages")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("content")
        .unwrap()
        .get("text")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(msg_text.contains("branchless CSV scanner"));
    assert!(msg_text.contains("aarch64"));

    client.shutdown();
}

#[test]
fn mcp_stdio_content_length_framing_roundtrip() {
    let mut client = McpClient::spawn();

    // Send initialize with Content-Type + Content-Length headers
    let init_req = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::from("init-cl-1")),
        ("method", JsonValue::from("initialize")),
        ("params", JsonValue::Object(BTreeMap::new())),
    ])
    .to_json_string();
    client.send_framed(&init_req, true);
    let init_resp = client.recv_framed_json();
    assert_eq!(init_resp.get("id").unwrap().as_str(), Some("init-cl-1"));
    assert_eq!(
        init_resp
            .get("result")
            .unwrap()
            .get("protocolVersion")
            .unwrap()
            .as_str(),
        Some(MCP_PROTOCOL_VERSION)
    );

    // Send notification framed (must emit NO reply)
    let notif = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("method", JsonValue::from("notifications/initialized")),
    ])
    .to_json_string();
    client.send_framed(&notif, false);

    // Send ping framed -> must receive ping reply cleanly
    let ping_req = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(42)),
        ("method", JsonValue::from("ping")),
    ])
    .to_json_string();
    client.send_framed(&ping_req, false);
    let ping_resp = client.recv_framed_json();
    assert_eq!(ping_resp.get("id").unwrap().as_i64(), Some(42));
    assert!(ping_resp.get("result").is_some());

    // Read embedded SKILL.md via Content-Length framing
    let read_req = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(43)),
        ("method", JsonValue::from("resources/read")),
        (
            "params",
            JsonValue::object([("uri", JsonValue::from(SKILL_RESOURCE_URI))]),
        ),
    ])
    .to_json_string();
    client.send_framed(&read_req, true);
    let read_resp = client.recv_framed_json();
    assert_eq!(read_resp.get("id").unwrap().as_i64(), Some(43));
    let text = read_resp
        .get("result")
        .unwrap()
        .get("contents")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(text, SKILL_MD);

    client.shutdown();
}

#[test]
fn mcp_stdio_error_codes_parse_unknown_method_and_invalid_params() {
    let mut client = McpClient::spawn();

    // 1. Malformed JSON -> -32700 Parse error
    client.send_line("{not valid json");
    let parse_err = client.recv_line_json();
    assert!(parse_err.get("id").unwrap().is_null());
    assert_eq!(
        parse_err
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_i64(),
        Some(ERR_PARSE_ERROR)
    );

    // 2. Non-object JSON -> -32600 Invalid Request
    client.send_line("[1, 2, 3]");
    let inv_req = client.recv_line_json();
    assert_eq!(
        inv_req.get("error").unwrap().get("code").unwrap().as_i64(),
        Some(ERR_INVALID_REQUEST)
    );

    // 3. Unknown method -> -32601 Method not found
    let unknown_method = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(10)),
        ("method", JsonValue::from("noesis/does_not_exist")),
    ]));
    assert_eq!(unknown_method.get("id").unwrap().as_i64(), Some(10));
    assert_eq!(
        unknown_method
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_i64(),
        Some(ERR_METHOD_NOT_FOUND)
    );

    // 4. Unknown tool in tools/call -> -32602 Invalid params
    let unknown_tool =
        client.call_tool(11, "noesis_nonexistent", JsonValue::Object(BTreeMap::new()));
    assert_eq!(
        unknown_tool
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_i64(),
        Some(ERR_INVALID_PARAMS)
    );

    // 5. Missing required source/path in noesis_check -> -32602 Invalid params
    let missing_src = client.call_tool(12, "noesis_check", JsonValue::Object(BTreeMap::new()));
    assert_eq!(
        missing_src
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_i64(),
        Some(ERR_INVALID_PARAMS)
    );

    // 6. Unknown resource URI in resources/read -> -32602 Invalid params
    let bad_uri = client.request_line(&JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::Int(13)),
        ("method", JsonValue::from("resources/read")),
        (
            "params",
            JsonValue::object([("uri", JsonValue::from("noesis://unknown/file"))]),
        ),
    ]));
    assert_eq!(
        bad_uri.get("error").unwrap().get("code").unwrap().as_i64(),
        Some(ERR_INVALID_PARAMS)
    );

    // 7. Invalid strategy enum in noesis_tune -> -32602 Invalid params
    let bad_strategy = client.call_tool(
        14,
        "noesis_tune",
        JsonValue::object([
            ("source", JsonValue::from("!N1 1\n= * r0 2.0\n")),
            (
                "dataset",
                JsonValue::object([
                    ("inputs", JsonValue::Array(vec![JsonValue::from(1.0)])),
                    ("targets", JsonValue::Array(vec![JsonValue::from(2.0)])),
                ]),
            ),
            ("strategy", JsonValue::from("gradient_magic")),
        ]),
    );
    assert_eq!(
        bad_strategy
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_i64(),
        Some(ERR_INVALID_PARAMS)
    );

    client.shutdown();
}

// ===========================================================================
// 6–12. All 7 MCP Tools Verified Live Over `noesis mcp` Stdio
// ===========================================================================

#[test]
fn mcp_tool_noesis_check_valid_and_witness_patch_self_healing() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    // Valid kernel passes with eliminated bounds checks > 0
    let valid_src = "\
!N2
fn sum_f32 %0:ro<f32> -> f32
  %1:usize = len %0
  %2:f32 = reduce_add 0.0 %1 %3
    %4:f32 = ld %0 %3
    yield %4
  ret %2
end
";
    let ok_resp = client.call_tool(
        2,
        "noesis_check",
        JsonValue::object([("source", JsonValue::from(valid_src))]),
    );
    let ok_json = tool_json(&ok_resp);
    assert_eq!(ok_json.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(ok_json.get("dialect").unwrap().as_str(), Some("!N2"));
    assert_eq!(
        ok_json.get("functions_verified").unwrap().as_usize(),
        Some(1)
    );
    assert!(
        ok_json
            .get("eliminated_bounds_checks")
            .unwrap()
            .as_usize()
            .unwrap()
            >= 1
    );

    // Unproven bounds kernel emits E3001 + witness + patch, and `apply_patch: true` heals in 1 turn!
    let buggy_src = "\
!N2
fn sum_first_n %0:ro<f32> %1:usize -> f32
  %2:f32 = reduce_add 0.0 %1 %3
    %4:f32 = ld %0 %3
    yield %4
  ret %2
end
";
    let heal_resp = client.call_tool(
        3,
        "noesis_check",
        JsonValue::object([
            ("source", JsonValue::from(buggy_src)),
            ("apply_patch", JsonValue::Bool(true)),
        ]),
    );
    let heal_json = tool_json(&heal_resp);
    assert_eq!(heal_json.get("ok").unwrap().as_bool(), Some(false));
    let diag = &heal_json.get("diagnostics").unwrap().as_array().unwrap()[0];
    assert_eq!(diag.get("code").unwrap().as_str(), Some("E3001"));
    assert!(
        diag.get("witness").unwrap().as_object().is_some(),
        "E3001 must include concrete counterexample witness"
    );
    assert!(
        diag.get("patch").unwrap().as_object().is_some(),
        "E3001 must include structured 1-turn patch"
    );
    assert_eq!(
        heal_json.get("patch_applied").unwrap().as_bool(),
        Some(true)
    );
    assert!(heal_json
        .get("patched_source")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("guard <="));
    assert_eq!(
        heal_json
            .get("patched_check")
            .unwrap()
            .get("ok")
            .unwrap()
            .as_bool(),
        Some(true),
        "1-turn self-healing patch must verify cleanly!"
    );

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_mask_gbnf_prompt_and_stateful_vocab_filtering() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    // 1. GBNF mode
    let gbnf_resp = client.call_tool(
        2,
        "noesis_mask",
        JsonValue::object([("mode", JsonValue::from("gbnf"))]),
    );
    let gbnf_json = tool_json(&gbnf_resp);
    assert_eq!(gbnf_json.get("mode").unwrap().as_str(), Some("gbnf"));
    assert!(gbnf_json
        .get("gbnf")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("root ::="));

    // 2. Prompt card mode
    let prompt_resp = client.call_tool(
        3,
        "noesis_mask",
        JsonValue::object([("format", JsonValue::from("prompt"))]),
    );
    let prompt_json = tool_json(&prompt_resp);
    assert_eq!(prompt_json.get("mode").unwrap().as_str(), Some("prompt"));
    assert!(prompt_json
        .get("prompt")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("# Noesis !N2 Spec"));

    // 3. Stateful prefix + vocab filtering
    let prefix = "!N2\nfn scale %0:ro<f32> %1:f32 -> f32\n  %2:usize = len %0\n  %3:f32 = add ";
    let mask_resp = client.call_tool(
        4,
        "noesis_mask",
        JsonValue::object([
            ("prefix", JsonValue::from(prefix)),
            (
                "vocab",
                JsonValue::Array(vec![
                    JsonValue::from("%0 "),
                    JsonValue::from("%1 "),
                    JsonValue::from("%99 "),
                    JsonValue::from("1.5 "),
                    JsonValue::from("true "),
                ]),
            ),
        ]),
    );
    let mask_json = tool_json(&mask_resp);
    assert_eq!(mask_json.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(
        mask_json.get("status").unwrap().as_str(),
        Some("in_progress")
    );
    assert_eq!(
        mask_json
            .get("state")
            .unwrap()
            .get("phase")
            .unwrap()
            .as_str(),
        Some("in_function_body")
    );
    assert!(mask_json
        .get("allowed_continuations")
        .unwrap()
        .as_object()
        .is_some());
    let accepted: Vec<&str> = mask_json
        .get("accepted_tokens")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(accepted.contains(&"%1 "), "f32 register %1 must be allowed");
    assert!(
        accepted.contains(&"1.5 "),
        "f32 literal 1.5 must be allowed"
    );
    assert!(
        !accepted.contains(&"%0 "),
        "ro<f32> slice %0 must be rejected for f32 add"
    );
    assert!(
        !accepted.contains(&"%99 "),
        "undefined %99 must be rejected"
    );
    assert!(
        !accepted.contains(&"true "),
        "bool literal must be rejected for f32 add"
    );

    // 4. Capability violation rejected cleanly
    let bad_prefix = "!N2\nfn bad %0:ro<u8> -> void\n  st %0 0 1\n";
    let rej_resp = client.call_tool(
        5,
        "noesis_mask",
        JsonValue::object([("prefix", JsonValue::from(bad_prefix))]),
    );
    let rej_json = tool_json(&rej_resp);
    assert_eq!(rej_json.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        rej_json.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("CapabilityViolation")
    );

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_jit_run_native_x86_64_execution_and_mut_slice() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    let src = "\
!N2
fn dot_f32 %0:ro<f32> %1:ro<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  %5:f32 = reduce_add 0.0 %4 %6
    %7:f32 = ld %0 %6
    %8:f32 = ld %1 %6
    %9:f32 = mul %7 %8
    yield %9
  ret %5
end

fn delim_count %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:bool = eq %4 123
    %6:bool = eq %4 125
    %7:bool = or %5 %6
    %8:bool = eq %4 58
    %9:bool = eq %4 44
    %10:bool = or %8 %9
    %11:bool = or %7 %10
    %12:u64 = sel %11 1 0
    yield %12
  ret %2
end

fn scale_inplace %0:mut<i64> %1:i64 -> i64
  %2:usize = len %0
  var %3:i64 = 0
  for_range %4 0 %2
    %5:i64 = ld %0 %4
    %6:i64 = mul %5 %1
    st %0 %4 %6
    %7:i64 = add %3 %6
    set %3 = %7
  end
  ret %3
end
";

    // 1. Float slice dot product
    let dot_resp = client.call_tool(
        2,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("dot_f32")),
            (
                "args",
                JsonValue::Array(vec![
                    JsonValue::Array(vec![
                        JsonValue::from(1.0),
                        JsonValue::from(2.0),
                        JsonValue::from(3.0),
                        JsonValue::from(4.0),
                    ]),
                    JsonValue::Array(vec![
                        JsonValue::from(10.0),
                        JsonValue::from(20.0),
                        JsonValue::from(30.0),
                        JsonValue::from(40.0),
                    ]),
                ]),
            ),
        ]),
    );
    let dot_json = tool_json(&dot_resp);
    assert_eq!(dot_json.get("ok").unwrap().as_bool(), Some(true));
    assert!((dot_json.get("result").unwrap().as_f64().unwrap() - 300.0).abs() < 1e-4);
    assert!(dot_json.get("code_bytes").unwrap().as_usize().unwrap() > 0);
    assert!(dot_json.get("compile_time_us").unwrap().as_u64().is_some());

    // 2. UTF-8 JSON string marshaling to `ro<u8>`
    let delim_resp = client.call_tool(
        3,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("delim_count")),
            (
                "args",
                JsonValue::Array(vec![JsonValue::from("{\"a\":1,\"b\":2}")]),
            ),
        ]),
    );
    let delim_json = tool_json(&delim_resp);
    assert_eq!(delim_json.get("result").unwrap().as_u64(), Some(5));

    // 3. Mutable slice mutation reflected in `mutated_args`
    let mut_resp = client.call_tool(
        4,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("scale_inplace")),
            (
                "args",
                JsonValue::Array(vec![
                    JsonValue::Array(vec![
                        JsonValue::Int(2),
                        JsonValue::Int(5),
                        JsonValue::Int(7),
                    ]),
                    JsonValue::Int(3),
                ]),
            ),
        ]),
    );
    let mut_json = tool_json(&mut_resp);
    assert_eq!(mut_json.get("result").unwrap().as_i64(), Some(42));
    let mutated_0: Vec<i64> = mut_json
        .get("mutated_args")
        .unwrap()
        .get("0")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(mutated_0, vec![6, 15, 21]);

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_jit_run_soa_and_res_types() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    let src = "\
!N2
schema Vec2
  x:f32
  y:f32
end

fn sum_soa %0:soa_ro<Vec2> -> f32
  col_ro %1:ro<f32> %0 x
  col_ro %2:ro<f32> %0 y
  %3:usize = len %1
  %4:f32 = reduce_add 0.0 %3 %5
    %6:f32 = ld %1 %5
    %7:f32 = ld %2 %5
    %8:f32 = add %6 %7
    yield %8
  ret %4
end

fn checked_div %0:i64 %1:i64 -> res<i64, u32>
  %2:bool = eq %1 0
  if_cond %2
    %3:res<i64, u32> = err 404
    ret %3
  end
  %4:i64 = div %0 %1
  %5:res<i64, u32> = ok %4
  ret %5
end
";

    let soa_resp = client.call_tool(
        2,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("sum_soa")),
            (
                "args",
                JsonValue::Array(vec![JsonValue::object([
                    (
                        "x",
                        JsonValue::Array(vec![JsonValue::from(1.5), JsonValue::from(2.5)]),
                    ),
                    (
                        "y",
                        JsonValue::Array(vec![JsonValue::from(3.0), JsonValue::from(4.0)]),
                    ),
                ])]),
            ),
        ]),
    );
    let soa_json = tool_json(&soa_resp);
    assert!((soa_json.get("result").unwrap().as_f64().unwrap() - 11.0).abs() < 1e-5);

    let ok_res = client.call_tool(
        3,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("checked_div")),
            (
                "args",
                JsonValue::Array(vec![JsonValue::Int(84), JsonValue::Int(2)]),
            ),
        ]),
    );
    assert_eq!(
        tool_json(&ok_res)
            .get("result")
            .unwrap()
            .get("ok")
            .unwrap()
            .as_i64(),
        Some(42)
    );

    let err_res = client.call_tool(
        4,
        "noesis_jit_run",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("fn", JsonValue::from("checked_div")),
            (
                "args",
                JsonValue::Array(vec![JsonValue::Int(84), JsonValue::Int(0)]),
            ),
        ]),
    );
    assert_eq!(
        tool_json(&err_res)
            .get("result")
            .unwrap()
            .get("err")
            .unwrap()
            .as_u64(),
        Some(404)
    );

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_build_direct_llvm_ir_and_multi_target_cross_compile() {
    let tmp = unique_tmp_dir("build");
    let mut client = McpClient::spawn();
    client.initialize_newline();

    let src = "\
!N2
fn axpy %0:ro<f32> %1:mut<f32> %2:f32 -> void
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = min %3 %4
  for_range %6 0 %5
    %7:f32 = ld %0 %6
    %8:f32 = ld %1 %6
    %9:f32 = fma %2 %7 %8
    st %1 %6 %9
  end
  ret
end
";

    // 1. Direct LLVM IR preview without writing to disk
    let ir_resp = client.call_tool(
        2,
        "noesis_build",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("target", JsonValue::from("x86_64")),
        ]),
    );
    let ir_json = tool_json(&ir_resp);
    assert_eq!(ir_json.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(
        ir_json.get("target").unwrap().as_str(),
        Some("x86_64-pc-linux-gnu")
    );
    assert!(ir_json
        .get("llvm_ir_preview")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("define"));
    assert!(
        ir_json
            .get("eliminated_bounds_checks")
            .unwrap()
            .as_usize()
            .unwrap()
            >= 3
    );

    // 2. Cross-compile to AArch64 ELF object
    let arm_obj = tmp.join("axpy_arm64.o");
    let arm_resp = client.call_tool(
        3,
        "noesis_build",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("target", JsonValue::from("aarch64")),
            ("crate_type", JsonValue::from("obj")),
            (
                "output_path",
                JsonValue::from(arm_obj.to_string_lossy().as_ref()),
            ),
        ]),
    );
    let arm_json = tool_json(&arm_resp);
    assert_eq!(
        arm_json.get("target").unwrap().as_str(),
        Some("aarch64-unknown-linux-gnu")
    );
    assert!(arm_json.get("output_bytes").unwrap().as_usize().unwrap() > 100);
    assert!(arm_obj.exists());

    // 3. Cross-compile to WASM32 SIMD128 object
    let wasm_obj = tmp.join("axpy_wasm.o");
    let wasm_resp = client.call_tool(
        4,
        "noesis_build",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("target", JsonValue::from("wasm32")),
            ("crate_type", JsonValue::from("obj")),
            (
                "output_path",
                JsonValue::from(wasm_obj.to_string_lossy().as_ref()),
            ),
        ]),
    );
    let wasm_json = tool_json(&wasm_resp);
    assert_eq!(
        wasm_json.get("target").unwrap().as_str(),
        Some("wasm32-unknown-unknown")
    );
    assert!(wasm_json.get("output_bytes").unwrap().as_usize().unwrap() > 50);
    assert!(wasm_obj.exists());

    // 4. Native x86_64 shared library + Safe Rust & C bindings
    let so_path = tmp.join("libaxpy.so");
    let x86_resp = client.call_tool(
        5,
        "noesis_build",
        JsonValue::object([
            ("source", JsonValue::from(src)),
            ("target", JsonValue::from("x86_64")),
            ("crate_type", JsonValue::from("cdylib")),
            (
                "output_path",
                JsonValue::from(so_path.to_string_lossy().as_ref()),
            ),
            ("emit_bindings", JsonValue::Bool(true)),
        ]),
    );
    let x86_json = tool_json(&x86_resp);
    assert!(x86_json.get("output_bytes").unwrap().as_usize().unwrap() > 1000);
    assert!(x86_json
        .get("c_header")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("noesis_axpy"));
    assert!(x86_json
        .get("rust_ffi")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("pub fn axpy"));
    assert!(so_path.exists());

    client.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_tool_noesis_tune_converges_mse_on_n1_and_n2() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    // 1. Tune !N1 linear affine model y = w*x + b initialized at (0.5, 0.0) toward (3.0, -2.0)
    let n1_src = "!N1 1\n@ + * r0 0.5 0.0\n";
    let ds = JsonValue::object([
        (
            "inputs",
            JsonValue::Array(vec![
                JsonValue::Array(vec![JsonValue::from(-2.0)]),
                JsonValue::Array(vec![JsonValue::from(-1.0)]),
                JsonValue::Array(vec![JsonValue::from(0.0)]),
                JsonValue::Array(vec![JsonValue::from(1.0)]),
                JsonValue::Array(vec![JsonValue::from(2.0)]),
            ]),
        ),
        (
            "targets",
            JsonValue::Array(vec![
                JsonValue::Array(vec![JsonValue::from(-8.0)]),
                JsonValue::Array(vec![JsonValue::from(-5.0)]),
                JsonValue::Array(vec![JsonValue::from(-2.0)]),
                JsonValue::Array(vec![JsonValue::from(1.0)]),
                JsonValue::Array(vec![JsonValue::from(4.0)]),
            ]),
        ),
    ]);

    let tune_resp = client.call_tool(
        2,
        "noesis_tune",
        JsonValue::object([
            ("source", JsonValue::from(n1_src)),
            ("dataset", ds.clone()),
            ("strategy", JsonValue::from("hybrid")),
            ("iters", JsonValue::Int(200)),
            ("seed", JsonValue::Int(42)),
        ]),
    );
    let tune_json = tool_json(&tune_resp);
    assert_eq!(tune_json.get("ok").unwrap().as_bool(), Some(true));
    let init_loss = tune_json.get("initial_loss").unwrap().as_f64().unwrap();
    let final_loss = tune_json.get("final_loss").unwrap().as_f64().unwrap();
    assert!(
        final_loss < init_loss * 0.01 && final_loss < 1e-3,
        "expected MSE convergence: initial={init_loss}, final={final_loss}"
    );
    assert!(tune_json.get("evals").unwrap().as_usize().unwrap() > 0);
    assert!(tune_json.get("tuned_noe").unwrap().as_str().is_some());
    let noeb_hex = tune_json.get("noeb_hex").unwrap().as_str().unwrap();
    assert!(noeb_hex.starts_with("4e4f4502"));
    assert_eq!(
        noeb_hex.len(),
        tune_json.get("noeb_bytes").unwrap().as_usize().unwrap() * 2
    );
    // First 4 bytes `NOE\x02` determine the first 5 Base64 characters (`Tk9FA`, 30 bits)
    assert!(tune_json
        .get("noeb_base64")
        .unwrap()
        .as_str()
        .unwrap()
        .starts_with("Tk9FA"));

    // 2. Tune !N2 smooth parameterized kernel with AutoDiff
    let n2_src = "\
!N2
fn linear_fit %0:f64 -> f64
  %1:f64 = mul %0 0.5
  %2:f64 = add %1 0.0
  ret %2
end
";
    let tune_n2 = client.call_tool(
        3,
        "noesis_tune",
        JsonValue::object([
            ("source", JsonValue::from(n2_src)),
            ("dataset", ds),
            ("strategy", JsonValue::from("autodiff")),
            ("iters", JsonValue::Int(250)),
            ("learning_rate", JsonValue::from(0.1)),
            ("seed", JsonValue::Int(99)),
        ]),
    );
    let tune_n2_json = tool_json(&tune_n2);
    assert_eq!(tune_n2_json.get("ok").unwrap().as_bool(), Some(true));
    assert!(tune_n2_json.get("final_loss").unwrap().as_f64().unwrap() < 1e-3);
    assert_eq!(
        tune_n2_json.get("method").unwrap().as_str(),
        Some("autodiff")
    );

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_lens_projects_n2_and_n1_certificates() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    let n2_src = "\
!N2
fn sum_u64 %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    yield %4
  ret %2
end
";
    let n2_resp = client.call_tool(
        2,
        "noesis_lens",
        JsonValue::object([("source", JsonValue::from(n2_src))]),
    );
    let n2_json = tool_json(&n2_resp);
    assert_eq!(n2_json.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(n2_json.get("dialect").unwrap().as_str(), Some("!N2"));
    let report = n2_json.get("report").unwrap().as_str().unwrap();
    assert!(report.contains("sum_u64"));
    assert!(report.contains("BOUNDS") || report.contains("bounds") || report.contains("unsafe"));

    let n1_resp = client.call_tool(
        3,
        "noesis_lens",
        JsonValue::object([("path", JsonValue::from("examples/dex_pen_spin.noe"))]),
    );
    let n1_json = tool_json(&n1_resp);
    assert_eq!(n1_json.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(n1_json.get("dialect").unwrap().as_str(), Some("!N1"));
    assert!(!n1_json.get("report").unwrap().as_str().unwrap().is_empty());

    client.shutdown();
}

#[test]
fn mcp_tool_noesis_skills_formats_and_agents() {
    let mut client = McpClient::spawn();
    client.initialize_newline();

    // Default md
    let md_resp = client.call_tool(2, "noesis_skills", JsonValue::Object(BTreeMap::new()));
    assert_eq!(tool_text(&md_resp), SKILL_MD);

    // Compact
    let compact_resp = client.call_tool(
        3,
        "noesis_skills",
        JsonValue::object([("format", JsonValue::from("compact"))]),
    );
    let compact = tool_text(&compact_resp);
    assert!(compact.contains("# Noesis !N2 Spec"));
    assert!(compact.contains("SINGLE-BINARY WORKFLOW"));

    // JSON
    let json_resp = client.call_tool(
        4,
        "noesis_skills",
        JsonValue::object([("format", JsonValue::from("json"))]),
    );
    let desc = tool_json(&json_resp);
    assert_eq!(desc.get("name").unwrap().as_str(), Some("noesis"));
    assert_eq!(desc.get("version").unwrap().as_str(), Some(NOESIS_VERSION));
    assert_eq!(desc.get("skill_md").unwrap().as_str(), Some(SKILL_MD));
    assert!(desc
        .get("prompt_card")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("# Noesis !N2 Spec"));
    let mcp_cmd: Vec<&str> = desc
        .get("mcp_command")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(mcp_cmd, vec!["noesis", "mcp"]);

    // Cursor .mdc agent format
    let cursor_resp = client.call_tool(
        5,
        "noesis_skills",
        JsonValue::object([
            ("format", JsonValue::from("md")),
            ("agent", JsonValue::from("cursor")),
        ]),
    );
    let mdc = tool_text(&cursor_resp);
    assert!(mdc.contains("globs:"));
    assert!(mdc.contains("alwaysApply: false"));
    assert!(mdc.contains("Noesis"));

    client.shutdown();
}

// ===========================================================================
// 13–18. CLI Tests: `skills`, `skill`, `sills`, `mask --check-prefix`, `tune`
// ===========================================================================

#[test]
fn cli_noesis_skills_and_skill_alias_and_sills_typo_hint() {
    let out_skills = Command::new(noesis_bin())
        .arg("skills")
        .output()
        .expect("run `noesis skills`");
    assert!(out_skills.status.success());
    let stdout = String::from_utf8(out_skills.stdout).unwrap();
    assert_eq!(stdout, SKILL_MD);
    assert!(stdout.starts_with("---\nname: noesis\n"));

    let out_alias = Command::new(noesis_bin())
        .arg("skill")
        .output()
        .expect("run `noesis skill`");
    assert!(out_alias.status.success());
    assert_eq!(String::from_utf8(out_alias.stdout).unwrap(), SKILL_MD);

    let out_typo = Command::new(noesis_bin())
        .arg("sills")
        .output()
        .expect("run `noesis sills`");
    assert!(!out_typo.status.success());
    let stderr = String::from_utf8(out_typo.stderr).unwrap();
    assert!(
        stderr.contains("noesis skills"),
        "typo `sills` must hint `noesis skills`, got: {stderr}"
    );
}

#[test]
fn cli_noesis_skills_formats_compact_json_and_cursor() {
    let out_compact = Command::new(noesis_bin())
        .args(["skills", "--format", "compact"])
        .output()
        .expect("run `noesis skills --format compact`");
    assert!(out_compact.status.success());
    let compact = String::from_utf8(out_compact.stdout).unwrap();
    assert!(compact.contains("# Noesis !N2 Spec"));
    assert!(compact.len() < SKILL_MD.len());

    let out_json = Command::new(noesis_bin())
        .args(["skills", "--format=json"])
        .output()
        .expect("run `noesis skills --format=json`");
    assert!(out_json.status.success());
    let parsed = parse_json(String::from_utf8(out_json.stdout).unwrap().trim())
        .expect("`noesis skills --format json` must output strict JSON");
    assert_eq!(parsed.get("name").unwrap().as_str(), Some("noesis"));
    assert_eq!(
        parsed.get("version").unwrap().as_str(),
        Some(NOESIS_VERSION)
    );
    assert_eq!(parsed.get("skill_md").unwrap().as_str(), Some(SKILL_MD));

    let out_cursor = Command::new(noesis_bin())
        .args(["skills", "--agent", "cursor"])
        .output()
        .expect("run `noesis skills --agent cursor`");
    assert!(out_cursor.status.success());
    let mdc = String::from_utf8(out_cursor.stdout).unwrap();
    assert!(mdc.contains("alwaysApply: false"));
}

#[test]
fn cli_noesis_skills_install_all_and_single_agent() {
    let tmp_all = unique_tmp_dir("skills_install_all");
    let out = Command::new(noesis_bin())
        .args([
            "skills",
            "install",
            tmp_all.to_str().unwrap(),
            "--agent",
            "all",
        ])
        .output()
        .expect("run `noesis skills install <dir> --agent all`");
    assert!(
        out.status.success(),
        "install failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let claude = tmp_all.join(".claude/skills/noesis/SKILL.md");
    let codex = tmp_all.join(".codex/skills/noesis/SKILL.md");
    let cursor = tmp_all.join(".cursor/rules/noesis.mdc");
    let agy = tmp_all.join(".agent/skills/noesis/SKILL.md");

    assert_eq!(fs::read_to_string(&claude).unwrap(), SKILL_MD);
    assert_eq!(fs::read_to_string(&codex).unwrap(), SKILL_MD);
    assert_eq!(fs::read_to_string(&agy).unwrap(), SKILL_MD);
    let cursor_text = fs::read_to_string(&cursor).unwrap();
    assert!(cursor_text.contains("globs:"));
    assert!(cursor_text.contains("Noesis"));

    // Flag before directory + single agent
    let tmp_one = unique_tmp_dir("skills_install_claude");
    let out_one = Command::new(noesis_bin())
        .args([
            "skills",
            "install",
            "--agent=claude",
            tmp_one.to_str().unwrap(),
        ])
        .output()
        .expect("run single-agent install");
    assert!(out_one.status.success());
    assert!(tmp_one.join(".claude/skills/noesis/SKILL.md").exists());
    assert!(!tmp_one.join(".codex/skills/noesis/SKILL.md").exists());
    assert!(!tmp_one.join(".cursor/rules/noesis.mdc").exists());

    let _ = fs::remove_dir_all(&tmp_all);
    let _ = fs::remove_dir_all(&tmp_one);
}

#[test]
fn cli_noesis_mask_check_prefix_file_and_stdin() {
    let tmp = unique_tmp_dir("mask_cli");
    let prefix_path = tmp.join("partial.noe");
    let valid_prefix = "!N2\nfn f %0:ro<f32> %1:f32 -> f32\n  %2:usize = len %0\n  %3:f32 = add ";
    fs::write(&prefix_path, valid_prefix).unwrap();

    // 1. Valid prefix from file -> exit 0 + JSON state
    let out_file = Command::new(noesis_bin())
        .args(["mask", "--check-prefix", prefix_path.to_str().unwrap()])
        .output()
        .expect("run `noesis mask --check-prefix <file>`");
    assert!(out_file.status.success());
    let state = parse_json(String::from_utf8(out_file.stdout).unwrap().trim())
        .expect("valid JSON mask state");
    assert_eq!(
        state.get("phase").unwrap().as_str(),
        Some("in_function_body")
    );
    assert_eq!(state.get("complete").unwrap().as_bool(), Some(false));
    assert!(state.get("allowed").unwrap().as_object().is_some());

    // 2. Valid prefix from stdin (`-`) -> exit 0
    let mut child = Command::new(noesis_bin())
        .args(["mask", "--check-prefix", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn `noesis mask --check-prefix -`");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_prefix.as_bytes())
        .unwrap();
    let out_stdin = child.wait_with_output().unwrap();
    assert!(out_stdin.status.success());
    let stdin_state = parse_json(String::from_utf8(out_stdin.stdout).unwrap().trim()).unwrap();
    assert_eq!(
        stdin_state.get("current_function").unwrap().as_str(),
        Some("f")
    );

    // 3. Invalid prefix from stdin -> exit 1 + structured JSON error
    let mut bad_child = Command::new(noesis_bin())
        .args(["mask", "--check-prefix=-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn invalid mask check");
    bad_child
        .stdin
        .take()
        .unwrap()
        .write_all(b"!N2\nfn bad %0:ro<f32> %1:f32 -> f32\n  %2:f32 = add %99 1.0\n")
        .unwrap();
    let out_bad = bad_child.wait_with_output().unwrap();
    assert_eq!(out_bad.status.code(), Some(1));
    let err_json = parse_json(String::from_utf8(out_bad.stdout).unwrap().trim()).unwrap();
    assert_eq!(err_json.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        err_json.get("error").unwrap().get("kind").unwrap().as_str(),
        Some("UndefinedRegister")
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_noesis_tune_end_to_end_autodiff_and_cmaes() {
    let tmp = unique_tmp_dir("tune_cli");
    let mod_path = tmp.join("affine.noe");
    let ds_path = tmp.join("dataset.json");
    let out_noeb = tmp.join("tuned.noeb");
    let out_noe = tmp.join("tuned.noe");

    fs::write(&mod_path, "!N1 1\n@ + * r0 0.25 0.0\n").unwrap();
    fs::write(
        &ds_path,
        r#"{"inputs":[[-2.0],[-1.0],[0.0],[1.0],[2.0]],"targets":[[-5.0],[-3.0],[-1.0],[1.0],[3.0]]}"#,
    )
    .unwrap();

    // AutoDiff -> .noeb v2 with --json summary
    let out_ad = Command::new(noesis_bin())
        .args([
            "tune",
            mod_path.to_str().unwrap(),
            "--dataset",
            ds_path.to_str().unwrap(),
            "--strategy",
            "autodiff",
            "--iters",
            "200",
            "--seed",
            "7",
            "-o",
            out_noeb.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run `noesis tune` autodiff");
    assert!(
        out_ad.status.success(),
        "tune autodiff failed: {}",
        String::from_utf8_lossy(&out_ad.stderr)
    );
    let summary = parse_json(String::from_utf8(out_ad.stdout).unwrap().trim()).unwrap();
    assert_eq!(summary.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(summary.get("method").unwrap().as_str(), Some("autodiff"));
    assert!(
        summary.get("final_loss").unwrap().as_f64().unwrap() < 1e-3,
        "expected AutoDiff convergence: {}",
        summary.to_json_string()
    );
    let raw_noeb = fs::read(&out_noeb).expect("read tuned .noeb");
    let decoded = decode_noeb_v2(&raw_noeb).expect("tuned .noeb must decode cleanly");
    assert_eq!(
        decoded.structural_hash_hex(),
        summary.get("blake3").unwrap().as_str().unwrap()
    );

    // CMA-ES -> .noe text output
    let out_cma = Command::new(noesis_bin())
        .args([
            "tune",
            mod_path.to_str().unwrap(),
            "--dataset",
            ds_path.to_str().unwrap(),
            "--strategy=cmaes",
            "--iters=80",
            "--seed=11",
            "-o",
            out_noe.to_str().unwrap(),
        ])
        .output()
        .expect("run `noesis tune` cmaes");
    assert!(
        out_cma.status.success(),
        "tune cmaes failed: {}",
        String::from_utf8_lossy(&out_cma.stderr)
    );
    let stdout_cma = String::from_utf8(out_cma.stdout).unwrap();
    assert!(stdout_cma.contains("method=cma-es"));
    let tuned_src = fs::read_to_string(&out_noe).expect("read tuned .noe");
    parse_noe(&tuned_src).expect("tuned .noe must parse cleanly");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_help_lists_skills_mcp_tune_and_mask_check_prefix() {
    let out = Command::new(noesis_bin())
        .arg("--help")
        .output()
        .expect("run `noesis --help`");
    assert!(out.status.success());
    let help = String::from_utf8(out.stderr).unwrap();
    assert!(help.contains("noesis skills"));
    assert!(help.contains("noesis mcp"));
    assert!(help.contains("noesis tune"));
    assert!(help.contains("--check-prefix"));
}

// ===========================================================================
// 19 & 20. In-Process Transport Edge Cases & Malformed Header Handling
// ===========================================================================

#[test]
fn mcp_in_process_mixed_framing_blank_lines_and_silent_notifications() {
    let notif = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let ping1 = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let ping2 = r#"{"jsonrpc":"2.0","id":"two","method":"ping"}"#;

    let mut wire = String::new();
    wire.push_str("\n\r\n");
    wire.push_str(notif);
    wire.push('\n');
    wire.push_str(ping1);
    wire.push('\n');
    wire.push_str(&format!("Content-Length: {}\r\n\r\n{}", ping2.len(), ping2));

    let mut out_bytes = Vec::new();
    run_stdio_loop(wire.as_bytes(), &mut out_bytes).expect("run_stdio_loop must succeed");
    let out_str = String::from_utf8(out_bytes).unwrap();

    // First response is newline-framed for id=1
    let (first_line, rest) = out_str.split_once('\n').expect("first newline reply");
    let r1 = parse_json(first_line).unwrap();
    assert_eq!(r1.get("id").unwrap().as_i64(), Some(1));

    // Second response is Content-Length framed for id="two"
    assert!(
        rest.starts_with("Content-Length: "),
        "expected Content-Length response, got: {rest:?}"
    );
    let (_, body2) = rest.split_once("\r\n\r\n").expect("header separator");
    let r2 = parse_json(body2).unwrap();
    assert_eq!(r2.get("id").unwrap().as_str(), Some("two"));
}

#[test]
fn mcp_in_process_bad_content_length_returns_parse_error() {
    let bad_wire = "Content-Length: notanumber\r\n\r\n";
    let mut out_bytes = Vec::new();
    run_stdio_loop(bad_wire.as_bytes(), &mut out_bytes).expect("run_stdio_loop must handle error");
    let out_str = String::from_utf8(out_bytes).unwrap();
    let (_, body) = out_str
        .split_once("\r\n\r\n")
        .expect("framed error response");
    let resp = parse_json(body).unwrap();
    assert_eq!(
        resp.get("error").unwrap().get("code").unwrap().as_i64(),
        Some(ERR_PARSE_ERROR)
    );
}

fn cli_check(p: &std::path::Path, json: bool) -> std::process::Output {
    let mut cmd = Command::new(noesis_bin());
    cmd.arg("check").arg(p);
    if json {
        cmd.args(["--diag", "json"]);
    }
    cmd.output().expect("run noesis check")
}

fn report(o: &std::process::Output) -> JsonValue {
    parse_json(std::str::from_utf8(&o.stdout).unwrap()).unwrap()
}

fn valid_n3_project() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/m13_n3_check/main.noe")
}

#[test]
fn m13_cli_accepts_existing_n3_project() {
    let p = valid_n3_project();
    let h = cli_check(&p, false);
    let j = cli_check(&p, true);
    assert_eq!(h.status.code(), Some(0));
    assert_eq!(
        j.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&j.stdout)
    );
    let r = report(&j);
    assert_eq!(r.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
    assert_eq!(r.get("functions_verified").unwrap().as_usize(), Some(2));
    assert!(
        r.get("eliminated_bounds_checks")
            .unwrap()
            .as_usize()
            .unwrap()
            >= 2
    );
    assert!(r.get("diagnostics").unwrap().as_array().unwrap().is_empty());
}

fn bad_projects() -> Vec<(PathBuf, PathBuf, usize, &'static str)> {
    let cases = [
        (None, "main.noe", 3, "not found"),
        (Some(("helper.noe", "!N3\nfn probe() -> u64 {\n ret 0\n}\n")), "main.noe", 3, "private"),
        (Some(("helper.noe", "!N3\n// edge\nuse main entry\npub fn probe() -> u64 {\n ret 0\n}\n")), "helper.noe", 3, "cyclic"),
        (Some(("helper.noe", "!N3\n// malformed expression\npub fn probe() -> u64 {\n ret )\n}\n")), "helper.noe", 4, ""),
        (Some(("helper/mod.noe", "!N3\n// extra source line\npub fn probe(a: ro<u64>, i: usize) -> u64 {\n ret a[i]\n}\n")), "helper/mod.noe", 4, "bounds"),
    ];
    cases
        .into_iter()
        .map(|(dep, error_file, line, keyword)| {
            let dir = unique_tmp_dir("m13_bad_project");
            let entry = dir.join("main.noe");
            fs::write(
                &entry,
                "!N3\n// spacer\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n",
            )
            .unwrap();
            if let Some((file, contents)) = dep {
                let path = dir.join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(&path, contents).unwrap();
            }
            (entry, dir.join(error_file), line, keyword)
        })
        .collect()
}

#[test]
fn m13_cli_reports_original_import_locations() {
    for (entry, expected, line, keyword) in bad_projects() {
        let h = cli_check(&entry, false);
        let j = cli_check(&entry, true);
        assert_eq!((h.status.code(), j.status.code()), (Some(1), Some(1)));
        let r = report(&j);
        assert_eq!(r.get("ok").unwrap().as_bool(), Some(false));
        assert_eq!(r.get("path").unwrap().as_str(), expected.to_str());
        let ds = r.get("diagnostics").unwrap().as_array().unwrap();
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0].get("line").unwrap().as_usize(), Some(line), "{r:?}");
        assert!(
            ds[0]
                .get("message")
                .unwrap()
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains(keyword),
            "{r:?}"
        );
        if keyword == "bounds" || keyword.is_empty() {
            let code = if keyword == "bounds" {
                "E3001"
            } else {
                "E1001"
            };
            assert_eq!(ds[0].get("code").unwrap().as_str(), Some(code));
        }
        assert!(String::from_utf8_lossy(&h.stderr).contains(&format!(
            "{}:{}",
            expected.display(),
            line
        )));
        fs::remove_dir_all(entry.parent().unwrap()).unwrap();
    }
}

#[test]
fn m13_mcp_file_and_inline_boundaries() {
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 1;
    let mut call = |args: JsonValue| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", args))
    };
    let valid = valid_n3_project();
    let path_args =
        |p: &std::path::Path| JsonValue::object([("path", JsonValue::from(p.to_str().unwrap()))]);
    assert_eq!(call(path_args(&valid)), report(&cli_check(&valid, true)));
    for (entry, _, _, keyword) in bad_projects() {
        assert_eq!(call(path_args(&entry)), report(&cli_check(&entry, true)));
        if keyword == "bounds" {
            let p = JsonValue::from(entry.to_str().unwrap());
            let r = call(JsonValue::object([
                ("path", p),
                ("apply_patch", true.into()),
            ]));
            assert_eq!(r.get("patch_applied").unwrap().as_bool(), Some(false));
            assert!(r.get("patched_source").is_none());
        }
        fs::remove_dir_all(entry.parent().unwrap()).unwrap();
    }
    let inline = fs::read_to_string(&valid).unwrap();
    let r = call(JsonValue::object([
        ("source", inline.into()),
        ("path", JsonValue::from(valid.to_str().unwrap())),
    ]));
    assert_eq!(r.get("ok").unwrap().as_bool(), Some(false));
    let single = "!N3\nfn single() -> u64 {\n ret 0\n}\n";
    let r = call(JsonValue::object([
        ("source", single.into()),
        ("path", JsonValue::from(valid.to_str().unwrap())),
    ]));
    assert_eq!(r.get("functions_verified").unwrap().as_usize(), Some(1));

    // Lowered N2 edits cannot be applied to single-file N3 source either.
    let single_bad = "!N3\nfn probe(a: ro<u64>, i: usize) -> u64 {\n ret a[i]\n}\n";
    let r = call(JsonValue::object([
        ("source", single_bad.into()),
        ("apply_patch", true.into()),
    ]));
    assert_eq!(r.get("patch_applied").unwrap().as_bool(), Some(false));
    assert!(r.get("patched_source").is_none());
    client.shutdown();
}

#[test]
fn m13_composite_origin_entrypoints() {
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 10;
    let mut check = |args| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", args))
    };

    let main = "!N3\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n";
    for (file, spacer, line) in [
        ("helper.noe", "", 9),
        ("helper/mod.noe", "\n// extra spacer\n", 11),
    ] {
        let dir = unique_tmp_dir("m13_composite_origin");
        let entry = dir.join("main.noe");
        let helper = dir.join(file);
        fs::create_dir_all(helper.parent().unwrap()).unwrap();
        fs::write(&entry, main).unwrap();
        let template = format!(
            "!N3\nstruct Pair {{\n    x: u64,\n    y: u64,\n}}\n\n\
             // Keep this spacer to distinguish generated and original positions.\n{spacer}\
             pub fn probe(a: ro<u64>, i: usize) -> u64 {{\n    ret a[i]\n}}\n"
        );
        let path = JsonValue::from(entry.to_str().unwrap());
        for valid in [false, true] {
            let source = if valid {
                template.replace("ret a[i]", "ret 0")
            } else {
                template.clone()
            };
            fs::write(&helper, &source).unwrap();
            let h = cli_check(&entry, false);
            let j = cli_check(&entry, true);
            let exit = Some(i32::from(!valid));
            assert_eq!((h.status.code(), j.status.code()), (exit, exit));
            let r = report(&j);
            assert_eq!(check(JsonValue::object([("path", path.clone())])), r);
            assert_eq!(r.get("ok").unwrap().as_bool(), Some(valid));
            assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
            let ds = r.get("diagnostics").unwrap().as_array().unwrap();
            if valid {
                assert_eq!(r.get("functions_verified").unwrap().as_usize(), Some(2));
                assert!(ds.is_empty());
            } else {
                assert_eq!(r.get("path").unwrap().as_str(), helper.to_str());
                assert_eq!(ds.len(), 1);
                assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E3001"));
                let patched = check(JsonValue::object([
                    ("path", path.clone()),
                    ("apply_patch", true.into()),
                ]));
                assert_eq!(patched.get("patch_applied").unwrap().as_bool(), Some(false));
                assert!(patched.get("patched_source").is_none());
                let stderr = String::from_utf8(h.stderr).unwrap();
                let location = format!("{}:{line}:", helper.display());
                assert_eq!(
                    (
                        stderr.contains(&location),
                        ds[0].get("line").unwrap().as_usize()
                    ),
                    (true, Some(line)),
                    "expected {location} in human/JSON/MCP; stderr={stderr}; report={r:?}"
                );
            }
            assert_eq!(fs::read_to_string(&entry).unwrap(), main);
            assert_eq!(fs::read_to_string(&helper).unwrap(), source);
        }
        fs::remove_dir_all(dir).unwrap();
    }
    client.shutdown();
}

#[test]
fn m13_locationless_frontend_failure_has_no_fabricated_line() {
    // The existing async frontend emits this structured EOF error without an
    // origin. File-backed and inline reports must preserve that absence.
    let source = "!N3\n\n// truncated return type\nasync fn probe() ->";
    let err = noesis::sys::frontend::n3::lower_n3_to_n2_with_map(source).unwrap_err();
    assert_eq!(err.line, None);
    assert!(err.message.contains("end of file"));
    let dir = unique_tmp_dir("m13_locationless_frontend");
    let entry = dir.join("main.noe");
    fs::write(&entry, source).unwrap();
    let h = cli_check(&entry, false);
    let j = cli_check(&entry, true);
    assert_eq!((h.status.code(), j.status.code()), (Some(1), Some(1)));
    let r = report(&j);
    assert_eq!(r.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
    assert_eq!(r.get("path").unwrap().as_str(), entry.to_str());
    let ds = r.get("diagnostics").unwrap().as_array().unwrap();
    assert_eq!(ds.len(), 1);
    assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E1001"));
    let mut client = McpClient::spawn();
    client.initialize_newline();
    for (id, args) in [
        (
            10,
            JsonValue::object([("path", entry.to_str().unwrap().into())]),
        ),
        (
            11,
            JsonValue::object([
                ("path", entry.to_str().unwrap().into()),
                ("source", source.into()),
            ]),
        ),
    ] {
        assert_eq!(tool_json(&client.call_tool(id, "noesis_check", args)), r);
    }
    client.shutdown();
    let stderr = String::from_utf8(h.stderr).unwrap();
    assert_eq!(
        (
            ds[0].get("line"),
            stderr.contains(&format!("{}: E1001:", entry.display()))
        ),
        (Some(&JsonValue::Null), true),
        "stderr={stderr}; report={r:?}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_raii_origin_entrypoints() {
    let template = include_str!("fixtures/m13_raii_origins/solo.noe");
    let dir = unique_tmp_dir("m13_raii_origin");
    let entry = dir.join("main.noe");
    let path = JsonValue::from(entry.to_str().unwrap());
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 10;
    let mut call = |args| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", JsonValue::object(args)))
    };
    for (prefix, line) in [("", 8), ("// leading comment\n\n", 10)] {
        for valid in [true, false] {
            let mut src = format!("{prefix}{template}");
            if valid {
                src = src.replace("ret a[i]", "ret 0");
            }
            fs::write(&entry, &src).unwrap();
            let h = cli_check(&entry, false);
            let j = cli_check(&entry, true);
            let exit = Some(i32::from(!valid));
            assert_eq!((h.status.code(), j.status.code()), (exit, exit));
            let r = report(&j);
            for inline in [false, true] {
                let mut args = vec![("path", path.clone())];
                if inline {
                    args.push(("source", JsonValue::from(src.as_str())));
                }
                assert_eq!(call(args.clone()), r);
                if !valid {
                    args.push(("apply_patch", true.into()));
                    let checked = call(args);
                    assert_eq!(checked.get("patch_applied").unwrap().as_bool(), Some(false));
                    assert!(checked.get("patched_source").is_none());
                }
            }
            assert_eq!(fs::read_to_string(&entry).unwrap(), src);
            assert_eq!(r.get("path").unwrap().as_str(), entry.to_str());
            assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
            assert_eq!(r.get("ok").unwrap().as_bool(), Some(valid));
            let ds = r.get("diagnostics").unwrap().as_array().unwrap();
            if valid {
                assert!(ds.is_empty());
                assert_eq!(r.get("functions_verified").unwrap().as_usize(), Some(3));
            } else {
                assert_eq!(ds.len(), 1);
                assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E3001"));
                let msg = ds[0].get("message").unwrap().as_str().unwrap();
                assert!(msg.contains("UNPROVEN BOUNDS"), "{msg}");
                let stderr = String::from_utf8(h.stderr).unwrap();
                let location = format!("{}:{line}:", entry.display());
                assert_eq!(
                    (
                        stderr.contains(&location),
                        ds[0].get("line").unwrap().as_usize()
                    ),
                    (true, Some(line)),
                    "{stderr}"
                );
            }
        }
    }
    client.shutdown();
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_raii_async_control() {
    let async_src = include_str!("fixtures/m13_raii_origins/async.noe");
    let pure_async = format!("{async_src}\n// source-coordinate probe\npub fn probe(a: ro<u64>, i: usize) -> u64 {{\n    ret a[i]\n}}\n");
    check_m13_async_probe(&pure_async, true, 25, 6, 86);
}

#[test]
fn m13_raii_mixed_async_control() {
    let solo = include_str!("fixtures/m13_raii_origins/solo.noe");
    let sync = solo.strip_prefix("!N3\n").unwrap();
    let async_src = include_str!("fixtures/m13_raii_origins/async.noe");
    let mixed = format!("{async_src}\n{sync}");
    let lowered = noesis::sys::frontend::n3::lower_n3_to_n2_with_map(&mixed).unwrap();
    assert_eq!(
        lowered.n2_source,
        include_str!("fixtures/m13_raii_origins/mixed.n2")
    );
    check_m13_async_probe(&mixed, false, 29, 7, 87);
}

fn check_m13_async_probe(src: &str, linked: bool, line: usize, functions: usize, checks: usize) {
    let dir = unique_tmp_dir("m13_async_control");
    let entry = dir.join("main.noe");
    let probe = if linked {
        fs::write(
            &entry,
            "!N3\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n",
        )
        .unwrap();
        dir.join("helper.noe")
    } else {
        entry.clone()
    };
    assert_eq!(src.lines().nth(line - 1).unwrap().trim(), "ret a[i]");
    let mut client = McpClient::spawn();
    client.initialize_newline();
    for valid in [true, false] {
        let source = if valid {
            src.replace("ret a[i]", "ret 0")
        } else {
            src.to_owned()
        };
        fs::write(&probe, &source).unwrap();
        let h = cli_check(&entry, false);
        let j = cli_check(&entry, true);
        let exit = Some(i32::from(!valid));
        assert_eq!((h.status.code(), j.status.code()), (exit, exit));
        let r = report(&j);
        let args = JsonValue::object([("path", JsonValue::from(entry.to_str().unwrap()))]);
        assert_eq!(
            tool_json(&client.call_tool(10 + i64::from(valid), "noesis_check", args)),
            r
        );
        assert_eq!(r.get("ok").unwrap().as_bool(), Some(valid));
        let ds = r.get("diagnostics").unwrap().as_array().unwrap();
        if valid {
            assert!(ds.is_empty());
            assert_eq!(
                r.get("functions_verified").unwrap().as_usize(),
                Some(functions)
            );
            assert_eq!(
                r.get("eliminated_bounds_checks").unwrap().as_usize(),
                Some(checks)
            );
        } else {
            assert_eq!(r.get("path").unwrap().as_str(), probe.to_str());
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E3001"));
            assert_eq!(ds[0].get("line").unwrap().as_usize(), Some(line));
            assert!(ds[0]
                .get("message")
                .unwrap()
                .as_str()
                .unwrap()
                .contains("UNPROVEN BOUNDS"));
            assert!(String::from_utf8_lossy(&h.stderr)
                .contains(&format!("{}:{line}:", probe.display())));
        }
    }
    client.shutdown();
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_linked_raii_extern_entrypoints() {
    let helper =
        include_str!("fixtures/m13_raii_origins/solo.noe").replace("fn probe", "pub fn probe");
    let main = "!N3\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n";
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 10;
    let mut call = |args| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", JsonValue::object(args)))
    };
    let mut failures = Vec::new();
    for file in ["helper.noe", "helper/mod.noe"] {
        let dir = unique_tmp_dir("m13_linked_raii");
        let entry = dir.join("main.noe");
        let dep = dir.join(file);
        fs::create_dir_all(dep.parent().unwrap()).unwrap();
        fs::write(&entry, main).unwrap();
        let path = JsonValue::from(entry.to_str().unwrap());
        // A display path is not file authority. Establish the inline-only result
        // before the dependency exists, then compare it after every dependency edit.
        let inline_args = vec![("source", main.into()), ("path", path.clone())];
        let inline = call(inline_args.clone());
        assert_eq!(inline.get("ok").unwrap().as_bool(), Some(false));
        assert_eq!(inline.get("path").unwrap().as_str(), entry.to_str());
        let ds = inline.get("diagnostics").unwrap().as_array().unwrap();
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E1001"));
        assert_eq!(ds[0].get("phase").unwrap().as_str(), Some("parse"));
        assert_eq!(ds[0].get("line").unwrap().as_usize(), Some(2));
        let message = ds[0].get("message").unwrap().as_str().unwrap();
        let unresolved_import = "unexpected top-level token `use`";
        assert!(message.contains(unresolved_import), "{message}");
        for (extra, line) in [("", 8), ("// padding\n\n", 10)] {
            for valid in [true, false] {
                let stmt = if valid { "ret 0" } else { "ret a[i]" };
                let src = helper.replace("    ret a[i]", &format!("{extra}    {stmt}"));
                assert_eq!(src.lines().nth(line - 1).unwrap().trim(), stmt);
                fs::write(&dep, &src).unwrap();
                let human = cli_check(&entry, false);
                let json = cli_check(&entry, true);
                let r = report(&json);
                let args = vec![("path", path.clone())];
                assert_eq!(call(args.clone()), r);
                assert_eq!(call(inline_args.clone()), inline);
                let ds = r.get("diagnostics").unwrap().as_array().unwrap();
                let matches_result = if valid {
                    ds.is_empty()
                        && r.get("path").unwrap().as_str() == entry.to_str()
                        && r.get("functions_verified").unwrap().as_usize() == Some(4)
                        && String::from_utf8_lossy(&human.stdout).contains("4 function(s) verified")
                } else {
                    let mut args = args;
                    args.push(("apply_patch", true.into()));
                    let checked = call(args);
                    assert_eq!(checked.get("patch_applied").unwrap().as_bool(), Some(false));
                    assert!(checked.get("patched_source").is_none());
                    r.get("path").unwrap().as_str() == dep.to_str()
                        && ds.len() == 1
                        && ds[0].get("phase").unwrap().as_str() == Some("prover")
                        && ds[0].get("code").unwrap().as_str() == Some("E3001")
                        && ds[0].get("line").unwrap().as_usize() == Some(line)
                        && ds[0]
                            .get("message")
                            .unwrap()
                            .as_str()
                            .is_some_and(|m| m.contains("UNPROVEN BOUNDS") && m.contains("access"))
                        && String::from_utf8_lossy(&human.stderr)
                            .contains(&format!("{}:{line}: E3001", dep.display()))
                };
                let exit = Some(i32::from(!valid));
                if !matches_result
                    || (human.status.code(), json.status.code()) != (exit, exit)
                    || r.get("dialect").unwrap().as_str() != Some("!N3")
                    || r.get("ok").unwrap().as_bool() != Some(valid)
                {
                    failures.push(format!(
                        "{file} line {line} valid={valid}: human={:?} json={:?} {}",
                        human.status.code(),
                        json.status.code(),
                        String::from_utf8_lossy(&json.stdout)
                    ));
                }
                assert_eq!(fs::read_to_string(&entry).unwrap(), main);
                assert_eq!(fs::read_to_string(&dep).unwrap(), src);
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
    client.shutdown();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[path = "fixtures/m13_scalar_match/cases.rs"]
mod scalar_match_cases;

#[test]
fn m13_scalar_match_arm_entrypoints() {
    use scalar_match_cases::{cases, recursive_cases, Fault};

    let dir = unique_tmp_dir("m13_scalar_match");
    let entry = dir.join("main.noe");
    let path = JsonValue::from(entry.to_str().unwrap());
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 10;
    let mut call = |args| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", JsonValue::object(args)))
    };
    let mut wrong = Vec::new();
    for case in cases().into_iter().chain(recursive_cases()) {
        let bytes = case.source.as_bytes();
        fs::write(&entry, bytes).unwrap();
        let h = cli_check(&entry, false);
        let j = cli_check(&entry, true);
        let valid = case.fault.is_none();
        let exit = Some(i32::from(!valid));
        assert_eq!(
            (h.status.code(), j.status.code()),
            (exit, exit),
            "{}",
            case.name
        );
        let r = report(&j);
        assert_eq!(r.get("ok").unwrap().as_bool(), Some(valid));
        assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
        assert_eq!(r.get("path").unwrap().as_str(), entry.to_str());
        for inline in [false, true] {
            let mut args = vec![("path", path.clone())];
            if inline {
                args.push(("source", case.source.as_str().into()));
            }
            assert_eq!(call(args.clone()), r, "{}", case.name);
            if !valid {
                args.push(("apply_patch", true.into()));
                let patched = call(args);
                assert_eq!(patched.get("patch_applied").unwrap().as_bool(), Some(false));
                assert!(patched.get("patched_source").is_none());
            }
        }
        assert_eq!(fs::read(&entry).unwrap(), bytes);
        if let Some(snapshot) = case.snapshot {
            let lower = Command::new(noesis_bin())
                .arg("lower")
                .arg(&entry)
                .output()
                .unwrap();
            assert!(lower.status.success(), "{}", case.name);
            assert_eq!(lower.stdout, snapshot.as_bytes(), "{}", case.name);
        }

        let ds = r.get("diagnostics").unwrap().as_array().unwrap();
        if let Some(fault) = case.fault {
            let (code, phase, keyword) = match fault {
                Fault::Bounds => ("E3001", "prover", "UNPROVEN BOUNDS"),
                Fault::Unreachable => ("E1001", "parse", "unreachable match arm after wildcard"),
            };
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].get("code").unwrap().as_str(), Some(code));
            assert_eq!(ds[0].get("phase").unwrap().as_str(), Some(phase));
            assert!(ds[0]
                .get("message")
                .unwrap()
                .as_str()
                .unwrap()
                .contains(keyword));
            assert_eq!(
                case.source.lines().nth(case.line - 1).unwrap().trim(),
                case.target.trim()
            );
            let stderr = String::from_utf8(h.stderr).unwrap();
            let location = format!("{}:{}:", entry.display(), case.line);
            let actual = ds[0].get("line").unwrap().as_usize();
            println!(
                "{}: actual={actual:?} expected={}; stderr={stderr}",
                case.name, case.line
            );
            if actual != Some(case.line) || !stderr.contains(&location) {
                wrong.push((case.name, actual, case.line));
            }
        } else {
            assert!(ds.is_empty());
            assert_eq!(
                r.get("functions_verified").unwrap().as_usize(),
                Some(case.functions)
            );
            assert_eq!(
                r.get("eliminated_bounds_checks").unwrap().as_usize(),
                Some(case.checks)
            );
        }
    }
    client.shutdown();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        wrong.is_empty(),
        "incorrect original CLI/MCP arm locations: {wrong:?}"
    );
}

#[test]
fn m13_linked_raii_scalar_origin_entrypoints() {
    use scalar_match_cases::{cases, Fault};

    let main = "!N3\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n";
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 100;
    let mut call = |args| {
        id += 1;
        tool_json(&client.call_tool(id, "noesis_check", JsonValue::object(args)))
    };
    for file in ["helper.noe", "helper/mod.noe"] {
        let dir = unique_tmp_dir("m13_linked_scalar");
        let entry = dir.join("main.noe");
        let dep = dir.join(file);
        fs::create_dir_all(dep.parent().unwrap()).unwrap();
        fs::write(&entry, main).unwrap();
        let path = JsonValue::from(entry.to_str().unwrap());
        let inline_args = vec![("path", path.clone()), ("source", main.into())];
        let inline = call(inline_args.clone());
        assert_eq!(inline.get("ok").unwrap().as_bool(), Some(false));
        for case in cases()
            .into_iter()
            .filter(|c| c.name.starts_with("raii=true/"))
        {
            let src = case.source.replace("fn probe", "pub fn probe");
            assert_eq!(
                src.lines().nth(case.line - 1).unwrap().trim(),
                case.target.trim()
            );
            fs::write(&dep, &src).unwrap();
            let human = cli_check(&entry, false);
            let json = cli_check(&entry, true);
            let exit = Some(i32::from(case.fault.is_some()));
            assert_eq!(
                (human.status.code(), json.status.code()),
                (exit, exit),
                "{}",
                case.name
            );
            let r = report(&json);
            let mut args = vec![("path", path.clone())];
            assert_eq!(call(args.clone()), r);
            assert_eq!(call(inline_args.clone()), inline);
            assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
            assert_eq!(r.get("ok").unwrap().as_bool(), Some(case.fault.is_none()));
            let ds = r.get("diagnostics").unwrap().as_array().unwrap();
            if let Some(fault) = case.fault {
                let (code, phase, keyword) = match fault {
                    Fault::Bounds => ("E3001", "prover", "UNPROVEN BOUNDS"),
                    Fault::Unreachable => {
                        ("E1001", "parse", "unreachable match arm after wildcard")
                    }
                };
                assert_eq!(r.get("path").unwrap().as_str(), dep.to_str());
                assert_eq!(ds.len(), 1);
                assert_eq!(ds[0].get("code").unwrap().as_str(), Some(code));
                assert_eq!(ds[0].get("phase").unwrap().as_str(), Some(phase));
                assert_eq!(ds[0].get("line").unwrap().as_usize(), Some(case.line));
                assert!(ds[0]
                    .get("message")
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .contains(keyword));
                assert!(String::from_utf8_lossy(&human.stderr).contains(&format!(
                    "{}:{}: {code}",
                    dep.display(),
                    case.line
                )));
                args.push(("apply_patch", true.into()));
                let checked = call(args);
                assert_eq!(checked.get("patch_applied").unwrap().as_bool(), Some(false));
                assert!(checked.get("patched_source").is_none());
            } else {
                assert!(ds.is_empty());
                assert_eq!(r.get("path").unwrap().as_str(), entry.to_str());
                assert_eq!(
                    r.get("functions_verified").unwrap().as_usize(),
                    Some(case.functions + 1)
                );
                assert_eq!(
                    r.get("eliminated_bounds_checks").unwrap().as_usize(),
                    Some(case.checks)
                );
            }
            assert_eq!(fs::read(&dep).unwrap(), src.as_bytes());
            assert_eq!(fs::read(&entry).unwrap(), main.as_bytes());
            println!(
                "{file}/{}: {}",
                case.name,
                String::from_utf8_lossy(&json.stdout)
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }
    client.shutdown();
}

#[test]
fn m13_matrix_legacy_typed_extern_does_not_authorize_mapped_check() {
    use noesis::release_matrix::target::lower_matrix_file_to_nir;

    let main = "!N3\nuse helper probe\npub fn entry() -> u64 {\n ret 0\n}\n";
    let n3 = "!N3\nextern fn external_value(x: i64) -> i64\npub fn probe() -> u64 {\n ret 0\n}\n";
    let n2 = "!N2\nextern fn external_value i64 -> i64\npub fn probe -> u64\n ret 0\nend\n";
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let mut id = 200;
    for file in ["helper.noe", "helper/mod.noe"] {
        let dir = unique_tmp_dir("m13_matrix_extern_scope");
        let entry = dir.join("main.noe");
        let dep = dir.join(file);
        fs::create_dir_all(dep.parent().unwrap()).unwrap();
        fs::write(&entry, main).unwrap();
        for src in [n3, n2] {
            fs::write(&dep, src).unwrap();
            let nir = lower_matrix_file_to_nir(&entry).expect("legacy verified matrix extern");
            assert!(nir.extern_fn("external_value").is_some());
            assert!(nir.extern_fn("helper__external_value").is_none());
            let human = cli_check(&entry, false);
            let json = cli_check(&entry, true);
            assert_eq!(
                (human.status.code(), json.status.code()),
                (Some(1), Some(1))
            );
            let r = report(&json);
            assert_eq!(r.get("path").unwrap().as_str(), dep.to_str());
            assert_eq!(r.get("ok").unwrap().as_bool(), Some(false));
            let ds = r.get("diagnostics").unwrap().as_array().unwrap();
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].get("code").unwrap().as_str(), Some("E1001"));
            assert_eq!(ds[0].get("phase").unwrap().as_str(), Some("parse"));
            assert_eq!(ds[0].get("line").unwrap().as_usize(), Some(2));
            assert!(ds[0]
                .get("message")
                .unwrap()
                .as_str()
                .unwrap()
                .contains("extern"));
            assert!(String::from_utf8_lossy(&human.stderr)
                .contains(&format!("{}:2: E1001", dep.display())));
            id += 1;
            let args = JsonValue::object([("path", entry.to_str().unwrap().into())]);
            assert_eq!(tool_json(&client.call_tool(id, "noesis_check", args)), r);
            assert_eq!(fs::read(&dep).unwrap(), src.as_bytes());
            println!(
                "matrix retains legacy ABI symbol, mapped checker rejects {file}: {}",
                String::from_utf8_lossy(&json.stdout)
            );
        }
        let bad = n3
            .replace("probe() -> u64", "probe(a: ro<u64>, i: usize) -> u64")
            .replace("ret 0", "ret a[i]");
        fs::write(&dep, bad).unwrap();
        let err = lower_matrix_file_to_nir(&entry).unwrap_err().to_string();
        assert!(err.contains("UNPROVEN BOUNDS"), "{err}");
        let matrix = Command::new(noesis_bin())
            .arg("matrix")
            .arg(&entry)
            .arg("--json")
            .env("PATH", "")
            .output()
            .unwrap();
        assert!(!matrix.status.success());
        assert!(matrix.stdout.is_empty());
        let stderr = String::from_utf8(matrix.stderr).unwrap();
        assert!(
            stderr.contains("UNPROVEN BOUNDS") && !stderr.contains("Clang driver"),
            "{stderr}"
        );
        fs::remove_dir_all(dir).unwrap();
    }
    client.shutdown();
}

const SOURCE_BOUNDS: &str =
    "!N3\nfn probe(buf: ro<u64>, i: usize) -> u64 {\n    ret buf[i + 1 + 2 + 3]\n}\n";
const SOURCE_IMPORT: &str = "!N3\nuse helper probe\nfn entry() -> u64 { ret 0 }\n";

// Exercise the real renderers and transports, including attempts to apply an edit.
fn source_error(
    entry: &std::path::Path,
    origin: &std::path::Path,
    line: usize,
    code: &str,
    inline: bool,
) -> (JsonValue, String) {
    let human = cli_check(entry, false);
    let json = cli_check(entry, true);
    assert_eq!(
        (human.status.code(), json.status.code()),
        (Some(1), Some(1))
    );
    let stderr = String::from_utf8(human.stderr).unwrap();
    assert!(
        stderr.contains(&format!("{}:{line}: {code}", origin.display())),
        "{stderr}"
    );
    let r = report(&json);
    assert_eq!(r.get("dialect").unwrap().as_str(), Some("!N3"));
    assert_eq!(r.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(r.get("path").unwrap().as_str(), origin.to_str());
    let [d] = r.get("diagnostics").unwrap().as_array().unwrap() else {
        panic!("{r:?}")
    };
    assert_eq!(d.get("line").unwrap().as_usize(), Some(line));
    assert_eq!(d.get("code").unwrap().as_str(), Some(code));
    assert_eq!(d.get("severity").unwrap().as_str(), Some("error"));
    assert_eq!(
        d.get("phase").unwrap().as_str(),
        Some(if code == "E3001" { "prover" } else { "parse" })
    );
    let entry_text = fs::read_to_string(entry).unwrap();
    let origin_text = fs::read_to_string(origin).unwrap();
    let mut client = McpClient::spawn();
    client.initialize_newline();
    for mode in 0..=i64::from(inline) {
        let mut args = vec![("path", entry.to_str().unwrap().into())];
        if mode == 1 {
            args.push(("source", entry_text.as_str().into()));
        }
        assert_eq!(
            tool_json(&client.call_tool(
                10 + mode,
                "noesis_check",
                JsonValue::object(args.clone())
            )),
            r
        );
        args.push(("apply_patch", true.into()));
        let attempted =
            tool_json(&client.call_tool(20 + mode, "noesis_check", JsonValue::object(args)));
        assert_eq!(attempted.get("diagnostics"), r.get("diagnostics"));
        assert_eq!(
            attempted.get("patch_applied").unwrap().as_bool(),
            Some(false)
        );
        assert!(
            attempted.get("patched_source").is_none() && attempted.get("patched_check").is_none()
        );
    }
    client.shutdown();
    assert_eq!(fs::read_to_string(entry).unwrap(), entry_text);
    assert_eq!(fs::read_to_string(origin).unwrap(), origin_text);
    (d.clone(), stderr)
}

fn source_advice(d: &JsonValue, human: &str) -> String {
    let message = d.get("message").unwrap().as_str().unwrap();
    let hint = d.get("hint").unwrap().as_str().unwrap();
    assert!(!hint.is_empty());
    let template = d.get("fix_template").unwrap().as_str().unwrap_or("");
    let advice = format!("{human}\n{message}\n{hint}\n{template}");
    for internal in [
        "%",
        "Reg(",
        "noesis mask",
        "!N2",
        "guard <=",
        "lhs_operand",
        "for_range",
        "zero brackets",
        "~...",
    ] {
        assert!(
            !advice.contains(internal),
            "not original-source guidance: {advice}"
        );
    }
    advice
}

fn assert_source_bounds(d: &JsonValue, human: &str) {
    assert_eq!(
        d.get("patch"),
        Some(&JsonValue::Null),
        "a lowered edit cannot patch source: {d:?}"
    );
    let evidence = d.get("witness").unwrap();
    let index = evidence.get("%4").unwrap().as_i64().unwrap();
    let length = evidence.get("len(%0)").unwrap().as_i64().unwrap();
    assert!(index >= length, "real bounds witness: {evidence:?}");
    let advice = source_advice(d, human);
    assert!(
        human.contains("UNPROVEN BOUNDS") && human.contains("access"),
        "{human}"
    );
    assert!(
        advice.contains("index") && advice.contains("length"),
        "{advice}"
    );
    assert!(
        advice.contains("lowered") && advice.contains("witness") && advice.contains("execution"),
        "{advice}"
    );
}

#[test]
fn m13_source_bounds_does_not_offer_lowered_edit() {
    let dir = unique_tmp_dir("source_bounds");
    let entry = dir.join("main.noe");
    for (spacer, line) in [("", 3), ("// inserted comment\n\n", 5)] {
        fs::write(
            &entry,
            SOURCE_BOUNDS.replace("    ret", &format!("{spacer}    ret")),
        )
        .unwrap();
        let (d, human) = source_error(&entry, &entry, line, "E3001", true);
        assert_source_bounds(&d, &human);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_bounds_imported_access_has_source_advice() {
    let dir = unique_tmp_dir("source_imported_bounds");
    let entry = dir.join("main.noe");
    let dep = dir.join("helper.noe");
    fs::write(&entry, SOURCE_IMPORT).unwrap();
    fs::write(
        &dep,
        SOURCE_BOUNDS.replace("fn probe", "// public entry\npub fn probe"),
    )
    .unwrap();
    let (d, human) = source_error(&entry, &dep, 4, "E3001", false);
    assert_source_bounds(&d, &human);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_frontend_syntax_retains_reason() {
    let dir = unique_tmp_dir("source_syntax");
    let entry = dir.join("main.noe");
    fs::write(
        &entry,
        "!N3\nfn choose(flag: bool) -> i64 {\n var d: i64 = if flag { 1 } else { 2 }\n ret d\n}\n",
    )
    .unwrap();
    let (d, human) = source_error(&entry, &entry, 3, "E1001", true);
    assert!(
        human.contains("unexpected token") && human.contains("expression"),
        "{human}"
    );
    source_advice(&d, &human);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_guard_error_is_not_a_lowered_parser_recipe() {
    let dir = unique_tmp_dir("source_guard");
    let entry = dir.join("main.noe");
    fs::write(
        &entry,
        "!N3\nfn probe(buf: ro<u64>, i: usize) -> u64 {\n guard i < #buf\n ret buf[i]\n}\n",
    )
    .unwrap();
    let (d, human) = source_error(&entry, &entry, 3, "E1001", true);
    assert!(human.contains("guard"), "{human}");
    source_advice(&d, &human);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_unknown_parameter_type_retains_reason() {
    let dir = unique_tmp_dir("source_type");
    let entry = dir.join("main.noe");
    fs::write(&entry, "!N3\nfn probe(x: wobble) -> i64 { ret 0 }\n").unwrap();
    let (d, human) = source_error(&entry, &entry, 2, "E1001", true);
    assert!(
        human.contains("unknown parameter type") && human.contains("wobble"),
        "{human}"
    );
    source_advice(&d, &human);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_inline_import_never_reads_a_dependency() {
    let dir = unique_tmp_dir("source_inline_import");
    let entry = dir.join("main.noe");
    fs::write(&entry, SOURCE_IMPORT).unwrap();
    let (missing, human) = source_error(&entry, &entry, 2, "E1001", false);
    assert!(
        human.contains("helper") && human.contains("not found"),
        "{human}"
    );
    let mut client = McpClient::spawn();
    client.initialize_newline();
    let args = || {
        JsonValue::object([
            ("path", entry.to_str().unwrap().into()),
            ("source", SOURCE_IMPORT.into()),
        ])
    };
    let absent = tool_json(&client.call_tool(10, "noesis_check", args()));
    fs::write(
        dir.join("helper.noe"),
        "!N3\npub fn probe() -> u64 { ret 0 }\n",
    )
    .unwrap();
    assert!(cli_check(&entry, false).status.success());
    assert_eq!(
        tool_json(&client.call_tool(11, "noesis_check", args())),
        absent
    );
    client.shutdown();
    let d = &absent.get("diagnostics").unwrap().as_array().unwrap()[0];
    assert_eq!(absent.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(absent.get("path").unwrap().as_str(), entry.to_str());
    assert_eq!(d.get("line").unwrap().as_usize(), Some(2));
    assert_eq!(d.get("code").unwrap().as_str(), Some("E1001"));
    assert!(d
        .get("message")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("unexpected top-level token `use`"));
    let advice = source_advice(d, "");
    assert!(
        advice.contains("inline") && advice.contains("file"),
        "{advice}"
    );
    source_advice(&missing, &human);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_native_dialect_and_guarded_controls() {
    let dir = unique_tmp_dir("source_controls");
    let entry = dir.join("main.noe");
    fs::write(
        &entry,
        "!N3\nfn probe(buf: ro<u64>, i: usize) -> u64 {\n if i < #buf { ret buf[i] }\n ret 0\n}\n",
    )
    .unwrap();
    let valid = cli_check(&entry, true);
    assert!(valid.status.success() && cli_check(&entry, false).status.success());
    let r = report(&valid);
    assert_eq!(r.get("functions_verified").unwrap().as_usize(), Some(1));
    assert_eq!(
        r.get("eliminated_bounds_checks").unwrap().as_usize(),
        Some(1)
    );
    for (dialect, src, native_hint) in [
        (
            "!N2",
            include_str!("../conformance/v1.0/negative/e1001_syntax_error.noe"),
            "noesis mask",
        ),
        ("!N1", "!N1 2\nnot_a_capsule_instruction\n", "prefix-Polish"),
    ] {
        fs::write(&entry, src).unwrap();
        let invalid = cli_check(&entry, true);
        assert_eq!(invalid.status.code(), Some(1));
        let r = report(&invalid);
        assert_eq!(r.get("dialect").unwrap().as_str(), Some(dialect));
        let d = &r.get("diagnostics").unwrap().as_array().unwrap()[0];
        assert_eq!(d.get("code").unwrap().as_str(), Some("E1001"));
        assert!(d
            .get("hint")
            .unwrap()
            .as_str()
            .unwrap()
            .contains(native_hint));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_linked_n2_wide_access_needs_more_than_its_first_index() {
    let dir = unique_tmp_dir("source_mixed_bounds");
    let entry = dir.join("main.noe");
    let dep = dir.join("helper.noe");
    fs::write(&entry, SOURCE_IMPORT).unwrap();
    fs::write(&dep, "!N2\npub fn probe %0:ro<f32> %1:usize -> void\n  %2:vec<f32, 4> = v_load %0 %1\n  ret\nend\n").unwrap();
    let (d, human) = source_error(&entry, &dep, 3, "E3001", false);
    let advice = source_advice(&d, &human);
    assert!(
        advice.contains("range") || advice.contains("every element"),
        "{advice}"
    );
    assert!(
        !advice.contains("!N3"),
        "imported source is not N3: {advice}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_lowered_parser_preserves_source_reasons() {
    let dir = unique_tmp_dir("source_parse_reasons");
    let entry = dir.join("main.noe");
    let cases = [
        (
            "!N3\nfn probe() -> i64 {\n let v: wobble = 1\n ret 0\n}\n",
            3,
            "value type",
            "wobble",
        ),
        (
            "!N3\nextern fn thing(x: wobble) -> i64\nfn probe() -> i64 { ret 0 }\n",
            2,
            "parameter type",
            "wobble",
        ),
        (
            "!N3\nextern fn thing() -> wobble\nfn probe() -> i64 { ret 0 }\n",
            2,
            "return type",
            "wobble",
        ),
        ("!N3\nfn probe(x: void) -> i64 { ret 0 }\n", 2, "void", "parameter"),
        ("!N3\nextern fn p(a:i64) -> i64\nextern fn p(a:i64) -> i64\nfn probe() -> i64 { ret 0 }\n", 3, "duplicate", "`p`"),
        ("!N3\n", 1, "at least one", "function"),
    ];
    let mut lost = Vec::new();
    for (src, line, context, reason) in cases {
        fs::write(&entry, src).unwrap();
        let (d, human) = source_error(&entry, &entry, line, "E1001", true);
        source_advice(&d, &human);
        if !human.contains(context) || !human.contains(reason) {
            lost.push(format!("{context} / {reason}: {human}"));
        }
    }
    fs::remove_dir_all(dir).unwrap();
    assert!(lost.is_empty(), "lost source reasons:\n{}", lost.join("\n"));
}

#[test]
fn m13_source_guard_relation_and_arity_are_not_confused() {
    let dir = unique_tmp_dir("source_guard_arity");
    let entry = dir.join("main.noe");
    let dep = dir.join("helper.noe");
    fs::write(
        &entry,
        "!N3\nfn probe(x: usize) -> i64 {\n guard x + 1\n ret 0\n}\n",
    )
    .unwrap();
    let (n3, human) = source_error(&entry, &entry, 3, "E1001", true);
    let advice = source_advice(&n3, &human);
    fs::write(&entry, SOURCE_IMPORT).unwrap();
    fs::write(
        &dep,
        "!N2\npub fn probe %0:usize -> void\n guard <= %0\n ret\nend\n",
    )
    .unwrap();
    let (mixed, human) = source_error(&entry, &dep, 3, "E1001", false);
    let mixed_advice = source_advice(&mixed, &human);
    fs::remove_dir_all(dir).unwrap();
    assert!(
        advice.contains("comparison") && !advice.contains("`!=`") &&
        mixed_advice.contains("guard") && mixed_advice.contains("operands") && !mixed_advice.contains("Unsupported comparison"),
        "frontend guard advice: {advice}\nmixed guard has a valid relation but lacks its second operand: {mixed_advice}"
    );
}

#[test]
fn m13_source_linked_postcondition_preserves_return_requirement() {
    let dir = unique_tmp_dir("source_contract");
    let entry = dir.join("main.noe");
    let dep = dir.join("helper.noe");
    fs::write(&entry, SOURCE_IMPORT).unwrap();
    fs::write(
        &dep,
        "!N2\npub fn probe %0:usize -> usize\n ensures <= %0 0\n ret 0\nend\n",
    )
    .unwrap();
    let (d, human) = source_error(&entry, &dep, 3, "E1001", false);
    let advice = source_advice(&d, &human);
    assert!(
        advice.contains("return") && advice.contains("length"),
        "{advice}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_non_value_types_identify_the_original_binding() {
    let dir = unique_tmp_dir("source_non_value_binding");
    let entry = dir.join("main.noe");
    let mut missing = Vec::new();
    for binding in ["let", "var"] {
        fs::write(
            &entry,
            format!("!N3\nfn probe() -> i64 {{\n {binding} x: void = 0\n ret 0\n}}\n"),
        )
        .unwrap();
        let (d, human) = source_error(&entry, &entry, 3, "E1001", true);
        source_advice(&d, &human);
        if !human.contains("void") || !human.contains("binding") || human.contains("unknown") {
            missing.push(format!("{binding}: {human}"));
        }
    }
    fs::remove_dir_all(dir).unwrap();
    assert!(missing.is_empty(), "{}", missing.join("\n"));
}

#[test]
fn m13_source_container_write_errors_name_the_builtin_operation() {
    let dir = unique_tmp_dir("source_container_writes");
    let entry = dir.join("main.noe");
    let cases = [
        (
            "var v: Vec<Order> = Vec::new()",
            "v.push(order) // noesis_vec_push",
            "Vec::push",
            "noesis_vec_push",
        ),
        (
            "var v: Vec<Order> = Vec::new()",
            "v.push(1)\n v.set(0, order)",
            "Vec::set",
            "noesis_vec_set",
        ),
        (
            "var v: Map<String, Order> = Map::new()",
            "v.set(\"noesis_map_set\", order)",
            "Map::set",
            "noesis_map_set",
        ),
    ];
    let mut missing = Vec::new();
    for (declaration, operation, expected, internal) in cases {
        let src = format!(
            "!N3\nstruct Order {{ amount: i64 }}\nfn main() -> i64 {{\n {declaration}\n let order = Order {{ amount: 7 }}\n {operation}\n ret 0\n}}\n"
        );
        fs::write(&entry, src).unwrap();
        let line = 5 + operation.lines().count();
        let (d, human) = source_error(&entry, &entry, line, "E1001", true);
        let advice = source_advice(&d, &human);
        assert_eq!(d.get("patch"), Some(&JsonValue::Null));
        let message = d.get("message").unwrap().as_str().unwrap();
        if !message.contains(expected)
            || !human.contains(expected)
            || !message.contains("Order")
            || !message.contains("i64")
            || !message.contains("scalar")
            || advice.contains(internal)
        {
            missing.push(format!("{expected}: {advice}"));
        }
    }
    fs::remove_dir_all(dir).unwrap();
    assert!(missing.is_empty(), "{}", missing.join("\n"));
}

#[test]
fn m13_source_container_diagnostics_do_not_relabel_other_arguments_or_user_calls() {
    let dir = unique_tmp_dir("source_container_controls");
    let entry = dir.join("main.noe");
    let cases = [
        (
            "",
            "var v: Vec<i64> = Vec::new()\n v.push(1)\n noesis_vec_push(0, order)",
            "noesis_vec_push",
        ),
        (
            "",
            "var v: Vec<i64> = Vec::new()\n noesis_vec_push(0, 1)\n v.push(order)",
            "noesis_vec_push",
        ),
        (
            "extern fn noesis_vec_push(v:i64, e:i64) -> void\n",
            "var v: Vec<i64> = Vec::new()\n v.push(order)",
            "noesis_vec_push",
        ),
        (
            "fn noesis_vec_push(v:i64, e:i64) {}\n",
            "noesis_vec_push(0, order)",
            "noesis_vec_push",
        ),
        (
            "",
            "var v: Vec<i64> = Vec::new()\n v.push(1)\n v.set(order, 0)",
            "noesis_vec_set",
        ),
        (
            "",
            "var v: Map<String, i64> = Map::new()\n v.set(order, 0)",
            "noesis_map_set",
        ),
        (
            "",
            "var v: Vec<i64> = Vec::new()\n v.get(order)",
            "noesis_vec_get",
        ),
    ];
    for (declaration, body, internal) in cases {
        let src = format!(
            "!N3\nstruct Order {{ amount: i64 }}\n{declaration}fn main() -> i64 {{\n let order = Order {{ amount: 7 }}\n {body}\n ret 0\n}}\n"
        );
        let line = 4 + declaration.lines().count() + body.lines().count();
        fs::write(&entry, src).unwrap();
        let (d, human) = source_error(&entry, &entry, line, "E1001", true);
        assert_eq!(
            d.get("message").unwrap().as_str().unwrap(),
            format!("argument to `{internal}` expects `i64`, got `Order`"),
            "{human}"
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_container_annotation_erasure_and_scalar_storage_are_unchanged() {
    let dir = unique_tmp_dir("source_container_valid");
    let entry = dir.join("main.noe");
    // Check and compare exact canonical lowering for historically equivalent
    // declarations, including unsupported annotations that are currently erased.
    for (declarations, body) in [
        (
            vec![
                "var v: Vec<i64> = Vec::new()",
                "var v: Vec<Order> = Vec::new()",
                "var v: Vec = Vec::new()",
                "var v = Vec::new()",
                "var v = Vec::<Order>::new()",
            ],
            "let a: i32 = 7\n let b: u64 = 8\n let c: bool = true\n v.push(a)\n v.push(b)\n v.push(c)\n v.set(1, 42)\n ret v.get(1)",
        ),
        (
            vec![
                "var v: Vec<i64> = Vec::new()",
                "var v: Vec<Order> = Vec::new()",
            ],
            "ret v.len()",
        ),
        (
            vec![
                "var v: Map<String, i64> = Map::new()",
                "var v: Map<String, Order> = Map::new()",
                "var v: Map = Map::new()",
                "var v = Map::new()",
                "var v = Map::<String, Order>::new()",
            ],
            "let x: i32 = 7\n v.set(\"status\", x)\n ret v.get(\"status\")",
        ),
    ] {
        let mut baseline = None;
        for declaration in declarations {
            let src = format!(
                "!N3\nstruct Order {{ amount: i64 }}\nfn main() -> i64 {{\n {declaration}\n {body}\n}}\n"
            );
            fs::write(&entry, &src).unwrap();
            let human = cli_check(&entry, false);
            let json = cli_check(&entry, true);
            assert_eq!(
                (human.status.code(), json.status.code()),
                (Some(0), Some(0)),
                "{declaration}: {}",
                String::from_utf8_lossy(&human.stderr)
            );
            let r = report(&json);
            assert_eq!(r.get("ok").unwrap().as_bool(), Some(true));
            let lowered = noesis::sys::frontend::n3::lower_n3_to_n2(&src).unwrap();
            if let Some(expected) = &baseline {
                assert_eq!(&lowered, expected, "{declaration}");
            } else {
                baseline = Some(lowered);
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn m13_source_container_writes_retain_origin_through_sync_async_bridge() {
    let dir = unique_tmp_dir("source_container_async");
    let entry = dir.join("main.noe");
    let mut missing = Vec::new();
    for (async_fn, body, line, expected) in [
        (
            "async fn side() -> i64 { ret 1 }\n",
            "v.push(order)",
            7,
            "Vec::push",
        ),
        ("", "defer { v.push(1) }\n v.push(order)", 7, "Vec::push"),
        // A raw call anywhere in the original module, even in the portion
        // removed by the sync bridge, must retain the conservative fallback.
        (
            "async fn side() -> i64 {\n noesis_vec_push(0, 1)\n ret 1\n}\n",
            "v.push(order)",
            10,
            "noesis_vec_push",
        ),
    ] {
        let src = format!(
            "!N3\nstruct Order {{ amount: i64 }}\n{async_fn}fn main() -> i64 {{\n var v: Vec<Order> = Vec::new()\n let order = Order {{ amount: 7 }}\n {body}\n ret 0\n}}\n"
        );
        fs::write(&entry, src).unwrap();
        let (d, human) = source_error(&entry, &entry, line, "E1001", true);
        let advice = source_advice(&d, &human);
        assert_eq!(d.get("patch"), Some(&JsonValue::Null));
        let message = d.get("message").unwrap().as_str().unwrap();
        if expected == "Vec::push" {
            if !message.contains(expected)
                || !human.contains(expected)
                || !message.contains("Order")
                || !message.contains("scalar")
                || advice.contains("noesis_vec_push")
            {
                missing.push(advice);
            }
        } else {
            assert_eq!(
                message,
                "argument to `noesis_vec_push` expects `i64`, got `Order`"
            );
        }
    }
    fs::write(
        &entry,
        "!N3\nstruct Order { amount: i64 }\nasync fn side() -> i64 { ret 1 }\nfn main() -> i64 {\n var v: Vec<Order> = Vec::new()\n v.push(1)\n ret v.get(0)\n}\n",
    )
    .unwrap();
    assert_eq!(cli_check(&entry, false).status.code(), Some(0));
    assert_eq!(cli_check(&entry, true).status.code(), Some(0));
    fs::remove_dir_all(dir).unwrap();
    assert!(missing.is_empty(), "{}", missing.join("\n"));
}
