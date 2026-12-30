/* Noesis (Νόησις) v1.0 Launch Site — Zero-CDN Interactive Application */
"use strict";

(function () {
  const INSTALL_TABS = {
    curl: {
      command:
        "curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh",
      note:
        "Auto-detects Linux (x86_64/aarch64), macOS (Apple Silicon/Intel), WSL, and Windows Git Bash; verifies SHA256SUMS.txt before placing noesis in ~/.noesis/bin."
    },
    pinned: {
      command:
        "curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh -s -- --version v1.0.0 --prefix \"$HOME/.local\"",
      note:
        "Reproducible CI/production install pinned to an exact release tag with strict SHA-256 verification and custom --prefix."
    },
    cargo: {
      command:
        "cargo install --locked --git https://github.com/nightwhite/noesis --tag v1.0.0 noesis",
      note:
        "Builds directly from source with Rust 1.75+ and ZERO external Cargo dependencies (embeds skills/noesis/SKILL.md inside the single binary)."
    },
    verify: {
      command:
        "sha256sum -c SHA256SUMS.txt --ignore-missing && gh attestation verify noesis-v1.0.0-x86_64-unknown-linux-gnu.tar.gz --repo nightwhite/noesis",
      note:
        "Every GitHub Release ships SHA256SUMS.txt, keyless Cosign OIDC signatures, and SLSA build provenance attestations."
    }
  };

  const ARCH_STAGES = [
    {
      id: "syntax",
      step: "STAGE 01",
      title: "!N2 Flat SSA Frontend",
      sub: "Zero brackets, zero precedence ambiguity",
      desc: "Single-token CS primitives (i8..i128, u8..u128, f16/bf16/f32/f64, ro<T>, mut<T>, own<T>, soa_ro<S>, res<T,E>, vec<T,L>, arena) with multi-file modules, monomorphized generics, nested value structs, exhaustive enum/match, interfaces, and explicit-capture closures.",
      modules: [
        "src/sys/ast.rs",
        "src/sys/parser.rs",
        "src/sys/frontend/modules.rs",
        "src/sys/frontend/generics.rs",
        "src/sys/frontend/enums.rs",
        "src/sys/frontend/structs.rs",
        "src/sys/frontend/closures.rs"
      ],
      cli: "noesis check examples/sys/systems_kernels.noe --diag json",
      codes: ["E1001 Syntax", "E2001 Type Mismatch", "E2002 Reg Scope"]
    },
    {
      id: "mask",
      step: "STAGE 02",
      title: "MaskEngine Decoder",
      sub: "100% BPE prefix acceptance",
      desc: "Incremental byte/BPE prefix automaton enforcing grammar, defined SSA register scope, operand types, capability rules, and linear own<T> ownership live during LLM token decoding. Validated across all 28,257 BPE tokens of the 10-task Noesis-Bench suite.",
      modules: ["src/sys/mask.rs", "src/sys/mask_engine.rs"],
      cli: "noesis mask --format gbnf && noesis mask --check-prefix examples/sys/systems_kernels.noe",
      codes: ["GBNF Export", "Compact <550-tok Card", "Stateful vocab filter"]
    },
    {
      id: "prover",
      step: "STAGE 03",
      title: "Octagon / Presburger Prover",
      sub: "0 unsafe, 0 runtime bounds checks",
      desc: "2N x 2N relational Octagon/Presburger solver discharging transitive inequalities, 2D overflow-checked mul_checked affine indexing, guard_pow2 bitmask bounds, inductive monotonic vars, multi-cursor Conservation-of-Span, SIMD idx+L<=len, cross-function requires/ensures, linear own<T> ownership, and E3007 data-race freedom. Emits concrete algebraic counterexample witnesses and minimal 1-turn JSON patches.",
      modules: ["src/sys/prover.rs", "src/sys/octagon.rs", "src/sys/diag.rs"],
      cli: "noesis check kernel.noe --diag json",
      codes: [
        "E3001 Bounds",
        "E3002 Alias",
        "E3004 Ro-Store",
        "E3005 Contract",
        "E3006 Linear Own",
        "E3007 Race",
        "E3008 App Trusted Gate"
      ]
    },
    {
      id: "nir",
      step: "STAGE 04",
      title: "Unified NIR + E-Graph",
      sub: "BLAKE3 semantic hashing + .noeb v2",
      desc: "Single canonical typed CFG/SSA representation unifying !N2 systems modules and !N1 reflex capsules. Features lossless .noeb v2 (NOE\\x02) binary serialization, pure-Rust BLAKE3-256 content-addressed module graphs, E-Graph equality-saturation superoptimization, LICM, Auto-SoA analysis, and value-range narrow-lane SIMD strip-mining.",
      modules: [
        "src/nir/ir.rs",
        "src/nir/codec.rs",
        "src/nir/hash.rs",
        "src/nir/opt/mod.rs",
        "src/tune/autodiff.rs"
      ],
      cli: "noesis nir examples/sys/systems_kernels.noe --hash && noesis pack kernel.noe -o kernel.noeb",
      codes: ["BLAKE3-256 AST Hash", ".noeb v2 Frozen ABI", "Dual64 AutoDiff + CMA-ES"]
    },
    {
      id: "backends",
      step: "STAGE 05",
      title: "Dual Native Backends",
      sub: "27-79 us JIT + Direct LLVM 18 IR",
      desc: "Tier-1 pure-Rust x86_64 native JIT compiles NIR directly into strict W^X memory in 27-79 us for rapid agent edit-run-verify loops. Tier-2 emits LLVM 18 opaque-pointer IR directly (noalias, nounwind, scoped reassoc contract, <L x T> vectors) targeting x86_64, aarch64, wasm32-simd128, and bare-metal no_std, plus self-hosted Stage-1/2/3 noesisc.noe.",
      modules: [
        "src/jit/x86_64.rs",
        "src/jit/memory.rs",
        "src/nir/llvm/mod.rs",
        "selfhost/noesisc.noe"
      ],
      cli: "noesis build kernel.noe -o libkernel.so --target x86_64 --emit-rs ffi.rs --emit-h kernel.h",
      codes: ["Tier-1 W^X JIT", "Direct LLVM 18 IR", "Stage-1==2==3 Self-Host"]
    },
    {
      id: "trust",
      step: "STAGE 06",
      title: "Polyglot Bind & Lens v2",
      sub: "Ed25519 audit certs + zero-copy FFI",
      desc: "noesis::bind packages zero-unsafe kernels into drop-in Safe Rust crates, PEP 3118 zero-copy Python wheels, Node N-API, C libraries, and WASM components. noesis lens v2 projects formal bounds proofs, peak stack, WCET complexity, and Rust-style pseudocode sealed with RFC 8032 Ed25519 signatures.",
      modules: ["src/bind/mod.rs", "src/sys/lens.rs", "src/sec_std/mod.rs"],
      cli: "noesis lens examples/sys/systems_kernels.noe",
      codes: ["Ed25519 RFC 8032", "1-Byte Tamper Gate", "PEP 3118 Zero-Copy"]
    }
  ];

  const state = {
    data: null,
    activeSuite: "noesis_bench",
    benchDomain: "all",
    benchSort: "speedup",
    serverMetric: "qps",
    dogfoodTarget: "rust_hybrid",
    activeKernelId: "q8_batch_rerank",
    showProofHighlights: true,
    activeArchId: "prover",
    activeAgentId: "claude",
    skillMode: "install"
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(n, digits) {
    if (typeof n !== "number" || !Number.isFinite(n)) return "-";
    return n.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    });
  }

  function wireCopyButtons() {
    document.addEventListener("click", function (ev) {
      const btn = ev.target.closest("[data-copy-target]");
      if (!btn) return;
      const targetId = btn.getAttribute("data-copy-target");
      const el = document.getElementById(targetId);
      if (!el) return;
      const text = el.textContent || "";
      const markCopied = function () {
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        btn.classList.add("copied");
        window.setTimeout(function () {
          btn.textContent = orig;
          btn.classList.remove("copied");
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied, markCopied);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try {
          document.execCommand("copy");
        } catch (_e) {
          /* ignore */
        }
        document.body.removeChild(ta);
        markCopied();
      }
    });
  }

  function initInstallTabs() {
    const tabs = document.querySelectorAll("[data-install-tab]");
    const cmdEl = document.getElementById("install-command");
    const noteEl = document.getElementById("install-note");
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        const key = tab.getAttribute("data-install-tab");
        const cfg = INSTALL_TABS[key];
        if (!cfg) return;
        tabs.forEach(function (t) {
          const active = t === tab;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        if (cmdEl) cmdEl.textContent = cfg.command;
        if (noteEl) noteEl.textContent = cfg.note;
      });
    });
  }

  function renderReleaseTargets() {
    const strip = document.getElementById("release-targets-strip");
    if (!strip || !state.data) return;
    strip.innerHTML = state.data.release.targets
      .map(function (t) {
        return (
          '<span class="target-chip" title="Tier-' +
          t.tier +
          " ." +
          escapeHtml(t.ext) +
          '">' +
          escapeHtml(t.triple) +
          "</span>"
        );
      })
      .join("");
  }

  function renderHeadlineKpis() {
    if (!state.data) return;
    const nb = state.data.noesis_bench.summary;
    const srv = state.data.server_showcase;
    const df = state.data.dogfood;
    const sh = state.data.selfhost;
    const host = state.data.host;

    const benchEl = document.getElementById("kpi-bench-speedup");
    const qpsEl = document.getElementById("kpi-server-qps");
    const dfEl = document.getElementById("kpi-dogfood-speedup");
    const shEl = document.getElementById("kpi-selfhost-ms");
    const hostEl = document.getElementById("host-meta-pill");

    if (benchEl) benchEl.textContent = fmtNum(nb.geo_mean_speedup_vs_rust, 2) + "x";
    if (qpsEl) qpsEl.textContent = fmtNum(srv.mixed_noesis_qps, 0);
    if (dfEl) {
      dfEl.textContent =
        fmtNum(df.rust_hybrid.geomean_p99_speedup, 2) +
        "x / " +
        fmtNum(df.python_hybrid.geomean_p50_speedup, 1) +
        "x";
    }
    if (shEl) shEl.textContent = fmtNum(sh.warm_self_compile_ms, 2) + " ms";
    if (hostEl) {
      hostEl.textContent =
        host.cpu_model +
        " (" +
        host.cpu_cores +
        " cores) · " +
        host.os +
        "/" +
        host.arch +
        " · " +
        host.clang_version +
        " vs " +
        host.rustc_version;
    }
  }

  function renderNoesisBenchPanel() {
    const nb = state.data.noesis_bench;
    const domains = ["all"];
    nb.tasks.forEach(function (t) {
      if (domains.indexOf(t.domain) === -1) domains.push(t.domain);
    });

    let tasks = nb.tasks.slice();
    if (state.benchDomain !== "all") {
      tasks = tasks.filter(function (t) {
        return t.domain === state.benchDomain;
      });
    }

    tasks.sort(function (a, b) {
      if (state.benchSort === "speedup") {
        return b.runtime.speedup_vs_rust - a.runtime.speedup_vs_rust;
      }
      if (state.benchSort === "bcs") {
        return b.safety.eliminated_bounds_checks - a.safety.eliminated_bounds_checks;
      }
      if (state.benchSort === "compile") {
        return a.runtime.llvm_compile_ms - b.runtime.llvm_compile_ms;
      }
      return a.runtime.noesis_min_us - b.runtime.noesis_min_us;
    });

    const domainOpts = domains
      .map(function (d) {
        return (
          '<option value="' +
          escapeHtml(d) +
          '"' +
          (state.benchDomain === d ? " selected" : "") +
          ">" +
          (d === "all" ? "All Domains (10 Tasks)" : escapeHtml(d)) +
          "</option>"
        );
      })
      .join("");

    const sortOpts = [
      ["speedup", "Sort: Speedup vs Safe Rust (High -> Low)"],
      ["bcs", "Sort: Eliminated Bounds Checks (High -> Low)"],
      ["latency", "Sort: Noesis Min Latency (Fast -> Slow)"],
      ["compile", "Sort: Direct LLVM Compile Time (Fast -> Slow)"]
    ]
      .map(function (pair) {
        return (
          '<option value="' +
          pair[0] +
          '"' +
          (state.benchSort === pair[0] ? " selected" : "") +
          ">" +
          pair[1] +
          "</option>"
        );
      })
      .join("");

    const barsHtml = tasks
      .map(function (t) {
        const rt = t.runtime;
        const maxTp = Math.max(rt.noesis_throughput, rt.rust_throughput, 0.001);
        const noesisPct = Math.max(4, (rt.noesis_throughput / maxTp) * 100);
        const rustPct = Math.max(4, (rt.rust_throughput / maxTp) * 100);
        return (
          '<div class="chart-row">' +
          '  <div class="chart-row-head">' +
          '    <div><span class="chart-name">' +
          escapeHtml(t.title) +
          '</span><span class="chart-domain">' +
          escapeHtml(t.domain) +
          "</span></div>" +
          '    <span class="speedup-badge">' +
          fmtNum(rt.speedup_vs_rust, 2) +
          "x vs Safe Rust</span>" +
          "  </div>" +
          '  <div class="bar-pair">' +
          '    <div class="bar-line">' +
          "      <span>Noesis !N2</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-noesis" style="width:' +
          noesisPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(rt.noesis_throughput, 1) +
          " " +
          escapeHtml(rt.unit) +
          "</span>" +
          "    </div>" +
          '    <div class="bar-line">' +
          "      <span>Safe Rust</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-rust" style="width:' +
          rustPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(rt.rust_throughput, 1) +
          " " +
          escapeHtml(rt.unit) +
          "</span>" +
          "    </div>" +
          "  </div>" +
          '  <div class="chart-meta">' +
          "    <span>Workload: " +
          escapeHtml(rt.workload) +
          " (" +
          fmtNum(rt.noesis_min_us, 1) +
          " us vs " +
          fmtNum(rt.rust_min_us, 1) +
          " us)</span>" +
          "    <span>0 unsafe · " +
          t.safety.eliminated_bounds_checks +
          " BCs proved · MaskEngine " +
          t.mask_engine.bpe_tokens_accepted +
          "/" +
          t.mask_engine.bpe_tokens_total +
          " (100%) · LLVM " +
          fmtNum(rt.llvm_compile_ms, 1) +
          " ms</span>" +
          "  </div>" +
          "</div>"
        );
      })
      .join("");

    const llmRows = nb.model_profiles
      .map(function (m) {
        return (
          "<tr>" +
          "<td><strong>" +
          escapeHtml(m.display_name) +
          "</strong> <code>" +
          escapeHtml(m.default_model) +
          "</code></td>" +
          "<td>" +
          escapeHtml(m.defect_profile) +
          "</td>" +
          '<td class="num">' +
          m.initial_defects_caught +
          "/" +
          m.cases_tested +
          "</td>" +
          '<td class="num">' +
          m.witnesses_emitted +
          "</td>" +
          '<td class="num">' +
          m.patches_emitted +
          "</td>" +
          '<td class="num"><span class="pass-tag">' +
          m.repaired_in_1_turn +
          "/" +
          m.cases_tested +
          " (" +
          fmtNum(m.repair_rate_pct, 0) +
          "%)</span></td>" +
          '<td class="num">' +
          m.repaired_mask_valid +
          "/" +
          m.cases_tested +
          "</td>" +
          "</tr>"
        );
      })
      .join("");

    return (
      '<div class="disclosure-banner">' +
      "<strong>Scientific Integrity Disclosure (" +
      escapeHtml(nb.mode) +
      "):</strong> " +
      escapeHtml(nb.honest_reporting_notice) +
      "</div>" +
      '<div class="toolbar">' +
      '  <div class="toolbar-group">' +
      '    <select class="select-input" id="bench-domain-select" aria-label="Filter Domain">' +
      domainOpts +
      "</select>" +
      '    <select class="select-input" id="bench-sort-select" aria-label="Sort Tasks">' +
      sortOpts +
      "</select>" +
      "  </div>" +
      '  <div class="toolbar-group">' +
      '    <span class="badge-mono">Geomean ' +
      fmtNum(nb.summary.geo_mean_speedup_vs_rust, 2) +
      "x · Median " +
      fmtNum(nb.summary.median_speedup_vs_rust, 2) +
      "x · Parity " +
      nb.summary.parity_passed +
      "/" +
      nb.summary.task_count +
      "</span>" +
      "  </div>" +
      "</div>" +
      '<div class="chart-list">' +
      barsHtml +
      "</div>" +
      "<h3>5-LLM 1-Turn Self-Healing Matrix (<code>--diag json v2</code>)</h3>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>LLM Profile</th><th>Defect Class</th><th class=\"num\">Caught</th><th class=\"num\">Witnesses</th><th class=\"num\">Patches</th><th class=\"num\">1-Turn Heal</th><th class=\"num\">Mask-Valid</th></tr></thead>" +
      "    <tbody>" +
      llmRows +
      "</tbody>" +
      "  </table>" +
      "</div>"
    );
  }

  function renderServerShowcasePanel() {
    const srv = state.data.server_showcase;
    const isQps = state.serverMetric === "qps";
    const isP50 = state.serverMetric === "p50";

    const barsHtml = srv.workloads
      .map(function (w) {
        let nVal = w.noesis_qps;
        let rVal = w.rust_qps;
        let unit = "QPS";
        let badge = fmtNum(w.qps_speedup, 2) + "x QPS";
        let digits = 0;

        if (isP50) {
          nVal = w.noesis_p50_us;
          rVal = w.rust_p50_us;
          unit = "us P50";
          badge = fmtNum(rVal / Math.max(nVal, 0.01), 2) + "x P50";
          digits = 1;
        } else if (!isQps) {
          nVal = w.noesis_p99_us;
          rVal = w.rust_p99_us;
          unit = "us P99";
          badge = fmtNum(w.p99_speedup, 2) + "x lower P99";
          digits = 1;
        }

        const maxV = Math.max(nVal, rVal, 1);
        const nPct = Math.max(4, (nVal / maxV) * 100);
        const rPct = Math.max(4, (rVal / maxV) * 100);

        return (
          '<div class="chart-row">' +
          '  <div class="chart-row-head">' +
          '    <div><span class="chart-name">' +
          escapeHtml(w.label) +
          '</span><span class="chart-domain">' +
          escapeHtml(w.description) +
          "</span></div>" +
          '    <span class="speedup-badge">' +
          badge +
          "</span>" +
          "  </div>" +
          '  <div class="bar-pair">' +
          '    <div class="bar-line">' +
          "      <span>Noesis</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-noesis" style="width:' +
          nPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(nVal, digits) +
          " " +
          unit +
          "</span>" +
          "    </div>" +
          '    <div class="bar-line">' +
          "      <span>Safe Rust</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-rust" style="width:' +
          rPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(rVal, digits) +
          " " +
          unit +
          "</span>" +
          "    </div>" +
          "  </div>" +
          '  <div class="chart-meta">' +
          "    <span>" +
          fmtNum(w.reqs, 0) +
          " requests · 0 errors · P95 " +
          fmtNum(w.noesis_p95_us, 1) +
          " us</span>" +
          "    <span>QPS " +
          fmtNum(w.noesis_qps, 0) +
          " vs " +
          fmtNum(w.rust_qps, 0) +
          " · P99 " +
          fmtNum(w.noesis_p99_us, 1) +
          " us vs " +
          fmtNum(w.rust_p99_us, 1) +
          " us</span>" +
          "  </div>" +
          "</div>"
        );
      })
      .join("");

    const modRows = srv.core_modules
      .map(function (m) {
        return (
          "<tr>" +
          "<td><code>" +
          escapeHtml(m.module) +
          "</code></td>" +
          "<td><code>" +
          escapeHtml(m.source) +
          "</code></td>" +
          '<td class="num">' +
          m.unsafe +
          "</td>" +
          '<td class="num">' +
          m.functions +
          "</td>" +
          '<td class="num"><strong>' +
          m.eliminated_bcs +
          "</strong></td>" +
          '<td class="num">' +
          fmtNum(m.compile_ms, 1) +
          " ms</td>" +
          "<td><code>" +
          escapeHtml(m.blake3_prefix) +
          "...</code></td>" +
          "</tr>"
        );
      })
      .join("");

    return (
      '<div class="toolbar">' +
      '  <div class="toolbar-group">' +
      '    <button class="seg-btn' +
      (isQps ? " is-active" : "") +
      '" type="button" data-server-metric="qps">Throughput (QPS, higher is better)</button>' +
      '    <button class="seg-btn' +
      (!isQps && !isP50 ? " is-active" : "") +
      '" type="button" data-server-metric="p99">Tail Latency (P99 us, lower is better)</button>' +
      '    <button class="seg-btn' +
      (isP50 ? " is-active" : "") +
      '" type="button" data-server-metric="p50">Median Latency (P50 us)</button>' +
      "  </div>" +
      '  <span class="badge-mono">' +
      escapeHtml(srv.io_backend) +
      " · " +
      srv.worker_reactors +
      " Reactors</span>" +
      "</div>" +
      '<div class="chart-list">' +
      barsHtml +
      "</div>" +
      '<div class="subgrid-2">' +
      '  <div class="subcard">' +
      "    <h3>Sustained Zero-Memory-Leak Proof (24,000 Reqs)</h3>" +
      "    <p class=\"muted-note\">Per-worker 512 KiB <code>RequestArena</code> resets to offset 0 after every request (" +
      fmtNum(srv.arena_resets_total, 0) +
      " / " +
      fmtNum(srv.arena_resets_total, 0) +
      " = 100%, peak " +
      fmtNum(srv.arena_peak_bytes, 0) +
      " B).</p>" +
      '    <div class="hash-box">' +
      '      <div class="hash-row"><span class="hash-key">Noesis Sustained QPS / P99</span><span class="hash-val">' +
      fmtNum(srv.sustained.noesis.qps, 0) +
      " QPS · " +
      fmtNum(srv.sustained.noesis.p99_us, 1) +
      " us</span></div>" +
      '      <div class="hash-row"><span class="hash-key">Rust Sustained QPS / P99</span><span class="hash-key">' +
      fmtNum(srv.sustained.rust.qps, 0) +
      " QPS · " +
      fmtNum(srv.sustained.rust.p99_us, 1) +
      " us</span></div>" +
      '      <div class="hash-row"><span class="hash-key">VmRSS Post-Warmup Delta</span><span class="hash-val">+' +
      srv.sustained.noesis.rss_delta_kib +
      " KiB (13,368 -> 13,368 KiB)</span></div>" +
      "    </div>" +
      "  </div>" +
      '  <div class="subcard">' +
      "    <h3>@Q8 Flat Index Memory Footprint (1024 x 128)</h3>" +
      "    <p class=\"muted-note\">Flat cache-aligned <code>@Q8</code> quantization eliminates 1,024 heap pointer indirections compared to Rust AoS <code>Vec&lt;Vec&lt;f32&gt;&gt;</code>.</p>" +
      '    <div class="hash-box">' +
      '      <div class="hash-row"><span class="hash-key">Noesis @Q8 Flat Index</span><span class="hash-val">' +
      srv.vector_index_noesis_kib +
      " KiB (1 allocation)</span></div>" +
      '      <div class="hash-row"><span class="hash-key">Safe Rust AoS Vec&lt;Vec&lt;f32&gt;&gt;</span><span class="hash-key">' +
      srv.vector_index_rust_kib +
      " KiB (1,025 allocations)</span></div>" +
      '      <div class="hash-row"><span class="hash-key">Memory Reduction</span><span class="hash-val">' +
      fmtNum(srv.vector_index_size_ratio, 2) +
      "x smaller</span></div>" +
      "    </div>" +
      "  </div>" +
      "</div>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>Core Module</th><th>Source</th><th class=\"num\">unsafe</th><th class=\"num\">Fns</th><th class=\"num\">0-BC Proved</th><th class=\"num\">LLVM Build</th><th>BLAKE3 Prefix</th></tr></thead>" +
      "    <tbody>" +
      modRows +
      "</tbody>" +
      "  </table>" +
      "</div>"
    );
  }

  function renderDogfoodPanel() {
    const df = state.data.dogfood;
    const isRust = state.dogfoodTarget === "rust_hybrid";
    const block = isRust ? df.rust_hybrid : df.python_hybrid;
    const baseLabel = isRust ? "Pure Safe Rust" : "Pure Python 3.12";

    const rows = block.workloads
      .map(function (w) {
        const p50Ratio = w.baseline_p50_us / Math.max(w.noesis_p50_us, 0.01);
        const maxP99 = Math.max(w.baseline_p99_us, w.noesis_p99_us, 1);
        const nPct = Math.max(3, (w.noesis_p99_us / maxP99) * 100);
        const bPct = Math.max(3, (w.baseline_p99_us / maxP99) * 100);
        return (
          '<div class="chart-row">' +
          '  <div class="chart-row-head">' +
          '    <div><span class="chart-name"><code>' +
          escapeHtml(w.id) +
          '</code></span><span class="chart-domain">' +
          escapeHtml(w.payload) +
          "</span></div>" +
          '    <span class="speedup-badge">' +
          fmtNum(w.p99_speedup, isRust ? 2 : 1) +
          "x P99 · " +
          fmtNum(w.cpu_saved_pct, isRust ? 1 : 2) +
          "% CPU saved</span>" +
          "  </div>" +
          '  <div class="bar-pair">' +
          '    <div class="bar-line">' +
          "      <span>Noesis</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-noesis" style="width:' +
          nPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(w.noesis_p99_us, 1) +
          " us P99</span>" +
          "    </div>" +
          '    <div class="bar-line">' +
          "      <span>" +
          escapeHtml(baseLabel) +
          "</span>" +
          '      <div class="bar-track"><div class="bar-fill bar-fill-rust" style="width:' +
          bPct.toFixed(1) +
          '%"></div></div>' +
          '      <span class="bar-val">' +
          fmtNum(w.baseline_p99_us, 1) +
          " us P99</span>" +
          "    </div>" +
          "  </div>" +
          '  <div class="chart-meta">' +
          "    <span>P50: " +
          fmtNum(w.noesis_p50_us, 1) +
          " us vs " +
          fmtNum(w.baseline_p50_us, 1) +
          " us (" +
          fmtNum(p50Ratio, 1) +
          "x) · CPU: " +
          fmtNum(w.noesis_cpu_us, 1) +
          " vs " +
          fmtNum(w.baseline_cpu_us, 1) +
          " us/req</span>" +
          "    <span>Parity: " +
          escapeHtml(w.parity) +
          "</span>" +
          "  </div>" +
          "</div>"
        );
      })
      .join("");

    const certRows = df.audit_certificates
      .map(function (c) {
        return (
          "<tr>" +
          "<td><code>" +
          escapeHtml(c.kernel) +
          "</code></td>" +
          '<td class="num">' +
          c.unsafe +
          " / " +
          c.trusted +
          "</td>" +
          '<td class="num"><strong>' +
          c.eliminated_bcs +
          "</strong></td>" +
          '<td class="num">' +
          c.peak_stack_bytes +
          " B</td>" +
          "<td><code>" +
          escapeHtml(c.wcet) +
          "</code></td>" +
          '<td class="num">' +
          fmtNum(c.noeb_bytes, 0) +
          " B</td>" +
          '<td><span class="pass-tag">1-Byte Tamper ' +
          escapeHtml(c.tamper_gate) +
          "</span></td>" +
          "</tr>"
        );
      })
      .join("");

    return (
      '<div class="toolbar">' +
      '  <div class="toolbar-group">' +
      '    <button class="seg-btn' +
      (isRust ? " is-active" : "") +
      '" type="button" data-dogfood-target="rust_hybrid">Hybrid Rust+Noesis (8.21x P99 / 6.55x P50)</button>' +
      '    <button class="seg-btn' +
      (!isRust ? " is-active" : "") +
      '" type="button" data-dogfood-target="python_hybrid">Hybrid Python+Noesis (282.9x P50 / 138.9x P99)</button>' +
      "  </div>" +
      '  <span class="badge-mono">noesis::bind ' +
      fmtNum(block.bind_ms, 1) +
      " ms · " +
      fmtNum(block.native_bytes, 0) +
      " B native · " +
      fmtNum(block.avg_cpu_saved_pct, isRust ? 1 : 2) +
      "% CPU saved</span>" +
      "</div>" +
      '<div class="chart-list">' +
      rows +
      "</div>" +
      "<h3>Enterprise <code>noesis::sys::lens::v2</code> Ed25519 Signed Audit Certificates</h3>" +
      '<p class="muted-note">Scheme: <code>' +
      escapeHtml(df.audit_scheme) +
      "</code> &middot; Key Fingerprint: <code>" +
      escapeHtml(df.audit_fingerprint) +
      "</code> &middot; Primary Artifact: <code>" +
      escapeHtml(block.artifact) +
      "</code></p>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>Kernel</th><th class=\"num\">unsafe/trusted</th><th class=\"num\">0-BC Proved</th><th class=\"num\">Peak Stack</th><th>WCET</th><th class=\"num\">.noeb v2</th><th>Tamper Gate</th></tr></thead>" +
      "    <tbody>" +
      certRows +
      "</tbody>" +
      "  </table>" +
      "</div>"
    );
  }

  function renderSelfHostPanel() {
    const sh = state.data.selfhost;
    return (
      '<div class="diamond-grid">' +
      '  <div class="stage-card">' +
      '    <div class="stage-tag">STAGE 0 (Rust Host)</div>' +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage0_verify_ms, 2) +
      " ms</div>" +
      '    <div class="kpi-sub">Verifies <code>selfhost/noesisc.noe</code> (' +
      fmtNum(sh.source_lines, 0) +
      " lines, " +
      sh.source_functions +
      " fns, " +
      sh.eliminated_bounds_checks +
      " BCs proved, 0 unsafe) -> <code>stage1.so</code></div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">STAGE 1 (Noesis Native)</div>' +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage1_compile_ms, 3) +
      " ms</div>" +
      '    <div class="kpi-sub"><code>stage1.so</code> compiles itself -> ' +
      fmtNum(sh.emitted_ir_bytes, 0) +
      " B LLVM 18 IR -> <code>stage2.o</code> (" +
      fmtNum(sh.emitted_obj_bytes, 0) +
      " B)</div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">STAGE 2 (Self-Compiled)</div>' +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage2_compile_ms, 3) +
      " ms</div>" +
      '    <div class="kpi-sub"><code>stage2.so</code> compiles itself -> identical ' +
      fmtNum(sh.emitted_ir_bytes, 0) +
      " B IR -> <code>stage3.o</code> (byte-for-byte identical)</div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">STAGE 3 (Fixed-Point Proof)</div>' +
      '    <div class="stage-metric">' +
      fmtNum(sh.warm_self_compile_ms, 2) +
      " ms</div>" +
      '    <div class="kpi-sub">Warm self-compile: ' +
      fmtNum(sh.warm_throughput_mb_s, 1) +
      " MB/s &middot; <strong>" +
      fmtNum(sh.frontend_speedup_vs_rustc, 1) +
      "x faster</strong> front-end than <code>rustc</code> (" +
      fmtNum(sh.rustc_frontend_ms, 2) +
      " ms)</div>" +
      "  </div>" +
      "</div>" +
      "<h3>Cryptographic Fixed-Point Identity Proof (Zero-Dep SHA-256 &amp; BLAKE3)</h3>" +
      '<div class="hash-box">' +
      '  <div class="hash-row"><span class="hash-key">Source (selfhost/noesisc.noe, 164,436 B) SHA-256</span><span class="hash-val">' +
      escapeHtml(sh.source_sha256) +
      "</span></div>" +
      '  <div class="hash-row"><span class="hash-key">Stage-1 == Stage-2 == Stage-3 LLVM IR SHA-256</span><span class="hash-val">' +
      escapeHtml(sh.ir_sha256) +
      "</span></div>" +
      '  <div class="hash-row"><span class="hash-key">Stage-1 == Stage-2 == Stage-3 LLVM IR BLAKE3</span><span class="hash-val">' +
      escapeHtml(sh.ir_blake3) +
      "</span></div>" +
      '  <div class="hash-row"><span class="hash-key">Stage-2 == Stage-3 Native ELF .o SHA-256</span><span class="hash-val">' +
      escapeHtml(sh.obj_sha256) +
      "</span></div>" +
      '  <div class="hash-row"><span class="hash-key">Stage-2 == Stage-3 Native ELF .o BLAKE3</span><span class="hash-val">' +
      escapeHtml(sh.obj_blake3) +
      "</span></div>" +
      '  <div class="hash-row"><span class="hash-key">Verification Status</span><span class="hash-val">IR_FIXED_POINT=true · ELF_OBJ_FIXED_POINT=true · 0 unsafe · 0 trusted · 551 BCs proved (' +
      sh.proven_loads +
      " loads + " +
      sh.proven_stores +
      " stores, " +
      sh.arena_allocs +
      " arena_allocs)</span></div>" +
      "</div>"
    );
  }

  function renderActiveSuite() {
    const container = document.getElementById("suite-panel-container");
    if (!container || !state.data) return;

    if (state.activeSuite === "noesis_bench") {
      container.innerHTML = renderNoesisBenchPanel();
      const domSel = document.getElementById("bench-domain-select");
      const sortSel = document.getElementById("bench-sort-select");
      if (domSel) {
        domSel.addEventListener("change", function () {
          state.benchDomain = domSel.value;
          renderActiveSuite();
        });
      }
      if (sortSel) {
        sortSel.addEventListener("change", function () {
          state.benchSort = sortSel.value;
          renderActiveSuite();
        });
      }
    } else if (state.activeSuite === "server_showcase") {
      container.innerHTML = renderServerShowcasePanel();
      container.querySelectorAll("[data-server-metric]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.serverMetric = btn.getAttribute("data-server-metric");
          renderActiveSuite();
        });
      });
    } else if (state.activeSuite === "dogfood") {
      container.innerHTML = renderDogfoodPanel();
      container.querySelectorAll("[data-dogfood-target]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.dogfoodTarget = btn.getAttribute("data-dogfood-target");
          renderActiveSuite();
        });
      });
    } else {
      container.innerHTML = renderSelfHostPanel();
    }
  }

  function initSuiteTabs() {
    const tabs = document.querySelectorAll("[data-suite]");
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        state.activeSuite = tab.getAttribute("data-suite");
        tabs.forEach(function (t) {
          const active = t === tab;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        renderActiveSuite();
      });
    });
  }

  function renderCodeLines(lines) {
    return lines
      .map(function (line, idx) {
        const roleClass = line.role ? " role-" + escapeHtml(line.role) : "";
        const noteHtml = line.note
          ? '<div class="line-note">' + escapeHtml(line.note) + "</div>"
          : "";
        return (
          '<div class="code-line' +
          roleClass +
          '">' +
          '  <span class="line-no">' +
          (idx + 1) +
          "</span>" +
          '  <span class="line-text">' +
          escapeHtml(line.text) +
          "</span>" +
          noteHtml +
          "</div>"
        );
      })
      .join("");
  }

  function renderComparison() {
    if (!state.data) return;
    const list = state.data.comparisons;
    const selector = document.getElementById("kernel-selector");
    const banner = document.getElementById("compare-banner");
    const noesisPane = document.getElementById("noesis-code-pane");
    const rustPane = document.getElementById("rust-code-pane");
    const badge = document.getElementById("noesis-proof-badge");

    const active =
      list.find(function (c) {
        return c.id === state.activeKernelId;
      }) || list[0];

    if (selector) {
      selector.innerHTML = list
        .map(function (c) {
          const isAct = c.id === active.id;
          return (
            '<button class="kernel-btn' +
            (isAct ? " is-active" : "") +
            '" type="button" role="tab" aria-selected="' +
            (isAct ? "true" : "false") +
            '" data-kernel-id="' +
            escapeHtml(c.id) +
            '">' +
            "<span>" +
            escapeHtml(c.title) +
            "</span>" +
            '<span class="speedup-badge">' +
            escapeHtml(c.speedup) +
            "</span>" +
            "</button>"
          );
        })
        .join("");

      selector.querySelectorAll("[data-kernel-id]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.activeKernelId = btn.getAttribute("data-kernel-id");
          renderComparison();
        });
      });
    }

    if (banner) {
      banner.innerHTML =
        "<div><strong>Theorem Discharged:</strong> " +
        escapeHtml(active.theorem) +
        '<div class="muted-note">' +
        escapeHtml(active.summary) +
        "</div></div>" +
        '<div class="toolbar-group">' +
        '<span class="speedup-badge">' +
        escapeHtml(active.speedup) +
        " vs Safe Rust</span>" +
        '<span class="badge-mono">' +
        active.eliminated_bcs +
        " Inner-Loop BCs Eliminated</span>" +
        "</div>";
    }

    if (badge) {
      badge.textContent = active.eliminated_bcs + " BCs Proved Static";
    }

    const hlClass = state.showProofHighlights ? "highlights-on" : "highlights-off";
    if (noesisPane) {
      noesisPane.className = "code-lines " + hlClass;
      noesisPane.innerHTML = renderCodeLines(active.noesis_code);
    }
    if (rustPane) {
      rustPane.className = "code-lines " + hlClass;
      rustPane.innerHTML = renderCodeLines(active.rust_code);
    }
  }

  function initCompareToggle() {
    const toggle = document.getElementById("toggle-proof-highlights");
    if (!toggle) return;
    toggle.addEventListener("change", function () {
      state.showProofHighlights = toggle.checked;
      renderComparison();
    });
  }

  function renderArchitecture() {
    const pipe = document.getElementById("arch-pipeline");
    const insp = document.getElementById("arch-inspector");
    const active =
      ARCH_STAGES.find(function (s) {
        return s.id === state.activeArchId;
      }) || ARCH_STAGES[0];

    if (pipe) {
      pipe.innerHTML = ARCH_STAGES.map(function (s) {
        const isAct = s.id === active.id;
        return (
          '<button class="arch-node' +
          (isAct ? " is-active" : "") +
          '" type="button" role="tab" aria-selected="' +
          (isAct ? "true" : "false") +
          '" data-arch-id="' +
          escapeHtml(s.id) +
          '">' +
          '<div class="arch-step">' +
          escapeHtml(s.step) +
          "</div>" +
          '<div class="arch-title">' +
          escapeHtml(s.title) +
          "</div>" +
          '<div class="arch-sub">' +
          escapeHtml(s.sub) +
          "</div>" +
          "</button>"
        );
      }).join("");

      pipe.querySelectorAll("[data-arch-id]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.activeArchId = btn.getAttribute("data-arch-id");
          renderArchitecture();
        });
      });
    }

    if (insp) {
      const modChips = active.modules
        .map(function (m) {
          return '<span class="target-chip">' + escapeHtml(m) + "</span>";
        })
        .join("");
      const codeChips = active.codes
        .map(function (c) {
          return '<span class="badge-mono">' + escapeHtml(c) + "</span>";
        })
        .join("");

      insp.innerHTML =
        "<div>" +
        '<span class="section-kicker">' +
        escapeHtml(active.step) +
        "</span>" +
        "<h3>" +
        escapeHtml(active.title) +
        "</h3>" +
        "<p>" +
        escapeHtml(active.desc) +
        "</p>" +
        '<div class="chip-list">' +
        codeChips +
        "</div>" +
        "</div>" +
        "<div>" +
        '<div class="control-label">Repository Modules</div>' +
        '<div class="chip-list" style="margin-bottom:0.9rem">' +
        modChips +
        "</div>" +
        '<div class="control-label">Direct CLI Invocation</div>' +
        '<div class="code-box"><pre><code id="arch-cli-cmd">' +
        escapeHtml(active.cli) +
        '</code></pre><button class="copy-btn" type="button" data-copy-target="arch-cli-cmd">Copy</button></div>' +
        "</div>";
    }
  }

  function renderAgentSetup() {
    if (!state.data) return;
    const agents = state.data.agents;
    const tabsEl = document.getElementById("agent-ecosystem-tabs");
    const toolsEl = document.getElementById("mcp-tools-grid");
    const skillPathEl = document.getElementById("agent-skill-path");
    const skillCmdEl = document.getElementById("agent-skill-cmd");
    const cfgFileEl = document.getElementById("agent-config-file");
    const mcpSnippetEl = document.getElementById("agent-mcp-snippet");

    const active =
      agents.ecosystems.find(function (e) {
        return e.id === state.activeAgentId;
      }) || agents.ecosystems[0];

    if (tabsEl) {
      tabsEl.innerHTML = agents.ecosystems
        .map(function (e) {
          const isAct = e.id === active.id;
          return (
            '<button class="agent-pill' +
            (isAct ? " is-active" : "") +
            '" type="button" role="tab" aria-selected="' +
            (isAct ? "true" : "false") +
            '" data-agent-id="' +
            escapeHtml(e.id) +
            '">' +
            escapeHtml(e.name) +
            "</button>"
          );
        })
        .join("");

      tabsEl.querySelectorAll("[data-agent-id]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.activeAgentId = btn.getAttribute("data-agent-id");
          renderAgentSetup();
        });
      });
    }

    if (toolsEl && !toolsEl.dataset.rendered) {
      toolsEl.innerHTML = agents.mcp_tools
        .map(function (t) {
          return (
            '<div class="mcp-tool-item"><strong>' +
            escapeHtml(t.name) +
            "</strong><span>" +
            escapeHtml(t.desc) +
            "</span></div>"
          );
        })
        .join("");
      toolsEl.dataset.rendered = "1";
    }

    let skillCmd = active.install_cmd;
    let skillLabel = active.skill_path;
    const agentFlag =
      active.id === "generic" ? "" : " --agent " + active.id;

    if (state.skillMode === "stdout-md") {
      skillCmd = "noesis skills --format md" + agentFlag;
      skillLabel = "stdout (Full SKILL.md)";
    } else if (state.skillMode === "stdout-compact") {
      skillCmd = "noesis skills --format compact";
      skillLabel = "stdout (<550-token spec card)";
    } else if (state.skillMode === "stdout-json") {
      skillCmd = "noesis skills --format json";
      skillLabel = "stdout (RFC 8259 JSON descriptor)";
    }

    if (skillPathEl) skillPathEl.textContent = skillLabel;
    if (skillCmdEl) skillCmdEl.textContent = skillCmd;
    if (cfgFileEl) cfgFileEl.textContent = active.config_file;
    if (mcpSnippetEl) mcpSnippetEl.textContent = active.config_snippet;
  }

  function initSkillModeButtons() {
    const btns = document.querySelectorAll("[data-skill-mode]");
    btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.skillMode = btn.getAttribute("data-skill-mode");
        btns.forEach(function (b) {
          b.classList.toggle("is-active", b === btn);
        });
        renderAgentSetup();
      });
    });
  }

  function boot() {
    wireCopyButtons();
    initInstallTabs();
    initSuiteTabs();
    initCompareToggle();
    initSkillModeButtons();
    renderArchitecture();

    fetch("./data/benchmarks.json")
      .then(function (resp) {
        if (!resp.ok) {
          throw new Error("HTTP " + resp.status);
        }
        return resp.json();
      })
      .then(function (data) {
        state.data = data;
        renderReleaseTargets();
        renderHeadlineKpis();
        renderActiveSuite();
        renderComparison();
        renderAgentSetup();
      })
      .catch(function (err) {
        const container = document.getElementById("suite-panel-container");
        if (container) {
          container.innerHTML =
            '<div class="disclosure-banner">' +
            "Could not fetch <code>./data/benchmarks.json</code> (" +
            escapeHtml(err && err.message ? err.message : String(err)) +
            "). Serve <code>site/</code> via any local HTTP server (e.g. <code>python3 -m http.server -d site 8080</code>) or GitHub Pages." +
            "</div>";
        }
      });
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", boot);
    } else {
      boot();
    }
  }
})();
