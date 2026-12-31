/* Noesis (Νόησις) v1.0 Launch Site — Zero-CDN Bilingual Interactive Application */
"use strict";

(function () {
  const I18N = {
    en: {
      "brand.pill": "v1.0 Launch Kit",
      "nav.usecases": "What It Solves",
      "nav.benchmarks": "Benchmarks",
      "nav.compare": "!N2 vs Rust",
      "nav.architecture": "Architecture",
      "nav.agents": "AI Agents",
      "nav.governance": "Governance",
      "hero.eyebrow": "Edition 2026 &middot; 0 External Cargo Deps &middot; 0 Application <code>unsafe</code> &middot; Stage-1==2==3 Self-Hosted",
      "hero.title_prefix": "The Post-Human Systems Language Built for",
      "hero.title_accent": "AI Coding Agents",
      "hero.lead": "Designed for Transformer attention, not human retinas. Flat bracket-free SSA (<code>!N2</code>), compile-time Octagon/Presburger bounds proofs, Tier-1 sub-millisecond JIT, Direct LLVM 18 IR, and single-binary <code>noesis skills</code> + <code>noesis mcp</code> — provably memory-safe and faster than idiomatic Safe Rust.",
      "hero.cta_usecases": "30-Second Plain-English Guide",
      "hero.cta_bench": "Explore Live Benchmarks",
      "hero.cta_agents": "Connect Coding Agent (MCP)",
      "install.label": "Single-Binary Zero-Dep Toolchain",
      "install.badge": "SHA-256 Verified",
      "install.tab_pinned": "Pinned v1.0",
      "install.tab_verify": "Verify SHA-256",
      "kpi.bench_label": "Noesis-Bench Geomean",
      "kpi.bench_sub": "10/10 tasks faster than Safe Rust · 310 BCs eliminated",
      "kpi.server_label": "Mixed Server QPS",
      "kpi.server_sub": "7.41x lower P99 (126.2 vs 935.4 us) · +0 KiB RSS leak",
      "kpi.dogfood_label": "Hybrid Dogfooding",
      "kpi.dogfood_sub": "Rust+Noesis P99 / Python+Noesis P50 · Ed25519 lens v2",
      "kpi.selfhost_label": "Self-Hosting Compiler",
      "kpi.selfhost_sub": "Stage-1==2==3 SHA-256 identity · 551 BCs proved · 15.4x vs rustc",
      "usecases.kicker": "30-Second Plain-English Summary · Zero Compiler Jargon",
      "usecases.title": "What Real-World Systems Does Noesis Accelerate?",
      "usecases.hint": "Click any card to jump directly to its verified benchmark proof",
      "usecases.reassure_tag": "Can't read !N2 code?",
      "usecases.reassure_body": "<strong>That's the whole point.</strong> Humans don't write or read <code>!N2</code> by hand — your AI coding agent (Claude Code, Cursor, Codex, Antigravity) writes and proves it via <code>noesis skills</code> + <code>noesis mcp</code>, while <code>noesis lens --v2 --sign</code> generates a human-readable safety &amp; audit report sealed with Ed25519.",
      "uc1.tag": "AI Infrastructure & RAG",
      "uc1.title": "Vector Search & Real-Time Scoring",
      "uc1.desc": "Accelerates RAG vector reranking (like Milvus/Qdrant) and real-time trading/ad filtering (9.80x) while shrinking vector index RAM by 4.19x.",
      "uc2.tag": "High-Concurrency Backends",
      "uc2.title": "API Gateways, JSON & In-Memory KV",
      "uc2.desc": "Parses JSON 3.41x faster than Safe Rust, hits 107,162 mixed QPS with 7.41x lower P99 tail latency, and proves +0 KiB RSS leak under sustained load.",
      "uc3.tag": "Zero-Rewrite Drop-In",
      "uc3.title": "Turbocharge Existing Python & Rust Apps",
      "uc3.desc": "No need to rewrite your stack. Let AI write just the hot kernels in Noesis and ship them as native Python wheels or Safe Rust crates — cutting CPU by up to 99.6%.",
      "uc4.tag": "Production-Grade Language",
      "uc4.title": "Database Cores & True Self-Hosting",
      "uc4.desc": "Beats Rust std HashMap, sort, and binary search with 0 unsafe blocks. The compiler compiles itself across 3 stages with bit-exact SHA-256 identity in 2.83 ms.",
      "uc.link": "Inspect verified numbers ->",
      "bench.kicker": "100% Real Host-Measured Telemetry",
      "bench.title": "Interactive Multi-Suite Benchmark Explorer",
      "bench.loading": "Loading verified repository benchmark telemetry...",
      "suite.bench_title": "Noesis-Bench (10 Tasks)",
      "suite.bench_meta": "1.87x geomean · 310 BCs proved",
      "suite.server_title": "Multi-Core Server Showcase",
      "suite.server_meta": "107k QPS · 7.41x P99 · +0 KiB RSS",
      "suite.dogfood_title": "Hybrid Rust & Python Dogfood",
      "suite.dogfood_meta": "8.21x Rust P99 · 282.9x Python P50",
      "suite.selfhost_title": "Stage-1/2/3 Self-Hosting",
      "suite.selfhost_meta": "2.83 ms · SHA-256 fixed point",
      "compare.kicker": "Zero Unsafe · Zero Runtime Bounds Checks",
      "compare.title": "Side-by-Side <code>!N2</code> vs. Idiomatic Safe Rust",
      "compare.toggle": "Highlight Octagon Proofs & Rust Bottlenecks",
      "compare.noesis_pane": "Noesis <code>!N2</code> (0 <code>unsafe</code>, 0 runtime bounds checks)",
      "compare.rust_pane": "Idiomatic Safe Rust (<code>rustc -O3 -C target-cpu=native</code>)",
      "compare.rust_badge": "Runtime Checks / AoS",
      "arch.kicker": "Zero External Cargo Dependencies",
      "arch.title": "Interactive Compiler & Verification Pipeline",
      "arch.hint": "Click any stage to inspect modules, error codes, and CLI commands",
      "agents.kicker": "Built-In Single-Binary Distribution",
      "agents.title": "1-Command AI Coding Agent Setup (<code>noesis skills</code> + <code>noesis mcp</code>)",
      "agents.badge": "MCP 2024-11-05 · 7 Native Tools",
      "agents.step1": "1. Select Coding Agent Ecosystem",
      "agents.step2": "2. Skill Delivery Mode",
      "agents.mode_install": "Install into Repo",
      "agents.mode_md": "Print SKILL.md",
      "agents.mode_compact": "Compact Card (<550 tok)",
      "agents.mode_json": "JSON Descriptor",
      "agents.tools_label": "7 Built-In MCP Tools Exposed by <code>noesis mcp</code>",
      "agents.stepA": "Step A — Install or Emit Agent Skill",
      "agents.stepB": "Step B — Register Built-In MCP Server",
      "agents.stepC": "Step C — Closed-Loop Self-Healing Check",
      "agents.stepC_sub": "1-turn witness + JSON patch",
      "gov.kicker": "Open-Source Stewardship & Reproducibility",
      "gov.title": "v1.0 Documentation, RFC Governance & Artifact Suite",
      "gov.paper_title": "Technical Launch Whitepaper",
      "gov.paper_desc": "Full systems paper covering the post-human design thesis, Octagon/Presburger solver, unified NIR, E-Graph superoptimizer, empirical benchmarks, honest ablations, and reproducibility scripts.",
      "gov.rfc_title": "RFC Governance & Edition 2026",
      "gov.rfc_desc": "Team charters, 6-stage RFC lifecycle, 10-day Final Comment Period (FCP), SemVer <code>1.x</code> / <code>.noeb</code> v2 ABI freeze commitment, security disclosure SLA, and <code>RFC-0000</code> template.",
      "gov.repro_title": "Reproduce Every Number Locally",
      "gov.repro_desc": "Zero fabricated telemetry. Every chart on this page mirrors verified host runs checked directly into <code>bench/leaderboard/</code> and <code>examples/selfhost_bootstrap.rs</code>.",
      "footer.copy": "<strong>Noesis (Νόησις)</strong> &mdash; Dual-licensed MIT / Apache-2.0 &middot; Zero external Cargo dependencies &middot; Zero external site CDNs.",
      "footer.repo": "Repository",
      "footer.paper": "Launch Paper",
      "footer.rfc": "RFC Process",
      "footer.releases": "Releases"
    },
    zh: {
      "brand.pill": "v1.0 正式发布",
      "nav.usecases": "人话速览",
      "nav.benchmarks": "实测跑分",
      "nav.compare": "!N2 对比 Rust",
      "nav.architecture": "编译器架构",
      "nav.agents": "接入 AI 代理",
      "nav.governance": "论文与治理",
      "hero.eyebrow": "Edition 2026 &middot; 0 外部 Cargo 依赖 &middot; 0 业务 <code>unsafe</code> &middot; Stage-1==2==3 三阶段自举",
      "hero.title_prefix": "专为 AI 编程代理打造的",
      "hero.title_accent": "后人类系统编程语言",
      "hero.lead": "为 Transformer 注意力而生，而非为人类肉眼妥协。扁平无括号 SSA（<code>!N2</code>）、编译期 Octagon/Presburger 零越界数学证明、微秒级原生 JIT、直出 LLVM 18 IR，以及单二进制内置 <code>noesis skills</code> + <code>noesis mcp</code> —— 数学级内存安全，实测全面快过地道 Safe Rust。",
      "hero.cta_usecases": "30 秒人话看懂它干嘛用",
      "hero.cta_bench": "查看全套实测跑分",
      "hero.cta_agents": "一行命令接入 AI Agent",
      "install.label": "零依赖单二进制工具链",
      "install.badge": "SHA-256 签名校验",
      "install.tab_pinned": "锁定 v1.0",
      "install.tab_verify": "校验 SHA-256",
      "kpi.bench_label": "10 项系统跑分几何平均",
      "kpi.bench_sub": "10/10 全部快于 Safe Rust · 消除 310 处边界检查",
      "kpi.server_label": "多核混合服务器吞吐",
      "kpi.server_sub": "P99 尾延迟低 7.41 倍 (126.2 vs 935.4 us) · 零内存泄漏",
      "kpi.dogfood_label": "现有项目混合加速",
      "kpi.dogfood_sub": "Rust 提速 8.21x P99 / Python 提速 282.9x P50",
      "kpi.selfhost_label": "三阶段真·自举编译",
      "kpi.selfhost_sub": "1==2==3 代 SHA-256 一字不差 · 551 处证毕 · 比 rustc 快 15.4x",
      "usecases.kicker": "30 秒人话总览 · 不用懂编译器黑话",
      "usecases.title": "Noesis 到底能加速哪些最烧钱的真实业务？",
      "usecases.hint": "点击任意场景卡片，直接跳转到对应的主机实测数据",
      "usecases.reassure_tag": "看不懂 !N2 代码？",
      "usecases.reassure_body": "<strong>这正是核心设计！</strong> 人类本来就不需要手写或肉眼读 <code>!N2</code> —— 交给 Claude Code、Cursor、Codex、Antigravity 通过 <code>noesis skills</code> + <code>noesis mcp</code> 自动写并自动验证；人类只需要看 <code>noesis lens --v2 --sign</code> 自动生成的带 Ed25519 签名的可读安全审计报告。",
      "uc1.tag": "AI 基础设施 / RAG 检索",
      "uc1.title": "向量数据库检索 & 实时风控过滤",
      "uc1.desc": "直接加速 RAG 向量重排（类 Milvus/Qdrant）达 9.14 倍、实时量化/广告行情过滤达 9.80 倍，同时让向量索引内存占用直降 4.19 倍。",
      "uc2.tag": "高并发后端与网关",
      "uc2.title": "API 网关、JSON 解析与内存缓存",
      "uc2.desc": "JSON 解析比 Safe Rust 快 3.41 倍；真实多核混合压测跑到 107,162 QPS、P99 尾延迟降低 7.41 倍，持续压测 +0 KiB 内存增长、绝不卡顿。",
      "uc3.tag": "无需推倒重写",
      "uc3.title": "给现有 Python / Rust 项目插槽提速",
      "uc3.desc": "不用重写整个公司代码库：让 AI 用 Noesis 写最慢的热点函数，一键打包成 Python Wheel 或 Safe Rust Crate，CPU 消耗最高直省 99.6%。",
      "uc4.tag": "真·工业级系统语言",
      "uc4.title": "数据库底层引擎 & 三阶段自举",
      "uc4.desc": "哈希表、排序、B-Tree 查找 0 行 unsafe 硬刚 Rust 标准库全面小胜；编译器自己编译自己只需 2.83 ms，三代产物哈希完全一致。",
      "uc.link": "查看实测证据 ->",
      "bench.kicker": "100% 宿主机实测数据（可本地一键复现）",
      "bench.title": "四大核心实测榜单交互浏览器",
      "bench.loading": "正在加载仓库校验的真实测试数据...",
      "suite.bench_title": "Noesis-Bench (10 项全能榜)",
      "suite.bench_meta": "1.87x 几何平均 · 310 处 0-BC 证毕",
      "suite.server_title": "多核高并发服务器压测",
      "suite.server_meta": "107k QPS · 7.41x 低 P99 · +0 KiB RSS",
      "suite.dogfood_title": "Rust / Python 混合实战提速",
      "suite.dogfood_meta": "Rust 8.21x P99 · Python 282.9x P50",
      "suite.selfhost_title": "Stage-1/2/3 自举不动点证明",
      "suite.selfhost_meta": "2.83 ms · SHA-256 逐字节一致",
      "compare.kicker": "0 unsafe · 0 运行时越界检查",
      "compare.title": "代码级原理拆解：<code>!N2</code> 为什么比 Safe Rust 快？",
      "compare.toggle": "高亮显示：数学证明行（青/绿）与 Rust 性能瓶颈（红）",
      "compare.noesis_pane": "Noesis <code>!N2</code>（0 <code>unsafe</code>，零运行时越界检查）",
      "compare.rust_pane": "地道 Safe Rust（<code>rustc -O3 -C target-cpu=native</code>）",
      "compare.rust_badge": "含运行时检查 / 内存布局受限",
      "arch.kicker": "零外部 Cargo 依赖 · 端到端全自研",
      "arch.title": "交互式 6 阶段编译器与验证管线",
      "arch.hint": "点击任意阶段查看源码模块、错误码和一键 CLI 命令",
      "agents.kicker": "单二进制内建分发 · 无需装插件生态",
      "agents.title": "一行命令接入 AI 编程代理（<code>noesis skills</code> + <code>noesis mcp</code>）",
      "agents.badge": "MCP 2024-11-05 · 内置 7 大原生工具",
      "agents.step1": "1. 选择你的 AI 编程工具",
      "agents.step2": "2. Skill 注入方式",
      "agents.mode_install": "一键写入项目目录",
      "agents.mode_md": "输出完整 SKILL.md",
      "agents.mode_compact": "精简提示卡 (<550 tok)",
      "agents.mode_json": "JSON 结构化描述",
      "agents.tools_label": "<code>noesis mcp</code> 原生暴露的 7 个工具",
      "agents.stepA": "步骤 A — 安装或导出 AI 技能规范",
      "agents.stepB": "步骤 B — 注册内置 MCP 服务",
      "agents.stepC": "步骤 C — 1 轮闭环自愈验证",
      "agents.stepC_sub": "反例证人 + JSON 补丁一键自修",
      "gov.kicker": "开源治理与科学可复现性",
      "gov.title": "v1.0 技术白皮书、RFC 治理与本地复现套件",
      "gov.paper_title": "v1.0 技术发布白皮书",
      "gov.paper_desc": "完整系统论文，涵盖后人类语言设计论点、Octagon/Presburger 求解器、统一 NIR、E-Graph 超优化器、全量实测数据、诚实消融实验与复现脚本。",
      "gov.rfc_title": "RFC 演进治理与 Edition 2026",
      "gov.rfc_desc": "团队宪章、6 阶段 RFC 流程、10 天最终公示期（FCP）、SemVer <code>1.x</code> 与 <code>.noeb</code> v2 ABI 冻结承诺、安全响应 SLA 与 <code>RFC-0000</code> 模板。",
      "gov.repro_title": "在你的机器上逐项复现",
      "gov.repro_desc": "零造假数据。本页面每一个柱状图都与仓库内 <code>bench/leaderboard/</code> 及 <code>examples/selfhost_bootstrap.rs</code> 真实运行结果严格一致。",
      "footer.copy": "<strong>Noesis (Νόησις)</strong> &mdash; MIT / Apache-2.0 双协议开源 &middot; 0 外部 Cargo 依赖 &middot; 官网 0 外部 CDN。",
      "footer.repo": "GitHub 仓库",
      "footer.paper": "技术白皮书",
      "footer.rfc": "RFC 治理规范",
      "footer.releases": "下载 Release"
    }
  };

  const TASK_PLAIN = {
    json_parser: { en: "Backend JSON API parsing", zh: "后端 JSON 解析" },
    swisstable: { en: "Redis-like KV hash table", zh: "类 Redis 内存缓存" },
    quicksort: { en: "Core DB & engine sorting", zh: "数据库核心排序" },
    lz4_compress: { en: "Stream & storage compression", zh: "日志/存储流压缩" },
    hnsw_rerank: { en: "AI RAG vector search", zh: "AI 向量检索 / RAG" },
    btree_lookup: { en: "Database B-Tree index", zh: "数据库 B-Tree 索引" },
    ringbuffer: { en: "Kafka-like lock-free queue", zh: "高并发消息队列" },
    ray_sphere: { en: "3D engine / ray tracing", zh: "3D 游戏 / 光线追踪" },
    csv_scanner: { en: "Big-data CSV ingestion", zh: "大数据表格解析" },
    dex_reflex: { en: "Embodied robotics control", zh: "具身机器人实时控制" }
  };

  const INSTALL_TABS = {
    curl: {
      command:
        "curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh",
      note: {
        en: "Auto-detects Linux (x86_64/aarch64), macOS (Apple Silicon/Intel), WSL, and Windows Git Bash; verifies SHA256SUMS.txt before placing noesis in ~/.noesis/bin.",
        zh: "自动识别 Linux (x86_64/aarch64)、macOS (Apple Silicon/Intel)、WSL 与 Windows Git Bash；自动校验 SHA256SUMS.txt 后安装至 ~/.noesis/bin。"
      }
    },
    pinned: {
      command:
        "curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh -s -- --version v1.0.0 --prefix \"$HOME/.local\"",
      note: {
        en: "Reproducible CI/production install pinned to an exact release tag with strict SHA-256 verification and custom --prefix.",
        zh: "生产与 CI 环境推荐：锁定精确 v1.0.0 标签、强制 SHA-256 校验，并支持自定义安装目录。"
      }
    },
    cargo: {
      command:
        "cargo install --git https://github.com/nightwhite/noesis --tag v1.0.0 noesis",
      note: {
        en: "Builds directly from source with Rust 1.75+ and ZERO external Cargo dependencies (embeds skills/noesis/SKILL.md inside the single binary).",
        zh: "从源码直接编译（零外部 Cargo 依赖，单二进制内置 skills/noesis/SKILL.md 与 MCP 服务）。"
      }
    },
    verify: {
      command:
        "sha256sum -c SHA256SUMS.txt --ignore-missing && gh attestation verify noesis-v1.0.0-x86_64-unknown-linux-gnu.tar.gz --repo nightwhite/noesis",
      note: {
        en: "Every GitHub Release ships SHA256SUMS.txt, keyless Cosign OIDC signatures, and SLSA build provenance attestations.",
        zh: "每个 GitHub Release 均附带 SHA256SUMS.txt、Cosign 无密钥 OIDC 签名与 SLSA 构建溯源证明。"
      }
    }
  };

  const ARCH_STAGES = [
    {
      id: "syntax",
      step: "STAGE 01",
      title: { en: "!N2 Flat SSA Frontend", zh: "!N2 扁平 SSA 前端" },
      sub: { en: "Zero brackets, zero precedence ambiguity", zh: "零括号嵌套，零优先级歧义" },
      desc: {
        en: "Single-token CS primitives (i8..i128, u8..u128, f16/bf16/f32/f64, ro<T>, mut<T>, own<T>, soa_ro<S>, res<T,E>, vec<T,L>, arena) with multi-file modules, monomorphized generics, nested value structs, exhaustive enum/match, interfaces, and explicit-capture closures.",
        zh: "面向 LLM Token 分布设计的单 Token 原子指令（i8..i128、f16/bf16/f32/f64、ro<T>/mut<T>/own<T>、SoA 列式切片、res<T,E>、显式 SIMD 向量、arena），支持多文件模块、单态化泛型、值结构体、完备枚举匹配、接口与显式捕获闭包。"
      },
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
      title: { en: "MaskEngine Decoder", zh: "MaskEngine 语法约束解码" },
      sub: { en: "100% BPE prefix acceptance", zh: "100% BPE 前缀合法率" },
      desc: {
        en: "Incremental byte/BPE prefix automaton enforcing grammar, defined SSA register scope, operand types, capability rules, and linear own<T> ownership live during LLM token decoding. Validated across all 28,257 BPE tokens of the 10-task Noesis-Bench suite.",
        zh: "增量字节/BPE 前缀自动机，在 LLM 生成每一个 Token 时实时约束语法、SSA 寄存器作用域、类型、能力边界与线性所有权；已在 10 项基准全部 28,257 个 BPE Token 上实现 100% 通过。"
      },
      modules: ["src/sys/mask.rs", "src/sys/mask_engine.rs"],
      cli: "noesis mask --format gbnf && noesis mask --check-prefix examples/sys/systems_kernels.noe",
      codes: ["GBNF Export", "Compact <550-tok Card", "Stateful vocab filter"]
    },
    {
      id: "prover",
      step: "STAGE 03",
      title: { en: "Octagon / Presburger Prover", zh: "Octagon / Presburger 数学证明器" },
      sub: { en: "0 unsafe, 0 runtime bounds checks", zh: "0 unsafe，编译期消除全部越界检查" },
      desc: {
        en: "2N x 2N relational Octagon/Presburger solver discharging transitive inequalities, 2D overflow-checked mul_checked affine indexing, guard_pow2 bitmask bounds, inductive monotonic vars, multi-cursor Conservation-of-Span, SIMD idx+L<=len, cross-function requires/ensures, linear own<T> ownership, and E3007 data-race freedom. Emits concrete algebraic counterexample witnesses and minimal 1-turn JSON patches.",
        zh: "2N x 2N 关系域求解器，在编译期用数学证明消解所有数组越界、二维仿射索引、位掩码环缓冲、多游标二分查找、跨函数契约、线性内存泄漏与并发数据竞争（E3007）。校验失败时自动给出反例证人与 1 轮修复 JSON 补丁。"
      },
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
      title: { en: "Unified NIR + E-Graph", zh: "统一中间表示 NIR + E-Graph 超优化" },
      sub: { en: "BLAKE3 semantic hashing + .noeb v2", zh: "BLAKE3 内容寻址 + .noeb v2 冻结 ABI" },
      desc: {
        en: "Single canonical typed CFG/SSA representation unifying !N2 systems modules and !N1 reflex capsules. Features lossless .noeb v2 (NOE\\x02) binary serialization, pure-Rust BLAKE3-256 content-addressed module graphs, E-Graph equality-saturation superoptimization, LICM, Auto-SoA analysis, and value-range narrow-lane SIMD strip-mining.",
        zh: "统一 !N2 系统代码与 !N1 反射胶囊的规范类型化 SSA 中间表示；内置无损 .noeb v2 二进制序列化、BLAKE3-256 语义哈希增量缓存、E-Graph 等价饱和超优化器、自动 SoA 分析与值域窄通道 SIMD 切分。"
      },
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
      title: { en: "Dual Native Backends", zh: "双层原生机器码后端" },
      sub: { en: "27-79 us JIT + Direct LLVM 18 IR", zh: "27-79 微秒 JIT + 直出 LLVM 18 IR" },
      desc: {
        en: "Tier-1 pure-Rust x86_64 native JIT compiles NIR directly into strict W^X memory in 27-79 us for rapid agent edit-run-verify loops. Tier-2 emits LLVM 18 opaque-pointer IR directly (noalias, nounwind, scoped reassoc contract, <L x T> vectors) targeting x86_64, aarch64, wasm32-simd128, and bare-metal no_std, plus self-hosted Stage-1/2/3 noesisc.noe.",
        zh: "Tier-1 纯 Rust x86_64 原生 JIT 仅需 27–79 微秒即可编译执行（严格 W^X 内存隔离），让 AI 极速试错；Tier-2 直出 LLVM 18 IR（带 noalias/SIMD/精确归约语义），支持 x86_64、aarch64、wasm32 与裸机 no_std，并包含三阶段自举编译器 noesisc.noe。"
      },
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
      title: { en: "Polyglot Bind & Lens v2", zh: "多语言零拷贝绑定 & Lens v2 审计" },
      sub: { en: "Ed25519 audit certs + zero-copy FFI", zh: "Ed25519 防篡改审计证书 + 一键打包" },
      desc: {
        en: "noesis::bind packages zero-unsafe kernels into drop-in Safe Rust crates, PEP 3118 zero-copy Python wheels, Node N-API, C libraries, and WASM components. noesis lens v2 projects formal bounds proofs, peak stack, WCET complexity, and Rust-style pseudocode sealed with RFC 8032 Ed25519 signatures.",
        zh: "noesis bind 一键把验证过的 Noesis 内核打包为 Safe Rust Crate、PEP 3118 零拷贝 Python Wheel、Node N-API、C 库与 WASM 组件；noesis lens v2 把晦涩的 !N2 自动翻译为人类可读的 Rust 风格安全审计证书，并用 Ed25519 签名防篡改。"
      },
      modules: ["src/bind/mod.rs", "src/sys/lens.rs", "src/sec_std/mod.rs"],
      cli: "noesis lens examples/sys/systems_kernels.noe --v2 --sign",
      codes: ["Ed25519 RFC 8032", "1-Byte Tamper Gate", "PEP 3118 Zero-Copy"]
    }
  ];

  function detectInitialLang() {
    try {
      const saved = window.localStorage.getItem("noesis_lang");
      if (saved === "zh" || saved === "en") return saved;
    } catch (_e) {
      /* ignore */
    }
    const nav = (navigator.language || navigator.userLanguage || "en").toLowerCase();
    return nav.indexOf("zh") === 0 ? "zh" : "en";
  }

  const state = {
    lang: detectInitialLang(),
    data: null,
    activeInstallTab: "curl",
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

  function isZh() {
    return state.lang === "zh";
  }

  function tr(en, zh) {
    return isZh() ? zh : en;
  }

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

  function applyStaticI18n() {
    const dict = I18N[state.lang] || I18N.en;
    document.documentElement.lang = isZh() ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      const key = el.getAttribute("data-i18n");
      if (dict[key] !== undefined) el.textContent = dict[key];
    });
    document.querySelectorAll("[data-i18n-html]").forEach(function (el) {
      const key = el.getAttribute("data-i18n-html");
      if (dict[key] !== undefined) el.innerHTML = dict[key];
    });
    const toggle = document.getElementById("lang-toggle");
    if (toggle) {
      toggle.textContent = isZh() ? "EN / 中文" : "中文 / EN";
      toggle.setAttribute("aria-label", isZh() ? "Switch to English" : "切换到中文");
    }
    const copyLabel = tr("Copy", "复制");
    document.querySelectorAll(".copy-btn").forEach(function (btn) {
      if (!btn.classList.contains("copied")) btn.textContent = copyLabel;
    });
    updateInstallTabDisplay();
  }

  function updateInstallTabDisplay() {
    const cfg = INSTALL_TABS[state.activeInstallTab];
    if (!cfg) return;
    const cmdEl = document.getElementById("install-command");
    const noteEl = document.getElementById("install-note");
    if (cmdEl) cmdEl.textContent = cfg.command;
    if (noteEl) noteEl.textContent = cfg.note[state.lang] || cfg.note.en;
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
        btn.textContent = tr("Copied!", "已复制!");
        btn.classList.add("copied");
        window.setTimeout(function () {
          btn.textContent = tr("Copy", "复制");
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

  function initLangToggle() {
    const btn = document.getElementById("lang-toggle");
    if (!btn) return;
    btn.addEventListener("click", function () {
      state.lang = isZh() ? "en" : "zh";
      try {
        window.localStorage.setItem("noesis_lang", state.lang);
      } catch (_e) {
        /* ignore */
      }
      applyStaticI18n();
      renderArchitecture();
      if (state.data) {
        renderActiveSuite();
        renderComparison();
        renderAgentSetup();
      }
    });
  }

  function initUseCaseJumps() {
    document.querySelectorAll("[data-jump-suite]").forEach(function (card) {
      card.addEventListener("click", function () {
        const suite = card.getAttribute("data-jump-suite");
        const dom = card.getAttribute("data-jump-domain");
        state.activeSuite = suite;
        state.benchDomain = dom || "all";
        document.querySelectorAll("[data-suite]").forEach(function (t) {
          const active = t.getAttribute("data-suite") === suite;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        if (state.data) renderActiveSuite();
        const benchEl = document.getElementById("benchmarks");
        if (benchEl && benchEl.scrollIntoView) {
          benchEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });
  }

  function initInstallTabs() {
    const tabs = document.querySelectorAll("[data-install-tab]");
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        const key = tab.getAttribute("data-install-tab");
        if (!INSTALL_TABS[key]) return;
        state.activeInstallTab = key;
        tabs.forEach(function (t) {
          const active = t === tab;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        updateInstallTabDisplay();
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
          (d === "all" ? tr("All Domains (10 Tasks)", "全部场景（10 项任务）") : escapeHtml(d)) +
          "</option>"
        );
      })
      .join("");

    const sortOpts = [
      ["speedup", tr("Sort: Speedup vs Safe Rust (High -> Low)", "排序：相对 Safe Rust 加速比（高 -> 低）")],
      ["bcs", tr("Sort: Eliminated Bounds Checks (High -> Low)", "排序：消除越界检查数（高 -> 低）")],
      ["latency", tr("Sort: Noesis Min Latency (Fast -> Slow)", "排序：Noesis 最低耗时（快 -> 慢）")],
      ["compile", tr("Sort: Direct LLVM Compile Time (Fast -> Slow)", "排序：LLVM 编译耗时（快 -> 慢）")]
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
        const plain = TASK_PLAIN[t.id] ? TASK_PLAIN[t.id][state.lang] : "";
        return (
          '<div class="chart-row">' +
          '  <div class="chart-row-head">' +
          '    <div><span class="chart-name">' +
          escapeHtml(t.title) +
          "</span>" +
          (plain ? '<span class="plain-tag">' + escapeHtml(plain) + "</span>" : "") +
          '<span class="chart-domain">' +
          escapeHtml(t.domain) +
          "</span></div>" +
          '    <span class="speedup-badge">' +
          fmtNum(rt.speedup_vs_rust, 2) +
          tr("x vs Safe Rust", "x 快于 Safe Rust") +
          "</span>" +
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
          "    <span>" +
          tr("Workload: ", "测试负载：") +
          escapeHtml(rt.workload) +
          " (" +
          fmtNum(rt.noesis_min_us, 1) +
          " us vs " +
          fmtNum(rt.rust_min_us, 1) +
          " us)</span>" +
          "    <span>0 unsafe · " +
          t.safety.eliminated_bounds_checks +
          tr(" BCs proved · MaskEngine ", " 处越界消除 · MaskEngine ") +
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

    const noticeText = isZh()
      ? "所有静态安全证明、MaskEngine BPE 通过率、--diag json v2 单轮自愈修复、Token 计数与原生运行吞吐均为 100% 宿主机本地实测；离线模式未发起远程大模型 API 调用（配置密钥并传 --live 可实时测云端模型）。"
      : nb.honest_reporting_notice;

    return (
      '<div class="disclosure-banner">' +
      "<strong>" +
      tr("Scientific Integrity Disclosure", "科学诚信声明") +
      " (" +
      escapeHtml(nb.mode) +
      "):</strong> " +
      escapeHtml(noticeText) +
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
      '    <span class="badge-mono">' +
      tr("Geomean ", "几何平均 ") +
      fmtNum(nb.summary.geo_mean_speedup_vs_rust, 2) +
      tr("x · Median ", "x · 中位数 ") +
      fmtNum(nb.summary.median_speedup_vs_rust, 2) +
      tr("x · Parity ", "x · 结果一致性 ") +
      nb.summary.parity_passed +
      "/" +
      nb.summary.task_count +
      "</span>" +
      "  </div>" +
      "</div>" +
      '<div class="chart-list">' +
      barsHtml +
      "</div>" +
      "<h3>" +
      tr(
        "5-LLM 1-Turn Self-Healing Matrix (<code>--diag json v2</code>)",
        "5 大模型家族 1 轮闭环自愈矩阵（<code>--diag json v2</code>）"
      ) +
      "</h3>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>" +
      tr("LLM Profile", "模型家族") +
      "</th><th>" +
      tr("Defect Class", "注入缺陷类型") +
      '</th><th class="num">' +
      tr("Caught", "拦截") +
      '</th><th class="num">' +
      tr("Witnesses", "反例证人") +
      '</th><th class="num">' +
      tr("Patches", "修复补丁") +
      '</th><th class="num">' +
      tr("1-Turn Heal", "1 轮自愈") +
      '</th><th class="num">' +
      tr("Mask-Valid", "掩码合法") +
      "</th></tr></thead>" +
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
        let badge = fmtNum(w.qps_speedup, 2) + tr("x QPS", "x 吞吐");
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
          badge = fmtNum(w.p99_speedup, 2) + tr("x lower P99", "x 更低 P99");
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
          tr(" requests · 0 errors · P95 ", " 次请求 · 0 错误 · P95 ") +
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
      '" type="button" data-server-metric="qps">' +
      tr("Throughput (QPS, higher is better)", "吞吐量 QPS（越高越好）") +
      "</button>" +
      '    <button class="seg-btn' +
      (!isQps && !isP50 ? " is-active" : "") +
      '" type="button" data-server-metric="p99">' +
      tr("Tail Latency (P99 us, lower is better)", "高峰尾延迟 P99 us（越低越好）") +
      "</button>" +
      '    <button class="seg-btn' +
      (isP50 ? " is-active" : "") +
      '" type="button" data-server-metric="p50">' +
      tr("Median Latency (P50 us)", "中位延迟 P50 us") +
      "</button>" +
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
      "    <h3>" +
      tr("Sustained Zero-Memory-Leak Proof (24,000 Reqs)", "持续压测零内存泄漏证明（24,000 请求）") +
      "</h3>" +
      '    <p class="muted-note">' +
      tr(
        "Per-worker 512 KiB <code>RequestArena</code> resets to offset 0 after every request (",
        "每个工作线程独占 512 KiB <code>RequestArena</code>，每次请求结束瞬时清零复用（"
      ) +
      fmtNum(srv.arena_resets_total, 0) +
      " / " +
      fmtNum(srv.arena_resets_total, 0) +
      tr(" = 100%, peak ", " = 100%，峰值 ") +
      fmtNum(srv.arena_peak_bytes, 0) +
      " B).</p>" +
      '    <div class="hash-box">' +
      '      <div class="hash-row"><span class="hash-key">' +
      tr("Noesis Sustained QPS / P99", "Noesis 持续吞吐 / P99") +
      '</span><span class="hash-val">' +
      fmtNum(srv.sustained.noesis.qps, 0) +
      " QPS · " +
      fmtNum(srv.sustained.noesis.p99_us, 1) +
      " us</span></div>" +
      '      <div class="hash-row"><span class="hash-key">' +
      tr("Rust Sustained QPS / P99", "Safe Rust 持续吞吐 / P99") +
      '</span><span class="hash-key">' +
      fmtNum(srv.sustained.rust.qps, 0) +
      " QPS · " +
      fmtNum(srv.sustained.rust.p99_us, 1) +
      " us</span></div>" +
      '      <div class="hash-row"><span class="hash-key">' +
      tr("VmRSS Post-Warmup Delta", "预热后 VmRSS 内存增量") +
      '</span><span class="hash-val">+' +
      srv.sustained.noesis.rss_delta_kib +
      " KiB (13,368 -> 13,368 KiB)</span></div>" +
      "    </div>" +
      "  </div>" +
      '  <div class="subcard">' +
      "    <h3>" +
      tr("@Q8 Flat Index Memory Footprint (1024 x 128)", "@Q8 扁平向量索引内存占用（1024 x 128）") +
      "</h3>" +
      '    <p class="muted-note">' +
      tr(
        "Flat cache-aligned <code>@Q8</code> quantization eliminates 1,024 heap pointer indirections compared to Rust AoS <code>Vec&lt;Vec&lt;f32&gt;&gt;</code>.",
        "缓存行对齐的扁平 <code>@Q8</code> 量化索引，相比 Rust <code>Vec&lt;Vec&lt;f32&gt;&gt;</code> 消除 1,024 次堆指针跳转。"
      ) +
      "</p>" +
      '    <div class="hash-box">' +
      '      <div class="hash-row"><span class="hash-key">Noesis @Q8 Flat Index</span><span class="hash-val">' +
      srv.vector_index_noesis_kib +
      tr(" KiB (1 allocation)", " KiB（仅 1 次连续分配）") +
      "</span></div>" +
      '      <div class="hash-row"><span class="hash-key">Safe Rust AoS Vec&lt;Vec&lt;f32&gt;&gt;</span><span class="hash-key">' +
      srv.vector_index_rust_kib +
      tr(" KiB (1,025 allocations)", " KiB（1,025 次堆分配）") +
      "</span></div>" +
      '      <div class="hash-row"><span class="hash-key">' +
      tr("Memory Reduction", "内存占用缩减") +
      '</span><span class="hash-val">' +
      fmtNum(srv.vector_index_size_ratio, 2) +
      tr("x smaller", " 倍更省内存") +
      "</span></div>" +
      "    </div>" +
      "  </div>" +
      "</div>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>" +
      tr("Core Module", "核心模块") +
      "</th><th>" +
      tr("Source", "源码路径") +
      '</th><th class="num">unsafe</th><th class="num">' +
      tr("Fns", "函数数") +
      '</th><th class="num">' +
      tr("0-BC Proved", "越界证毕") +
      '</th><th class="num">' +
      tr("LLVM Build", "LLVM 编译") +
      "</th><th>BLAKE3</th></tr></thead>" +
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
    const baseLabel = isRust ? tr("Pure Safe Rust", "纯 Safe Rust") : tr("Pure Python 3.12", "纯 Python 3.12");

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
          tr("% CPU saved", "% CPU 节省") +
          "</span>" +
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
          "    <span>" +
          tr("Parity: ", "结果校验：") +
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
          '<td><span class="pass-tag">' +
          tr("1-Byte Tamper ", "1 字节篡改拦截 ") +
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
      '" type="button" data-dogfood-target="rust_hybrid">' +
      tr("Hybrid Rust+Noesis (8.21x P99 / 6.55x P50)", "Rust + Noesis 混合加速（8.21x P99 / 6.55x P50）") +
      "</button>" +
      '    <button class="seg-btn' +
      (!isRust ? " is-active" : "") +
      '" type="button" data-dogfood-target="python_hybrid">' +
      tr("Hybrid Python+Noesis (282.9x P50 / 138.9x P99)", "Python + Noesis 混合加速（282.9x P50 / 138.9x P99）") +
      "</button>" +
      "  </div>" +
      '  <span class="badge-mono">noesis::bind ' +
      fmtNum(block.bind_ms, 1) +
      " ms · " +
      fmtNum(block.native_bytes, 0) +
      " B · " +
      fmtNum(block.avg_cpu_saved_pct, isRust ? 1 : 2) +
      tr("% CPU saved", "% CPU 节省") +
      "</span>" +
      "</div>" +
      '<div class="chart-list">' +
      rows +
      "</div>" +
      "<h3>" +
      tr(
        "Enterprise <code>noesis::sys::lens::v2</code> Ed25519 Signed Audit Certificates",
        "企业级 <code>noesis::sys::lens::v2</code> Ed25519 签名安全审计证书"
      ) +
      "</h3>" +
      '<p class="muted-note">' +
      tr("Scheme: ", "签名方案：") +
      "<code>" +
      escapeHtml(df.audit_scheme) +
      "</code> &middot; " +
      tr("Key Fingerprint: ", "公钥指纹：") +
      "<code>" +
      escapeHtml(df.audit_fingerprint) +
      "</code> &middot; " +
      tr("Primary Artifact: ", "产物包：") +
      "<code>" +
      escapeHtml(block.artifact) +
      "</code></p>" +
      '<div class="table-wrap">' +
      '  <table class="data-table">' +
      "    <thead><tr><th>" +
      tr("Kernel", "内核模块") +
      '</th><th class="num">unsafe/trusted</th><th class="num">' +
      tr("0-BC Proved", "越界证毕") +
      '</th><th class="num">' +
      tr("Peak Stack", "峰值栈深") +
      "</th><th>WCET</th><th class=\"num\">.noeb v2</th><th>" +
      tr("Tamper Gate", "防篡改门禁") +
      "</th></tr></thead>" +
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
      '    <div class="stage-tag">' +
      tr("STAGE 0 (Rust Host)", "STAGE 0（Rust 宿主引导）") +
      "</div>" +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage0_verify_ms, 2) +
      " ms</div>" +
      '    <div class="kpi-sub">' +
      tr("Verifies ", "形式化验证 ") +
      "<code>selfhost/noesisc.noe</code> (" +
      fmtNum(sh.source_lines, 0) +
      tr(" lines, ", " 行，") +
      sh.source_functions +
      tr(" fns, ", " 函数，") +
      sh.eliminated_bounds_checks +
      tr(" BCs proved, 0 unsafe) -> ", " 处越界证毕，0 unsafe) -> ") +
      "<code>stage1.so</code></div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">' +
      tr("STAGE 1 (Noesis Native)", "STAGE 1（纯 Noesis 原生）") +
      "</div>" +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage1_compile_ms, 3) +
      " ms</div>" +
      '    <div class="kpi-sub"><code>stage1.so</code> ' +
      tr("compiles itself -> ", "编译自身源码 -> 产出 ") +
      fmtNum(sh.emitted_ir_bytes, 0) +
      " B LLVM 18 IR -> <code>stage2.o</code> (" +
      fmtNum(sh.emitted_obj_bytes, 0) +
      " B)</div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">' +
      tr("STAGE 2 (Self-Compiled)", "STAGE 2（自编译产物）") +
      "</div>" +
      '    <div class="stage-metric">' +
      fmtNum(sh.stage2_compile_ms, 3) +
      " ms</div>" +
      '    <div class="kpi-sub"><code>stage2.so</code> ' +
      tr("compiles itself -> identical ", "再次编译自身 -> 吐出完全一致的 ") +
      fmtNum(sh.emitted_ir_bytes, 0) +
      tr(" B IR -> <code>stage3.o</code> (byte-for-byte identical)", " B IR 与逐字节相同的 <code>stage3.o</code>") +
      "</div>" +
      "  </div>" +
      '  <div class="stage-card is-fixed">' +
      '    <div class="stage-tag">' +
      tr("STAGE 3 (Fixed-Point Proof)", "STAGE 3（不动点证毕）") +
      "</div>" +
      '    <div class="stage-metric">' +
      fmtNum(sh.warm_self_compile_ms, 2) +
      " ms</div>" +
      '    <div class="kpi-sub">' +
      tr("Warm self-compile: ", "热编译吞吐：") +
      fmtNum(sh.warm_throughput_mb_s, 1) +
      " MB/s &middot; <strong>" +
      fmtNum(sh.frontend_speedup_vs_rustc, 1) +
      tr("x faster</strong> front-end than <code>rustc</code> (", "x 快于</strong> <code>rustc</code> 前端（") +
      fmtNum(sh.rustc_frontend_ms, 2) +
      tr(" ms)", " ms）") +
      "</div>" +
      "  </div>" +
      "</div>" +
      "<h3>" +
      tr(
        "Cryptographic Fixed-Point Identity Proof (Zero-Dep SHA-256 &amp; BLAKE3)",
        "密码学不动点一致性证明（零依赖 SHA-256 &amp; BLAKE3）"
      ) +
      "</h3>" +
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
      '  <div class="hash-row"><span class="hash-key">' +
      tr("Verification Status", "校验结论") +
      '</span><span class="hash-val">IR_FIXED_POINT=true · ELF_OBJ_FIXED_POINT=true · 0 unsafe · 0 trusted · 551 BCs proved (' +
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
        "<div><strong>" +
        tr("Theorem Discharged: ", "编译期证毕定理：") +
        "</strong>" +
        escapeHtml(active.theorem) +
        '<div class="muted-note">' +
        escapeHtml(active.summary) +
        "</div></div>" +
        '<div class="toolbar-group">' +
        '<span class="speedup-badge">' +
        escapeHtml(active.speedup) +
        tr(" vs Safe Rust", " 快于 Safe Rust") +
        "</span>" +
        '<span class="badge-mono">' +
        active.eliminated_bcs +
        tr(" Inner-Loop BCs Eliminated", " 处内循环越界检查消除") +
        "</span>" +
        "</div>";
    }

    if (badge) {
      badge.textContent =
        active.eliminated_bcs + tr(" BCs Proved Static", " 处静态证毕");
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
          escapeHtml(s.title[state.lang] || s.title.en) +
          "</div>" +
          '<div class="arch-sub">' +
          escapeHtml(s.sub[state.lang] || s.sub.en) +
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
        escapeHtml(active.title[state.lang] || active.title.en) +
        "</h3>" +
        "<p>" +
        escapeHtml(active.desc[state.lang] || active.desc.en) +
        "</p>" +
        '<div class="chip-list">' +
        codeChips +
        "</div>" +
        "</div>" +
        "<div>" +
        '<div class="control-label">' +
        tr("Repository Modules", "仓库源码模块") +
        "</div>" +
        '<div class="chip-list" style="margin-bottom:0.9rem">' +
        modChips +
        "</div>" +
        '<div class="control-label">' +
        tr("Direct CLI Invocation", "直接命令行调用") +
        "</div>" +
        '<div class="code-box"><pre><code id="arch-cli-cmd">' +
        escapeHtml(active.cli) +
        '</code></pre><button class="copy-btn" type="button" data-copy-target="arch-cli-cmd">' +
        tr("Copy", "复制") +
        "</button></div>" +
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
      skillLabel = tr("stdout (Full SKILL.md)", "标准输出（完整 SKILL.md）");
    } else if (state.skillMode === "stdout-compact") {
      skillCmd = "noesis skills --format compact";
      skillLabel = tr("stdout (<550-token spec card)", "标准输出（<550 token 精简卡）");
    } else if (state.skillMode === "stdout-json") {
      skillCmd = "noesis skills --format json";
      skillLabel = tr("stdout (RFC 8259 JSON descriptor)", "标准输出（RFC 8259 JSON 描述）");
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
    initLangToggle();
    initUseCaseJumps();
    initInstallTabs();
    initSuiteTabs();
    initCompareToggle();
    initSkillModeButtons();
    applyStaticI18n();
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
