# Noesis (`Νόησις`) —— 全球首门“后人类”通用系统级编程语言

> **为大模型自注意力机制而非人类视网膜设计：不挑任何模型（零样本秒懂）、应用层 0 `unsafe` 编译期形式化内存与边界安全、实测原生性能全面超越安全 Rust。**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [语言规范白皮书](docs/SPEC.md) | [架构路线图](docs/ROADMAP.md) | [项目看板](docs/PROJECT_BOARD.md)

[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue)](LICENSE-MIT)
[![依赖](https://img.shields.io/badge/cargo%20依赖-0%20外部依赖-success)](Cargo.toml)
[![安全](https://img.shields.io/badge/应用层安全-0%20unsafe%20%7C%200%20越界检查-orange)](src/sys/prover.rs)

---

## 核心哲学与三大设计宪法

历史上所有系统编程语言（C、C++、Go、Zig、Rust）都受制于同一个生理瓶颈：**人类的工作记忆上限（$7 \pm 2$ 个槽位）**。为了让人类肉眼读得懂，传统语言引入了复杂的语法糖、面向对象的 `AoS`（`Vec<Struct>`）布局、生命周期省略规则、宏展开与隐式类型转换。

当 **AI Coding Agent** 成为底层软件的主要编写者时，这些“人类人体工学”反而成了枷锁：
- **隐式语法糖拉低 AI 一次编译通过率**：AI 写 Rust 时大多数编译错误死在生命周期省略推断与复杂借用嵌套上，而非算法逻辑。
- **人类抽象习惯锁死了 2x–10x 的硬件极限性能**：安全 Rust 默认插入运行时越界检查、强制 IEEE-754 顺序浮点累加（阻断 AVX-512 FMA 向量化）、鼓励指针追逐的 `AoS` 结构；若想突破，人类只能写充满风险的 `unsafe`。

**Noesis**（古希腊语 *Νόησις*，“超越感官语言表象的纯粹理性直觉”）严格遵循**三大设计前提**：
1. **前提一：AI 是否天生极其擅长？** 拒绝人为生造晦涩密码本，100% 采用全球所有大模型预训练词表中最核心的单 Token 系统原语（`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `vec<T,L>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`），配套 `noesis mask` GBNF 受限解码与 `--diag json` 机器反例诊断——**任何大模型无需微调，零样本一眼秒懂**。
2. **前提二：泛化性如何？** 多文件模块、单态化泛型、嵌套值结构体、定长数组 `[T; N]`、代数 `enum`/`match`、`interface`/`impl` 与 `dyn<Interface>`、显式捕获闭包、线性 `arena`/`own<T>`/`split_mut`、原生列式 `schema`/`soa`、零栈展开 `res<T, E>`、可移植 SIMD 与内联 `@Q8` 量化反射表无缝融合。
3. **前提三：站在 Rust 肩膀上，撕掉人类认知税**：默认不可变、独占线性能力（无需生命周期标注文法即可输出 `noalias`/`restrict`），并通过**编译期 Octagon/Presburger 符号边界证明器**在应用层**零 `unsafe`** 的前提下 100% 静态消除热循环越界检查。

---

## 核心语言与编译器特性

- **双层原生后端 —— 亚毫秒 `x86_64` JIT 与直出 LLVM 18 IR（零 C 中间层）**：
  - **Tier-1 原生 `x86_64` JIT (`noesis run --jit`)**：纯 Rust 机器码发射器，**27–79 µs** 将 `NIR` 编译进严格 W^X 保护的可执行内存页，赋能 AI Agent 极速编写-执行-验证闭环。
  - **Tier-2 直出 LLVM 18 IR 与多目标原生链接器 (`noesis build`)**：跳过 C11 中间层直接从优化后 `NIR` 发射 LLVM 18 不透明指针 IR（`noalias`、`nounwind`、`reassoc contract`、窄通道 SIMD 条带化、`<L x T>` 向量），原生支持 `x86_64`（可执行程序/`.so`/`.a`/`.o`）、`aarch64`、`wasm32-simd128` 与裸机 `no_std`。
- **编译期形式化安全与边界证明（0 `unsafe`）**：内置 `2N × 2N` 关系型 Octagon/Presburger 求解器，在编译期静态证明切片边界、二维仿射分块、2 的幂次位掩码、跨函数 `requires`/`ensures` 契约、SIMD 向量范围（`idx + Lanes <= len`）以及唯一所有权 `own<T>` 恰好消费一次，零运行时越界检查并输出具体反例见证。
- **原生列式 `SoA`、扩展数值与可移植 SIMD**：一等 `schema`/`soa_ro`/`soa_mut` 列式数据表、`align(16|32|64)` 缓存行对齐、`i8..i128` / `u8..u128` / `f16` / `bf16` / `f32` / `f64` 完整机器类型、零 UB 位/饱和/高位乘法原语，以及原生降级到 AVX-512 / AVX2 / NEON / WASM SIMD128 的 `vec<T, Lanes>`。
- **统一 `NIR`、纯 Rust E-Graph 超优化器与无损 `.noeb` v2**：将通用系统模块与紧凑条件反射胶囊统一为显式 CFG/SSA `NIR`，内置纯 Rust BLAKE3-256 语义哈希、无损 `.noeb` v2 二进制编解码、等价饱和 FMA/位掩码/CSE 重写、LICM、Auto-SoA 分析与值域窄 SIMD 条带化规划。
- **零开销通用前端**：多文件 `use` 模块与 `pub` 可见性/循环依赖检测、编译期单态化泛型与泛型 `SoA`、任意嵌套 `struct` 与 `[T; N]`、多载荷穷尽 `enum`/`match`、`interface`/`impl`、`fn` 指针与显式闭包、运行时 `dyn<Interface>`、`.rodata` 常量表、`cfg(...)` 条件编译，以及零 `unsafe` 的 RFC 3629 UTF-8 `str`。
- **生产级 `noesis::core`（`no_std`）与 `noesis::std` 标准库**：
  - **`noesis::core`（`no_std`、0 `unsafe`、0 libc）**：9 个纯 Noesis `!N2` 模块（`arena_vec`、`swisstable`、`btree`、`sort`、`json_tape`、`lz4`、`blake3`、`utf8`、`q8_tensor`），原生编译至宿主共享库与裸机 ELF 目标文件。
  - **多核工作窃取并发与零拷贝完成环异步运行时**：零依赖 Chase-Lev 工作窃取线程池（`par_for`/`par_reduce`/`par_join`、`atomic<u32|u64>` 与编译期 `E3007` 数据竞争证明）、Linux `io_uring`/`epoll` + macOS `kqueue` + Windows `IOCP` 完成环、`OwnedBuf` 零拷贝移交与零 `Pin` 有界 `ArenaExecutor` 协程调度器。
  - **完整系统、网络、安全与数据标准库**：`std::sync`（`Mutex`/`RwLock`/无锁 MPMC `Channel`/`Barrier`/`Once`/TLS）、`std::net`（TCP/UDP/Unix Socket）、零拷贝 `std::fs` 与 `std::http`（HTTP/1.1 Keep-Alive/Chunked 服务端与客户端）、进程/环境变量/POSIX+Windows 路径/信号/定时器，以及 `#![forbid(unsafe_code)]` TLS 1.3/HTTPS、OS CSPRNG、恒定时间 `SHA-256`/`HKDF`/`ChaCha20-Poly1305`/`X25519`/`Ed25519`、`LZ4`/`Gzip`/`Zstd` 流式压缩、零分配格式化与线性时间防 ReDoS 正则引擎。
  - **能力隔离的 `trusted` 硬件与 FFI 边界**：应用层默认 0 `unsafe` / 0 `trusted`（`E3008` 强制拦截），仅面向内核/驱动/C 互操作开放显式能力门控的 `!N2 trusted` 模块（`extern "C"`、`repr(C)`、`volatile` MMIO、结构化内联 `asm`）并输出 `noesis lens` 审计证书。
- **单二进制 AI 原生工具链（`noesis skills`、`noesis mcp`、`noesis mask`、`noesis tune`）**：
  - **零额外安装的 Agent 集成**：单文件零依赖二进制内置 `noesis skills` 直接输出通用 Coding Agent `SKILL.md`（支持可选 `noesis skills install`），内置 `noesis mcp` 直接提供零依赖 stdio JSON-RPC MCP 服务（`noesis_check` / `noesis_mask` / `noesis_jit_run` / `noesis_build` / `noesis_tune` / `noesis_lens` / `noesis_skills`）。
  - **类型与寄存器状态感知受限解码（`MaskEngine`）**：支持任意 BPE/字节前缀增量验证，在 Token 采样期实时约束语法、已定义 SSA 寄存器、操作数类型、读写能力与 `own<T>` 线性所有权。
  - **1 轮自愈反例见证诊断（`--diag json`）**：直接从 Octagon/Presburger 求解器提取具体反例赋值（`witness`）并生成最小可执行 JSON 补丁（`insert_before_line`、`snippet`）。
  - **混合可微优化器（`noesis tune`）**：基于 `NIR` 前向对偶数 AutoDiff 与纯 Rust CMA-ES，在毫秒级内对 `@Q8`/`@Q4` 反射权重和标量常量完成连续调优。

---

## 原生性能实测：Noesis 原生机器码 vs. Rust (`rustc -O3`)

本地一键复现全部七大内核基准、十任务 [`Noesis-Bench` 评测榜单](bench/leaderboard/LEADERBOARD.md) 以及多核全栈 [`HTTP/Vector-KV 服务端压测`](bench/leaderboard/SERVER_SHOWCASE.md)（双方均开启 `-O3` 与完整宿主硬件 AVX-512/NEON 指令集 `-C target-cpu=native` / `-march=native`）：

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example server_showcase
RUSTFLAGS="-C target-cpu=native" cargo run --release --example noesis_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

实测环境：Intel Xeon Platinum 8581C（`x86_64` AVX-512, Linux `io_uring`, Clang 18.1.3 / `rustc 1.100.0`），**Noesis 全程 0 `unsafe`**：
- **多核全栈 HTTP/1.1 + JSON + SwissTable KV + `@Q8` 向量检索服务端**：综合 QPS 几何平均超越安全 Rust 基线 **2.06x**（混合全栈 **107,162 QPS** vs 37,537 QPS，P99 延迟低 **7.41x**：**126.2 µs** vs 935.4 µs；24,000 次持续压测预热后 RSS 增长 **+0 KiB**，单请求 Arena 归零无泄漏）。
- **十任务系统基准（`Noesis-Bench`）**：**10/10** 通用任务全面快于安全 Rust（几何平均加速比 **1.87x**，编译期静态消除 **310** 处越界检查）。

| 七大通用系统领域基准任务 | Rust (`rustc -O3 -C target-cpu=native`) | Noesis 原生编译 (`0 unsafe`, `0 越界检查`) | 相对 Rust 加速比 | 核心胜出原理 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 高频金融/遥测 Tick 过滤与 FMA 归约** (`1,048,576` 条) | `4,575 µs` (惯用 AoS)<br>`4,353 µs` (手优 SoA) | **`467 µs`** | **9.80x** (对 AoS)<br>**9.32x** (对 SoA) | 线性 `restrict` `SoA` + 显式结合律 `reduce_add` 解锁 16 路 AVX-512 `vfmadd` |
| **2. 网络/协议分隔符字节流扫描** (`16 MiB` 缓冲区) | `5,703 µs` (`2.94 GB/s`) | **`1,028 µs` (`16.31 GB/s`)** | **5.54x** | 静态值域 `[0, 1]` 推导自动分块降维至 64 通道 `uint8_t` AVX-512BW 向量累加 |
| **3. `@Q8` 向量数据库批量相似度重排** (`4,096 × 256` 权重) | `730 µs` | **`74 µs`** | **9.84x** | 编译期**二维仿射边界定理**（`r*C + c < R*C <= len`）消除嵌套循环越界检查 |
| **4. 有序数据库索引二分查找** (`131,072` 次查询 / `65,536` 键) | `3,774 µs` (`std::slice::partition_point`*) | **`3,313 µs`** | **1.14x** | 4 路锁步 MLP Shar 搜索 + **跨度守恒归纳证明**（*零 `unsafe` 反超 `libcore` 手写 `unsafe`） |
| **5. 零拷贝 JSON 结构磁带解析器** (`8 MiB`，完整字符串与反斜杠转义) | `10,468 µs` (`0.80 GB/s`)<br>`9,103 µs` (纯计数) | **`3,160 µs` (`2.65 GB/s`)**<br>**`2,524 µs` (`3.32 GB/s`)** | **3.31x** (磁带)<br>**3.61x** (计数) | 无分支引号/转义状态机 + 滞后写入游标证明（`%w <= %i < len`），100% 字节偏移一致 |
| **6. 开放寻址 SwissTable 哈希查找** (`524,288` 混合命中/未命中查询) | `11,855 µs` (`22.61 ns/op`, 默认 SipHash)<br>`4,631 µs` (`8.83 ns/op`, 同哈希 `hashbrown`*) | **`3,796 µs` (`7.24 ns/op`)** | **3.12x** (默认)<br>**1.22x** (同哈希*) | `guard_pow2` 位掩码边界定理（消除 `101` 处越界）+ SWAR8 控制字节并行匹配 + 双级预取 |
| **7. 原位混合快速排序** (`262,144` `u64` — 随机 / 近有序 / 少唯一值) | `4,206 µs` / `4,622 µs` / `968 µs`<br>(`std::slice::sort_unstable`*) | **`3,978 µs` / `4,176 µs` / `884 µs`** | **1.06x – 1.11x** | 零堆分配 `arena_alloc` 显式栈 + 消除 `146` 处越界 + 19/60-CAS 无分支排序网络（*全分布反超 Rust 标准库 `unsafe`！） |

---

## 快速上手

```bash
# 运行完整测试套件（零外部 Cargo 依赖）
cargo test

# 直接打印内置 Coding Agent SKILL.md，或启动单二进制内置 MCP 服务（零额外安装）
cargo run -- skills
cargo run -- skills --format compact
cargo run -- mcp

# 编译期验证类型、线性所有权、契约与边界证明（JSON 诊断附带反例见证与 1 轮自愈补丁）
cargo run -- check examples/sys/systems_kernels.noe
cargo run -- check examples/sys/systems_kernels.noe --diag json

# 通过亚毫秒 Tier-1 x86_64 原生 JIT 即刻运行
cargo run -- run --jit examples/sys/systems_kernels.noe \
  --fn json_delim_scan --args "[123,34,97,34,58,49,125]"

# 通过直出 LLVM 18 IR（零 C 中间层）交叉编译至多平台产物
cargo run -- build examples/sys/systems_kernels.noe -o /tmp/libkernels.so \
  --emit-ll /tmp/kernels.ll --emit-rs /tmp/kernels_ffi.rs --emit-h /tmp/kernels.h
cargo run -- build examples/sys/systems_kernels.noe --target aarch64 --crate-type obj -o /tmp/kernels_arm64.o
cargo run -- build examples/sys/systems_kernels.noe --target wasm32 --crate-type obj -o /tmp/kernels_wasm.o
cargo run -- build examples/sys/systems_kernels.noe --target no_std --crate-type obj -o /tmp/kernels_nostd.o

# 受限解码（GBNF 文法 / 精简规范卡 / 类型与寄存器状态感知前缀检查）
cargo run -- mask --format gbnf
cargo run -- mask --check-prefix examples/sys/systems_kernels.noe

# 查看统一 NIR CFG/SSA、打包 .noeb v2 胶囊并输出形式化审计证书
cargo run -- nir examples/sys/systems_kernels.noe --hash
cargo run -- pack examples/sys/systems_kernels.noe -o /tmp/kernels.noeb
cargo run -- lens /tmp/kernels.noeb

# 运行灵巧手转笔条件反射胶囊（227B .noeb v1 / 359B .noeb v2）
cargo run -- lens examples/dex_pen_spin.noe
cargo run -- run examples/dex_pen_spin.noe --input "0,0,0.22,0.707,0.707,0.05" --trace
```

## 开源协议

采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双重开源许可。
