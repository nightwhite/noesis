# Noesis (`Νόησις`) —— 全球首门“后人类”通用系统级编程语言

> **为大模型自注意力机制而非人类视网膜设计：不挑任何模型（零样本秒懂）、应用层 0 `unsafe` 编译期形式化内存与边界安全、实测原生性能全面超越安全 Rust。**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [语言规范白皮书](docs/SPEC.md) | [路线图 (v0.1 → v1.0)](docs/ROADMAP.md) | [完整进度看板](docs/PROJECT_BOARD.md) | [GitHub Project (#5)](https://github.com/users/nightwhite/projects/5)

[![总进度](https://img.shields.io/badge/v1.0%20对标%20Rust%20总盘-13%2F40%20PRs%20(33.9%25)-blue)](docs/PROJECT_BOARD.md)
[![测试](https://img.shields.io/badge/tests-163%20passed%20%7C%200%20failed-brightgreen)](tests/)
[![依赖](https://img.shields.io/badge/cargo%20依赖-0%20外部依赖-success)](Cargo.toml)
[![安全](https://img.shields.io/badge/应用层安全-0%20unsafe%20%7C%200%20越界检查-orange)](src/sys/prover.rs)

---

## 当前最新进度（`v0.4-dev` — M1–M3 全交付，M4 Wave 1 & Wave 2 已合并）

项目正在按照 **100% 对标 Rust 的 40 个 PR / 45 个 Issue 完备路线图** 通过多 Worktree Swarm 持续推进（详见 [PROJECT_BOARD.md](docs/PROJECT_BOARD.md) 与 [GitHub Project #5](https://github.com/users/nightwhite/projects/5)）。当前 `main` 分支已达 **`59,819` 行代码与测试、`163/163` 测试全绿、`0` 外部 Cargo 依赖、`0` Clippy 警告**：

- **✅ 统一 `NIR` 与无损 `.noeb` v2 二进制同构（[`src/nir/`](src/nir/mod.rs)）**：吸收 `!N1` 与 `!N2` 为统一显式 CFG/SSA 中间表示，内置纯 Rust **BLAKE3-256** 语义哈希（通过 18 组官方测试向量）、无损 `.noeb` v2（`NOE\x02`）胶囊（转笔策略仅 `359 B`，系统内核压缩 `-75%` 至 `-80.6%`）与 256 次落笔 bit-exact 的 `NirInterp`。
- **✅ 通用系统语言前端全栈（[`src/sys/frontend/`](src/sys/frontend/mod.rs)）**：多文件 `use` 模块与 `pub` 可见性/循环检测、编译期单态化泛型（`<T:Ord|Eq|Num|Int|Float>`）与泛型 `SoA`、任意嵌套值 `struct`、定长数组 `[T; N]`、多载荷代数 `enum` + 穷尽 `match`、`interface`/`impl` 静态约束、一等 `fn` 指针、显式捕获闭包、运行时 `dyn<Interface>` 派发、`.rodata` 常量表、`cfg(...)` 条件编译，以及零 `unsafe` 的 RFC 3629 UTF-8 `str`。
- **✅ `2N × 2N` Octagon/Presburger 证明器与线性所有权（[`prover.rs`](src/sys/prover.rs), [`octagon.rs`](src/sys/octagon.rs)）**：完整关系型 Octagon DBM 抽象域与反例见证提取、线性 `ro<T>`/`mut<T>`/`split_mut`/`arena` 与唯一所有权 `own<T>`（编译期拦截内存泄漏、double-free、use-after-move 与别名冲突）、跨函数 `requires`/`ensures` 契约，以及防溢出的 SIMD 向量边界证明（`idx + Lanes <= len`）。
- **✅ 扩展机器数值、对齐与显式可移植 SIMD（[`src/sys/`](src/sys/mod.rs)）**：支持 `i8..i128`、`u8..u128`、`usize`、`f16`/`bf16`/`f32`/`f64`、`bool`；零 UB 位/饱和/高位乘法原语（`clz`/`ctz`/`bswap`/`bitrev`/`rotl`/`rotr`/`add_sat`/`sub_sat`/`mul_hi`）；`align(16|32|64)` 对齐；以及一等可移植向量 `vec<T, Lanes>`（2–64 通道，原生降级至 AVX-512/AVX2/NEON）。
- **✅ 纯 Rust E-Graph 等价饱和中端超优化器（[`src/nir/opt/`](src/nir/opt/mod.rs)）**：Union-Find + 同余闭包、代价引导 FMA 融合、位掩码/移位强度削减、自动 CSE/DCE、循环不变式外提（LICM）、Auto-SoA 带宽分析与值域窄 SIMD 条带化规划（自动识别 64-wide `u8` AVX-512）。
- **✅ AI 原生工具链（[`mask.rs`](src/sys/mask.rs), [`diag.rs`](src/sys/diag.rs)）**：`noesis mask` GBNF 受限解码文法与精简提示卡，`noesis check --diag json` 结构化机器反例诊断（`E3001`–`E3006`）。
- **🎯 下一波次（`M4 Wave 3`）**：Tier-1 亚毫秒级内存直出 Native JIT（`#24`）与 Tier-2 直出 LLVM IR 后端 + 多目标链接器（`#25`），彻底摆脱外部 C 编译器依赖并收官 `v0.4`。

---

## 核心哲学与三大设计宪法

历史上所有系统编程语言（C、C++、Go、Zig、Rust）都受制于同一个生理瓶颈：**人类的工作记忆上限（$7 \pm 2$ 个槽位）**。为了让人类肉眼读得懂，传统语言引入了复杂的语法糖、面向对象的 `AoS`（`Vec<Struct>`）布局、生命周期省略规则、宏展开与隐式类型转换。

当 **AI Coding Agent** 成为底层软件的主要编写者时，这些“人类人体工学”反而成了枷锁：
- **隐式语法糖拉低 AI 一次编译通过率**：AI 写 Rust 时大多数编译错误死在生命周期省略推断与复杂借用嵌套上，而非算法逻辑。
- **人类抽象习惯锁死了 2x–10x 的硬件极限性能**：安全 Rust 默认插入运行时越界检查、强制 IEEE-754 顺序浮点累加（阻断 AVX-512 FMA 向量化）、鼓励指针追逐的 `AoS` 结构；若想突破，人类只能写充满风险的 `unsafe`。

**Noesis**（古希腊语 *Νόησις*，“超越感官语言表象的纯粹理性直觉”）严格遵循**三大设计前提**：
1. **前提一：AI 是否天生极其擅长？** 拒绝人为生造晦涩密码本，100% 采用全球所有大模型预训练词表中最核心的单 Token 系统原语（`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `own<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `vec<T,L>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`），配套 `noesis mask` GBNF 受限解码与 `--diag json` 机器反例诊断——**任何大模型无需微调，零样本一眼秒懂**。
2. **前提二：泛化性如何？** 多文件模块、单态化泛型、嵌套结构体、`[T; N]`、代数 `enum`/`match`、`interface`/`dyn`、显式闭包、线性 `arena` + `own<T>` + `split_mut`、原生列式 `schema`/`soa`、零栈展开 `res<T, E>`、可移植 SIMD 与内联 `@Q8` 量化反射表无缝融合。
3. **前提三：站在 Rust 肩膀上，撕掉人类认知税**：默认不可变、独占线性能力（无需生命周期标注文法即可输出 `noalias`/`restrict`），并通过**编译期 Octagon/Presburger 符号边界证明器**在应用层**零 `unsafe`** 的前提下 100% 静态消除热循环越界检查。

---

## 七大通用领域正面实测：Noesis 原生机器码 vs. Rust (`rustc -O3`)

本地一键复现全部七大基准（双方均开启 `-O3` 与完整宿主硬件 AVX-512/NEON 指令集 `-C target-cpu=native` / `-march=native`）：

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

实测环境：Intel Xeon Platinum 8581C（`x86_64` AVX-512, Clang 18.1.3 / `rustc 1.100.0`），**Noesis 全程 0 `unsafe`**，**七大基准内核共 275 处热循环越界检查在编译期被数学证明并 100% 静态消除**（全仓库验证套件累计已消除 309+ 处）：

| 七大通用系统领域基准任务 | Rust (`rustc -O3 -C target-cpu=native`) | Noesis `!N2` 原生编译 (`0 unsafe`, `0 越界检查`) | 相对 Rust 加速比 | 核心胜出原理 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 高频金融/遥测 Tick 过滤与 FMA 归约** (`1,048,576` 条) | `4,575 µs` (惯用 AoS)<br>`4,353 µs` (手优 SoA) | **`467 µs`** | **9.80x** (对 AoS)<br>**9.32x** (对 SoA) | 线性 `restrict` `SoA` + 显式结合律 `reduce_add` 解锁 16 路 AVX-512 `vfmadd` |
| **2. 网络/协议分隔符字节流扫描** (`16 MiB` 缓冲区) | `5,703 µs` (`2.94 GB/s`) | **`1,028 µs` (`16.31 GB/s`)** | **5.54x** | 静态值域 `[0, 1]` 推导自动分块降维至 64 通道 `uint8_t` AVX-512BW 向量累加 |
| **3. `@Q8` 向量数据库批量相似度重排** (`4,096 × 256` 权重) | `730 µs` | **`74 µs`** | **9.84x** | 编译期**二维仿射边界定理**（`r*C + c < R*C <= len`）消除嵌套循环越界检查 |
| **4. 有序数据库索引二分查找** (`131,072` 次查询 / `65,536` 键) | `3,774 µs` (`std::slice::partition_point`*) | **`3,313 µs`** | **1.14x** | 4 路锁步 MLP Shar 搜索 + **跨度守恒归纳证明**（*零 `unsafe` 反超 `libcore` 手写 `unsafe`） |
| **5. 零拷贝 JSON 结构磁带解析器** (`8 MiB`，完整字符串与反斜杠转义) | `10,468 µs` (`0.80 GB/s`)<br>`9,103 µs` (纯计数) | **`3,160 µs` (`2.65 GB/s`)**<br>**`2,524 µs` (`3.32 GB/s`)** | **3.31x** (磁带)<br>**3.61x** (计数) | 无分支引号/转义状态机 + 滞后写入游标证明（`%w <= %i < len`），100% 字节偏移一致 |
| **6. 开放寻址 SwissTable 哈希查找** (`524,288` 混合命中/未命中查询) | `11,855 µs` (`22.61 ns/op`, 默认 SipHash)<br>`4,631 µs` (`8.83 ns/op`, 同哈希 `hashbrown`*) | **`3,796 µs` (`7.24 ns/op`)** | **3.12x** (默认)<br>**1.22x** (同哈希*) | `guard_pow2` 位掩码边界定理（消除 `101` 处越界）+ SWAR8 控制字节并行匹配 + 双级预取 |
| **7. 原位混合快速排序** (`262,144` `u64` — 随机 / 近有序 / 少唯一值) | `4,206 µs` / `4,622 µs` / `968 µs`<br>(`std::slice::sort_unstable`*) | **`3,978 µs` / `4,176 µs` / `884 µs`** | **1.06x – 1.11x** | 零堆分配 `arena_alloc` 显式栈 + 消除 `146` 处越界 + 19/60-CAS 无分支排序网络（*全分布反超 Rust 标准库 `unsafe`！） |

---

## 快速上手与完整 CLI 工作流

```bash
# 运行全部 163 项单元、形式化证明、E-Graph、NIR 与原生执行测试（0 外部 Cargo 依赖）
cargo test

# 1. 编译期验证类型、线性所有权、契约与边界证明（人类视图 / Agent JSON 反例诊断）
cargo run -- check examples/sys/systems_kernels.noe
cargo run -- check examples/sys/systems_kernels.noe --diag json

# 2. 导出大模型受限解码 GBNF 文法或零样本精简规范卡
cargo run -- mask --format gbnf
cargo run -- mask --format prompt

# 3. 查看统一 NIR CFG/SSA 与确定性 BLAKE3-256 结构哈希
cargo run -- nir examples/sys/systems_kernels.noe --hash

# 4. 打包无损 .noeb v2 二进制胶囊并输出形式化审计证书
cargo run -- pack examples/sys/systems_kernels.noe -o /tmp/kernels.noeb
cargo run -- lens /tmp/kernels.noeb

# 5. 编译为原生 AVX-512/NEON 动态库 (.so) 并自动生成安全 Rust FFI 与 C 头文件
cargo run -- build examples/sys/systems_kernels.noe \
  -o /tmp/libkernels.so \
  --emit-rs /tmp/kernels_ffi.rs \
  --emit-h  /tmp/kernels.h

# 6. 运行 227B/359B 灵巧手转笔条件反射胶囊（!N1 与统一 NIR 双引擎 256 次落笔 bit-exact 一致）
cargo run -- lens examples/dex_pen_spin.noe
cargo run -- run examples/dex_pen_spin.noe --input "0,0,0.22,0.707,0.707,0.05" --trace
```

## 开源协议

采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双重开源许可。
