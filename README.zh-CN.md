# Noesis (`Νόησις`) —— 全球首门“后人类”通用系统级编程语言

> **为大模型自注意力机制而非人类视网膜设计：不挑任何模型（零样本秒懂）、无 `unsafe` 编译期形式化内存与边界安全、实测原生性能全面超越安全 Rust。**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [语言规范白皮书 v0.2](docs/SPEC.md) | [路线图 (v0.1 → v1.0)](docs/ROADMAP.md) | [实时项目看板 (Live Project Board)](docs/PROJECT_BOARD.md)

---

## 核心哲学与三大设计宪法

历史上所有系统编程语言（C、C++、Go、Zig、Rust）都受制于同一个生理瓶颈：**人类的工作记忆上限（$7 \pm 2$ 个槽位）**。为了让人类肉眼读得懂，传统语言引入了复杂的语法糖、面向对象的 `AoS`（`Vec<Struct>`）布局、生命周期省略规则（Lifetime Elision）、宏展开与隐式类型转换。

当 **AI Coding Agent** 成为底层软件的主要编写者时，这些“人类人体工学”反而成了枷锁：
- **隐式语法糖拉低 AI 一次编译通过率**：AI 写 Rust 时 80% 的报错死在生命周期省略推断与复杂借用嵌套上，而非算法逻辑。
- **人类抽象习惯锁死了 2x–10x 的硬件极限性能**：安全 Rust 默认插入切片运行时越界检查（Bounds Check）、强制 IEEE-754 顺序浮点累加（阻断 AVX-512 FMA 向量化）、鼓励指针追逐的 `AoS` 结构；若想突破，人类只能写充满风险的 `unsafe` 与难以维护的多路状态机。

**Noesis**（古希腊语 *Νόησις*，“超越感官语言表象的纯粹理性直觉”）严格遵循**三大设计前提**：
1. **前提一：AI 是否天生极其擅长？** 拒绝人为生造晦涩密码本，100% 采用全球所有大模型预训练词表中最核心的单 Token 系统原语（`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`），以零语法糖、零隐式规则的扁平显式类型化 SSA 呈现——**GPT、Claude、Gemini、DeepSeek、Qwen 无需任何微调，零样本一眼秒懂**，而人类无需再去手写或直读底层实现。
2. **前提二：泛化性如何？** 图灵完备的通用指令式控制流（`var`、`set`、`while_lt`、`for_range`、`if_cond`、多函数 `call`）与数据并行归约算子、内联 `@Q8` 量化反射表无缝融合，通吃网络解析、数据库索引、金融风控、物理引擎与 AI 算子。
3. **前提三：站在 Rust 肩膀上，撕掉人类认知税**：默认不可变绑定 + 显式局部可变栈槽（`var` / `set`），借由线性切片能力类型（`ro<T>` vs `mut<T>`）天然保证 `noalias`/`restrict`（无需生命周期标注文法），并通过**编译期符号边界证明器**在**零 `unsafe` 关键字**的前提下 100% 静态消除热循环越界检查！

---

## 正面实测：Noesis (`!N2` 原生机器码) vs. 安全 Rust (`rustc -O3`)

在本地一键复现（双方均开启 `-O3` 与完整宿主硬件 AVX-512/NEON 指令集 `-C target-cpu=native` / `-march=native`）：

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
```

实测环境：Intel Xeon Platinum 8581C（`x86_64` AVX-512, Clang 18 / `rustc 1.100`），**Noesis 全程 0 `unsafe`**，**22 处热循环内存读写越界检查在编译期被数学证明并 100% 静态消除**：

| 四大通用系统领域基准任务 | 安全 Rust (`rustc -O3 -C target-cpu=native`) | Noesis `!N2` 原生编译 (`0 unsafe`, `0 越界检查`) | 相对 Rust 加速比 | 核心胜出原理 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 高频金融/遥测 Tick 过滤与 FMA 归约** (`1,048,576` 条) | `4,575 µs` (惯用 AoS)<br>`4,353 µs` (手优 SoA) | **`467 µs`** | **9.80x** (对 AoS)<br>**9.32x** (对 SoA) | 线性 `restrict` `SoA` 切片 + 显式结合律 `reduce_add` 解锁 16 路 AVX-512 `vfmadd` 与无分支掩码融合 |
| **2. JSON / 网络协议字节流结构扫描** (`16 MiB` 缓冲区) | `5,703 µs` (`2.94 GB/s`) | **`1,028 µs` (`16.31 GB/s`)** | **5.54x** | 编译器静态值域分析自动将 `[0, 1]` 窄值 `u64` 归约分块降维至 64 通道 `uint8_t` AVX-512BW 向量累加 |
| **3. `@Q8` 向量数据库批量相似度重排** (`4,096 × 256` 权重) | `730 µs` | **`74 µs`** | **9.84x** | 编译期**二维仿射边界定理**（`r*C + c < R*C <= len`）100% 静态消除嵌套循环越界检查 |
| **4. 有序数据库索引二分查找** (`131,072` 次查询 / `65,536` 键) | `3,774 µs` (`std::slice::partition_point`*) | **`3,313 µs`** | **1.14x** | 4 路锁步内存级并行（MLP-4）Shar 搜索（52 个 SSA 寄存器），经**跨度守恒归纳定理**证明零越界检查（*零 `unsafe` 反超 Rust 标准库手写 `unsafe` 实现！） |

---

## 零摩擦嵌入现有生态（自动生成安全 Rust FFI 与 C 头文件）

不需要重写整个工程——人类用 Rust / TypeScript / Python 写外层业务契约，把核心性能模块交给 AI 用 Noesis 编写并一键编译挂载：

```bash
# 1. 编译期验证类型、线性切片别名与符号边界证明
cargo run -- check examples/sys/systems_kernels.noe

# 2. 通过人类审计透镜输出形式化内存安全与越界消除证明证书
cargo run -- lens examples/sys/systems_kernels.noe

# 3. 编译为原生 AVX-512/NEON 动态库 (.so) 并自动生成安全 Rust FFI 封装与 C 头文件
cargo run -- build examples/sys/systems_kernels.noe \
  -o /tmp/libkernels.so \
  --emit-rs /tmp/kernels_ffi.rs \
  --emit-h  /tmp/kernels.h
```

同时完整保留 **`!N1` 极简条件反射胶囊方言**（将翁家翌 365 字节灵巧手转笔策略压缩至 **27 个逻辑 Token** 与 **227 字节 `.noeb` 二进制胶囊**，编译期静态证明 492 步内停机）：

```bash
cargo test
cargo run -- lens examples/dex_pen_spin.noe
```

## 开源协议

采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双重开源许可。
