# Noesis (`Νόησις`) —— 全球首门“后人类”通用系统级编程语言

> **为大模型自注意力机制而非人类视网膜设计：不挑任何模型（零样本秒懂）、无 `unsafe` 编译期形式化内存与边界安全、实测原生性能全面超越安全 Rust。**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [语言规范白皮书](docs/SPEC.md) | [路线图 (v0.1 → v1.0)](docs/ROADMAP.md) | [GitHub Project 看板 (#5)](https://github.com/users/nightwhite/projects/5)

---

## 核心哲学与三大设计宪法

历史上所有系统编程语言（C、C++、Go、Zig、Rust）都受制于同一个生理瓶颈：**人类的工作记忆上限（$7 \pm 2$ 个槽位）**。为了让人类肉眼读得懂，传统语言引入了复杂的语法糖、面向对象的 `AoS`（`Vec<Struct>`）布局、生命周期省略规则（Lifetime Elision）、宏展开与隐式类型转换。

当 **AI Coding Agent** 成为底层软件的主要编写者时，这些“人类人体工学”反而成了枷锁：
- **隐式语法糖拉低 AI 一次编译通过率**：AI 写 Rust 时 80% 的报错死在生命周期省略推断与复杂借用嵌套上，而非算法逻辑。
- **人类抽象习惯锁死了 2x–10x 的硬件极限性能**：安全 Rust 默认插入切片运行时越界检查（Bounds Check）、强制 IEEE-754 顺序浮点累加（阻断 AVX-512 FMA 向量化）、鼓励指针追逐的 `AoS` 结构；若想突破，人类只能写充满风险的 `unsafe` 与难以维护的多路状态机。

**Noesis**（古希腊语 *Νόησις*，“超越感官语言表象的纯粹理性直觉”）严格遵循**三大设计前提**：
1. **前提一：AI 是否天生极其擅长？** 拒绝人为生造晦涩密码本，100% 采用全球所有大模型预训练词表中最核心的单 Token 系统原语（`i64`, `u8`, `f32`, `ro<T>`, `mut<T>`, `soa_ro<S>`, `arena`, `res<T,E>`, `fma`, `ld`, `st`, `sel`, `reduce_add`, `while_lt`），配套 `noesis mask` GBNF 受限解码与 `--diag json` 机器反例诊断——**任何大模型无需微调，零样本一眼秒懂**。
2. **前提二：泛化性如何？** 图灵完备的通用指令式控制流、线性 `arena` 内存域、`split_mut` 独占切分、原生列式 `schema`/`soa<Schema>`、零栈展开 `res<T, E>` 与内联 `@Q8` 量化反射表无缝融合。
3. **前提三：站在 Rust 肩膀上，撕掉人类认知税**：默认不可变、独占线性切片/列能力（无需生命周期标注文法即可输出 `noalias`/`restrict`），并通过**编译期 Presburger 符号边界证明器**在**零 `unsafe` 关键字**的前提下 100% 静态消除热循环越界检查！

---

## 七大通用领域正面实测：Noesis `v0.3` (`!N2` 原生机器码) vs. Rust (`rustc -O3`)

本地一键复现全部七大基准（双方均开启 `-O3` 与完整宿主硬件 AVX-512/NEON 指令集 `-C target-cpu=native` / `-march=native`）：

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_vs_rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_json
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort
```

实测环境：Intel Xeon Platinum 8581C（`x86_64` AVX-512, Clang 18.1.3 / `rustc 1.100.0`），**Noesis 全程 0 `unsafe`**，**七大内核共 275 处热循环越界检查在编译期被数学证明并 100% 静态消除**：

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
