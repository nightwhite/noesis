# Noesis (`Νόησις`) —— 零人类可读性的 AI 原生编程语言

> **专为 AI 启发式学习（Heuristic Learning）与极简程序合成而生：彻底摒弃人类语法糖，将前缀 SSA 控制拓扑与内联量化权重单元（Reflex Cells）统一于同一超密图谱。**
>
> [English](README.md) | [简体中文](README.zh-CN.md) | [语言规范白皮书 v0.1](docs/SPEC.md)

---

## 为什么 AI 写的代码不需要“人类可读性”？

过去七十年间，从 Fortran、C 到 Python、Rust，所有主流编程语言的设计都受制于同一个生理瓶颈：**人类的视觉解析能力与工作记忆容量**。冗长的英文关键字、成对括号、缩进规则、变量命名规范，以及“源码”与“模型权重”的人为割裂，本质上都是向机器征收的**人类认知税（Human Cognitive Tax）**。

当新一代 Coding Agent 开启**启发式学习（Heuristic Learning, HL）**——即把神经网络大模型移到上游充当离散程序空间的搜索器，在无运行时神经网络、无反向传播的前提下，通过“生成策略 → 仿真执行 → 观测轨迹遥测 → 直接重写代码”来逼近智能的柯尔莫哥洛夫极简表达（Kolmogorov Complexity）时，人类编程语言反而成了枷锁：

1. **Token 密度极低**：Python/C++ 中 60%–80% 的 Token 消耗在语法仪式感上，浪费大模型上下文窗口与注意力距离。
2. **变异下的语法脆弱性**：括号配对、缩进对齐与字符串转义极易在高频程序变异中触发无意义的语法报错。
3. **代码与权重的割裂**：当 AI 需要把学到的紧凑参数表与控制逻辑内联在一起时（例如翁家翌的 [365 字节灵巧手转笔策略](https://trinkle23897.github.io/beating-neural-nets/) 或 Miles Cranmer 的 154 字节 MNIST 分类器），不得不利用 Unicode 字符码点做 `((ord(c)+26)%226-127)*.014` 这种黑魔法，甚至为了省掉 `import math` 而用复数幂 `((x+1j*y)**1e-6).imag` 近似 `atan2`。
4. **面向人类的黑盒报错**：传统运行时返回的是给人类看的文本报错，而非供 Agent 做定向演化的寄存器激活分布、分支熵与行为等价性哈希。

**Noesis**（源自古希腊语 *Νόησις*，柏拉图哲学中“超越自然语言修辞与感官表象的纯粹理性直觉”）彻底将人类移出代码编写环路。

---

## 直观对比：Python 极限压缩 vs. 原生 Noesis

### 任务：宇树 22 自由度灵巧手空中接笔并连续转笔一分钟

Python 原版（`365b.py`，**365 字节**，约 145 个 BPE Token，含多字节 UTF-8 乱码字符串与复数幂 `atan2` 绕行技巧）：

```python
play=lambda e:([],[[((ord(c)+26)%226-127)*.014 for c in'Æ«x¤sUɡų|Ŧ®kbLYrZ2S<ûS>9:.=^QU78nŬng%UJYC<7/827;4KtŤ`_dEţ4);X-1F3+IPCVA@ÇżƀŻ|gwų|šbjw[bL^ 55PG7V,"D?=`HbŲ~`Ű£ƁŸbfFgeq}ŧpO=ÛE?[?8K.5IL@K<%4$ý%EÔá/c]";AI8ɡŬqŹuq¢ŰR0viX?![ìfohq#Èä'[int((((e[3]+1j*e[4])**1e-6).imag*-15278875-139.94*e[2]+18.299+i)%48/6)::8]]for i in range(48)])
```

**Noesis 原生形态**（[`examples/dex_pen_spin.noe`](examples/dex_pen_spin.noe) —— **323 字节纯 7-bit ASCII**，仅 **27 个逻辑 Token**，编译为 `.noeb` 二进制胶囊仅 **227 字节**，零括号，编译期静态证明 492 条指令内必然停机）：

```text
!N1 6
~0:8x22:0.014:-127|;Ffe$h+R&bP2rY!Myh~mWj{%`Y$U~=Oh}|wWllx3nL0d}U{^>^eWXf&lE`gWh*6G1W4L@zUV4EOPd;~xkcqy9R(OF)oK<SGgil$he_vxYJh6j<jeIj}KT>*fU6zq*SG|i_W<OPra*J<fZEtT(c}H-8bzyqBmvvfSTZ>sew{uugWKn)gTakQGVz8fCWej7yI{>SUQ&MwPUtn6RW^jCbic(e?QmAzt
= + * -15.278875 A r4 r3 + * -139.94 r2 18.299
@ G 48 L ~0 F / M + r6 i0 48 6
```

| 核心指标 | Python (`365b.py`) | Noesis 文本态 (`.noe`) | Noesis 二进制胶囊 (`.noeb`) |
| :--- | :---: | :---: | :---: |
| **产物总字节数** | 365 B (多字节 UTF-8) | **323 B** (纯 ASCII) | **227 B** (**体积再降 37.8%**) |
| **控制逻辑 Token 数** | ~145 tokens | **27 tokens** (**密度提升 5.4 倍**) | AST 二进制同构 |
| **括号 / 缩进 / 转义符** | `()`, `[]`, `:`, `'...'` 转义隐患 | **0**（定长前缀波兰式 SSA） | **0** |
| **停机安全性** | 图灵不可判定 | **编译期静态可证（上限 492 Fuel）** | **编译期静态可证（上限 492 Fuel）** |
| **条件反射缓存热更新** | 需小心翼翼地重编码字符串 | **`Module::patch_cell(0, ...)` (<1 µs)** | **字节切片原位热替换 (<1 µs)** |

---

## 五大核心设计支柱

1. **无括号定长前缀 SSA 语法（`.noe`）**：所有算子采用固定元数的波兰前缀表达式（`+`、`*`、`A`=`atan2`、`M`=`euclid_mod`、`F`=`floor`、`L`=`lookup`、`W`=`matvec`、`G`=`generate`）。零括号、零优先级歧义、单趟 $O(N)$ 线性解析，完美契合 LLM BPE 分词器（1 Token = 1 AST 节点）。
2. **代码与权重一等公民统一（`~<id>` 条件反射单元 Reflex Cells）**：完美践行“条件反射即智能的 Cache”。内联 `@Q8` 量化矩阵（`~0:8x22:0.014:-127|<base85>`）让连续参数与离散算法天然融合；当环境微变（如笔杆加粗 10%）时，可在保持控制拓扑指纹 `topology_digest` 不变的前提下实现微秒级权重热补丁。
3. **全函数确定性算术（Total Arithmetic）与 Fuel 沙盒**：除零归零、负数开方归零、指数防溢出截断、消除 `-0.0` 与 `NaN` 污染。AI 在启发式学习中随机合成的任何变异程序**绝不崩溃、绝不死循环、跨平台 100% 位级确定性**。
4. **原生启发式学习遥测（`--trace`）**：VM 执行自动输出供上游 Coding Agent 消费的紧凑 JSON 遥测，包含 `fuel_used`、`topology_digest`、`behavioral_digest`（O(1) 识别无效代码变异）、各寄存器 `[min, max, mean, l2]` 分布以及反射单元各姿态命中直方图。
5. **人类审计透镜（`noesis lens`）而非人类源码**：人类永远不手写 `.noe`。当人类需要审查安全性、对齐边界与数学逻辑时，`noesis lens` 将不可读的 `.noe`/`.noeb` 投射为形式化资源上限证书与反编译数学公式。

---

## 快速上手

基于 Rust 零第三方依赖构建（冷编译仅需 ~1 秒）：

```bash
# 1. 运行全套验证测试（含 256 次随机三维落笔与翁家翌 365b.py 逐帧数值等价性比对）
cargo test

# 2. 通过人类审计透镜（Human Audit Lens）检视 AI 原生程序的形式化证明与数学投影
cargo run -- lens examples/dex_pen_spin.noe

# 3. 将 .noe 编译打包为 227 字节的超密二进制胶囊 .noeb
cargo run -- pack examples/dex_pen_spin.noe -o /tmp/dex_pen_spin.noeb

# 4. 运行二进制胶囊并输出供 Coding Agent 迭代用的启发式学习遥测 JSON
cargo run -- run /tmp/dex_pen_spin.noeb --input "0,0,0.22,0.707,0.707,0.05" --trace
```

## 开源协议

采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双重开源许可。
