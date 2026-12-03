# FlashKDA (TileLang / gfx950) 逐行代码解读

本文档逐行 / 逐段讲解 `flash_kda_fwd.py`,面向想读懂这份 TileLang KDA 前向实现的读者。
主线聚焦**最快、最完整的变长（varlen）`chunk=64` 权重更新（WU）流水线**——这是默认路径，
六个 kernel 串起来就是整个前向。定长（fixed）路径是它的孪生，结构相同、少了 packed 寻址，
文末统一说明。

> 阅读建议：先看 §1 算法总览建立心智模型，再按 §4 的六个 kernel 顺序逐行读。
> 每个 kernel 前有「它算什么 / 输入输出 / 并行方式」三行摘要，再逐行注解。

---

## 1. 算法总览：KDA 是什么

> 定义严格依据原始论文 **《Kimi Linear: An Expressive, Efficient Attention Architecture》**
> （Kimi Team，arXiv:2510.26692，2025），KDA = Kimi Delta Attention。

### 1.0 论文中的 KDA 定义

KDA 是一种**线性注意力**模块，它在 **Gated DeltaNet（GDN）** 的基础上引入**更细粒度的门控**，
从而更高效地利用有限的有限状态 RNN 记忆。它维护一个矩阵值状态 `S_t`（`d_k × d_v`），核心递推
（论文 Eq. 1）为：

```
S_t = (I − β_t k_t k_tᵀ) · Diag(α_t) · S_{t-1} + β_t k_t v_tᵀ
o_t = S_tᵀ q_t
```

**怎么读这个递推**（`S_{t-1}` 从右往左依次经过三步变换）：

- `S_{t-1}` 是一块 **记忆矩阵**（`d_k × d_v`，把 key 空间映到 value 空间）；`q_t/k_t/v_t` 是当前 token 的 query/key/value 向量。
- **① 遗忘**：`Diag(α_t) · S_{t-1}` —— 用逐通道衰减率 `α_t`（每个 key 维一个 0~1 的数）把旧记忆逐行缩小，"渐渐忘掉"。
- **② 擦除**：`(I − β_t k_t k_tᵀ) · (…)` —— 把旧记忆里"和当前 key `k_t` 相似"的那部分减掉，`β_t` 控制擦多狠（这就是 delta rule）。
- **③ 写入**：`+ β_t k_t v_tᵀ` —— 把当前 (key, value) 作为一条新关联写进记忆。
- **读出**：`o_t = S_tᵀ q_t` —— 用 query `q_t` 去记忆矩阵里"查"出结果。

> 一句话：**每来一个 token = 旧记忆先按维度遗忘 → 擦掉与新 key 冲突的旧内容 → 写入新 key-value → 用 query 读出**。

三个组成部分：

1. **通道级（对角）遗忘门 `Diag(α_t)`** —— 这是 KDA 相对 GDN 的**核心区别**。GDN 用的是
   **标量 / 逐 head** 的遗忘门 `α_t ∈ [0,1]`（整个 head 一个衰减率）；KDA 让**每个特征维独立**
   拥有衰减率 `α_t^h ∈ [0,1]^{d_k}`（类似 Gated Linear Attention 的通道级门控），故称
   "finer-grained gating"。门由低秩投影给出：`α_t^h = f(W_α↑ W_α↓ x_t)`，`f` 是与 GDN/Mamba
   同类的衰减函数（映到 `[0,1]`）。
   > 在本实现里，`α_t` 的对数（累积门控）就是代码中的 `GC`（fp32 cumsum），衰减以
   > `2^GC = exp2(GC)` 的形式作用；`A_log`、`dt_bias`、`lower_bound` 是这个门控参数化的系数
   > （见 §4.1 门控公式）。

2. **Delta 规则项 `(I − β_t k_t k_tᵀ)`** —— 对重构损失做**在线梯度下降**（delta rule），把旧状态
   中与当前 key 相关的成分「擦掉」再写入新 value。这是 DeltaNet 家族的标志。

3. **学习率 / 写入强度 `β_t`** —— delta 规则的步长，`β_t^h = Sigmoid(W_β^h x_t) ∈ [0,1]`。
   代码里对应 `σ(β)`（`BetaS`）。

**分块（chunkwise）形式**：论文用 WY 表示把 chunk 内的 rank-1 更新聚合成矩阵形式，状态按
`S_{[t]}^r = P_{[t]}^r · S_{[t]}^0 + H_{[t]}^r` 分解（论文 Eq. 4–5），这正是下面 K1/K2 两阶段
的数学依据——`(I+L)^{-1}` 就是把 chunk 内的 delta 规则序列一次性求解成矩阵形式。

### 1.1 实现视角

上面的递推朴素实现是**逐 token 串行**，太慢。把它拆开看：每个 token 用 `key`（经 delta 规则
`I − β k kᵀ`）从旧状态 `S` 擦除相关成分，用 `value` 写入更新，用 `query`（`o = Sᵀq`）读输出，
状态之间还有 `Diag(α)` 的通道级衰减。FlashKDA 把这条串行链**分块并行化**。

> **符号速查表**（全篇统一，看到不认识的符号回这里查）：
>
> | 符号 | 形状 | 含义 |
> |---|---|---|
> | `q, k, v` | `[BT, D]` | 一个 chunk（`BT=64` 个 token）的 query / key / value |
> | `β`（`σ(β)`, `BetaS`） | `[BT]` | delta rule 写入强度（每 token 一个 0~1 标量），代码里已过 sigmoid |
> | `GC`（累积门控） | `[BT, D]` | 门控 `α` 取对数后在 chunk 内做前缀和；衰减一律用 `2^GC` 作用 |
> | `S` | `[D, D]` | 记忆矩阵状态（`d_k × d_v`），scan 沿 chunk 串行更新 |
> | `q_decayed`（`qdec`） | `[BT, D]` | `q` 乘上从 chunk 头到本行的衰减：`q · 2^GC` |
> | `k_decayed`（`kdec`） | `[BT, D]` | 同理 `k · 2^GC` |
> | `k_restored`（`kres`, `kg`） | `[BT, D]` | `k` 乘"反向"衰减 `2^(g_last − GC)`，把 key 折算到 chunk 末端 |
> | `Aqk` | `[BT, BT]` | chunk 内 query-key 交互（下三角，token i 只看 j≤i） |
> | `L` | `[BT, BT]` | chunk 内 key-key 交互（严格下三角），用来解 delta rule |
> | `INV = (I+L)⁻¹` | `[BT, BT]` | 把 chunk 内的逐 token delta 规则"一次解完"的矩阵 |
> | `v_new`（`u`） | `[BT, D]` | delta rule 解出的、真正要写入状态的 value |
>
> 记法约定：`X_decayed = X · 2^GC`（"往前衰减"），`X_restored = X · 2^(g_last−GC)`（"折算到 chunk 末"）。
> 下标 `T`（如 `kᵀ`）是转置；`tril` = 取下三角。

FlashKDA 把序列切成 **chunk**（这里 `chunk=64`），把「逐 token 串行」降为「逐 chunk 串行」，
chunk 内部用矩阵乘并行。整个前向分两个阶段：

**K1（token 并行）** —— grid 铺满所有 `(chunk, head)`，彼此独立：
- L2 归一化 `q`/`k`；
- 通道级遗忘门 `α_t`（对应论文 `Diag(α_t)`）激活 + chunk 内前缀和（cumsum），得累积门控 `GC`
  （对数域，衰减以 `exp2(GC)` 作用）；
- 用 delta 学习率 `σ(β)`（论文 `β_t`）构造衰减后的 tile；
- 形成 `Aqk = tril(q_decayed @ k_inv^T)` 和 `L = tril(k_decayed @ k_inv^T, -1)·σ(β)`；
- 用 Neumann 级数算 `(I+L)^{-1}`（`L` 严格下三角、幂零，级数有限项精确）——这正是把 chunk 内
  delta 规则序列 `(I − β k kᵀ)` 一次性求解成矩阵形式。

**K2（head 并行，chunk 串行）** —— grid 只有 `(seq, head)`，每个程序沿自己的 chunk 串行推进。
三行公式对应递推的"擦除 / 读出 / 写入"，只是从"逐 token"升级成"整块 chunk 一次算"：

```
v_new = INV @ ((v − k_decayed @ Sᵀ)·σ(β))     # ① 解出本 chunk 要写入的 value
o     = q_decayed @ Sᵀ + Aqk @ v_new           # ② 输出 = 读旧状态 + 读本 chunk 内
S     = S·2^g_last + k_restoredᵀ @ v_new        # ③ 更新状态 = 旧状态衰减 + 写入新 value
```

**逐行读**：

- **① `v_new`**：`v − k_decayed @ Sᵀ` 是"用旧状态 `S` 预测的 value"和真实 `v` 的**残差**（delta rule 的核心：只写"新信息"）；乘写入强度 `σ(β)`，再左乘 `INV` —— `INV` 把 chunk 内 token 之间互相擦除的连锁反应**一次性解开**（等价于逐 token 跑 `I−βkkᵀ`，但用一个矩阵乘代替）。
- **② `o`**：两部分相加 —— `q_decayed @ Sᵀ` 是**跨 chunk**贡献（用 query 读进入本 chunk 前的旧状态），`Aqk @ v_new` 是**chunk 内**贡献（本 chunk 前面 token 对后面的影响，`Aqk` 下三角保证只看历史）。
- **③ `S`**：`S·2^g_last` 把旧状态整体衰减到 chunk 末端（`g_last` 是 chunk 最后一行的累积门控），再加上 `k_restoredᵀ @ v_new` 把本 chunk 学到的新关联写进去，交给下一个 chunk。

> 一句话：**K1 把 chunk 内所有"每 token 一次"的小操作预算成几个矩阵（`Aqk / L / INV / 各种 decayed`），K2 就只需沿 chunk 串行地做几个大矩阵乘。**

**WU（权重更新 / 分布式求逆）变体** —— 一个"把重活挪出串行链"的代数变形。观察 ① 式：
把 `INV@(v·β)` 记作 `u0`、`INV@(k_decayed·β)` 记作 `w0`，则

```
v_new = INV@((v − k_decayed@Sᵀ)·β) = INV@(v·β) − INV@(k_decayed·β)@Sᵀ = u0 − w0@Sᵀ
        └────────── u0 ──────────┘   └────────── w0 ──────────┘
```

关键点：**`u0` 和 `w0` 都不含 `S`**，所以能在并行阶段（wu kernel）预先算好。这样串行 scan 每步
就只剩两个真正带 loop-carried 依赖（必须等上一步 `S`）的 GEMM：

```
u = u0 − w0@S          # 本 chunk 的 v_new
S = S·2^g_last + kgᵀ@u  # 更新状态（kg 即 k_restored）
```

原来串行链里那个最贵的 `INV@(…)`（求逆的矩阵乘）被搬到了高并行的 wu kernel，**关键路径变短**。
这正是 vLLM Triton 的 `chunk_gated_delta_rule_fwd_h` 用的结构。

**为什么 chunk=64 而非 16？** 串行 scan 的步数正比于 chunk 数。`T=8192` 时 16→64 让 chunk
数从 512 降到 128（4×），延迟受限的串行链缩短 4×。多出来的 chunk 内计算落在高并行的 K1，
被机器填满、不在关键路径上。（代价：chunk 内累积门控可达 −400，`exp2(−400)` fp32 溢出，
所以 A-matrix 用 4 个 16 行子块分别相对各自起点衰减——见 §4.2。）

---

## 2. 全局常量与编译缓存（L41–54）

```python
RCP_LN2 = 1.4426950216           # 1/ln2；把 exp(x) 换成 exp2(x·RCP_LN2)，硬件 exp2 更快
CHUNK = 16                       # FlashKDA v1 基础粒度；c64 路径在内部用 64
_KERNEL_CACHE = {}               # 编译产物缓存，避免 benchmark/test 反复重编
```

`_compile_cached(key, builder, *args)`（L48）：按 `key` 缓存 `tilelang.compile(builder(...))`。
- `out_idx=[]`：所有张量都是显式传入的 in/out 参数，没有「返回值张量」。
- `TL_ENABLE_FAST_MATH=True`：放宽浮点，允许 exp2 等用快速近似（KDA 精度门槛 5e-3，够用）。

---

## 3. 变长索引：把 packed 序列映射成 chunk（`_prepare_varlen_index`, L2164）

varlen 把多条序列首尾拼成一维 `[T_total]`，用 `cu_seqlens`（前缀和）标记边界。这个 host 函数
（纯 PyTorch，不上 GPU）把它翻译成 kernel 要的 chunk 级索引：

- `chunk_indices [NT_total, 2]`：第 `i_g` 个全局 chunk 属于哪条序列 `i_n`、是该序列内第几个 chunk `i_c`。
- `chunk_offsets [N+1]`：每条序列的 chunk 起始下标（scan 串行边界用）。
- `full_ids` / `ragged_ids`：把 chunk 分成**满 chunk**（`(i_c+1)*BT <= seq_len`）和**残 chunk**
  （每条序列最后不满的那个）。base kernel 对满 chunk 走无谓词的向量化快路，对残 chunk 走带
  边界判断的慢路——见 §4.1。

kernel 里每个程序拿到全局 chunk id `i_g` 后，用这些表算出 token 基址：
`i_n = ChunkIdx[i_g,0]`, `bos = CuSeq[i_n]`, `t0 = bos + i_c*BT`。

---

## 4. 六 kernel WU 主流水线（varlen）

driver `flash_kda_fwd_varlen`（§5）按顺序发射：
```
base → A-matrix → inverse → wu → scan → output
```
下面逐个逐行。

### 4.1 base：`_build_base_c64_varlen`（L1889）

**算什么**：K1 的预处理——L2 归一化 q/k、门控激活+cumsum、打包 workspace。
**输入**：Q/K/G/Beta（packed token 布局 `[T_total,H,D]`）、A_log、dt_bias、索引表。
**输出**：QN/KN（归一化 q/k）、GC（累积门控，fp32）、BetaS（σ(β)）、WS（kg）、Glast（chunk 末门控）。
**并行**：grid `(n_group, H)`，每个程序处理一个 chunk × 一个 head。

签名关键参数（L1889–1893）：
```python
gather=False, n_group=0, masked=True
```
- `gather=True`：grid 改成 `(n_group, H)`，真实 chunk id 从 `ChunkGather[bid]` 读（一次标量加载）。
  让 driver 能对 full/ragged 两组 chunk 分别发射。
- `masked=False`（满 chunk 快路）：用**区域拷贝** `T.copy(Q[t0:t0+BT, bh, :], q_s)` 无边界谓词
  加载，硬件向量化（SALU 减半、约 17% 更快）。只在整块行都在界内时合法。
- `masked=True`（残 chunk）：保留逐元素 `if_then_else(t0+i<eos, ...)` 边界判断。

程序体（`with T.Kernel(grid0, H, threads=threads)`, L1932 起）：
```python
i_g = ChunkGather[bid] if gather else bid   # 全局 chunk id
i_n = ChunkIdx[i_g, 0]; i_c = ChunkIdx[i_g, 1]
bos = CuSeq[i_n]; eos = CuSeq[i_n + 1]
t0  = bos + i_c * BT                         # 这个 chunk 在 packed token 里的起始行
```

加载（L1956–1979）分两支：
- masked：逐元素 `qf[i,j] = if_then_else(t0+i<eos, Q[t0+i,bh,j], 0)`——`t0` 动态，编译器把
  地址标量化（SALU 8×，varlen 慢的一个根源，用快路规避）。
- 非 masked：`T.copy(Q[t0:t0+BT,bh,:], q_s)` 区域拷贝进 shared，再 `qf=q_s.astype(fp32)`——
  地址是区域基址 + 静态偏移，向量化。

L2 归一化（L1983–1996）：`sq=qf²` → `reduce_sum` 得行范数 → `rsqrt` → `qf*=nrm`。q、k 各一遍，
`sq` 复用同一 fragment。

门控（L1998–2007）——**这是论文通道级遗忘门 `α_t` 的具体参数化**。目标：为每个 token、每个特征维
算出一个"单步遗忘多少"的对数值 `gf`。从里到外读：
```python
a_log_exp = exp2(A_log[bh]·RCP_LN2)                          # 每个 head 一个正的缩放系数
gf = (lower_bound·RCP_LN2) · sigmoid(a_log_exp·(gf + dtb))   # 逐特征维的单步对数衰减
```
- 里层 `sigmoid(a_log_exp·(gf+dtb))` 把原始门控信号压进 `(0,1)` —— 这就是"这一维保留多少"的比例。
- 外层乘 `lower_bound·RCP_LN2`：`lower_bound` 给衰减设一个下界（防止一步忘光），`RCP_LN2` 是换底常数
  （后面统一用 `exp2` 而非 `exp`）。
- 结果 `gf ≤ 0`，是"对数域的单步衰减率"（`α = 2^gf ∈ (0,1)`）。`A_log / dt_bias(dtb) / lower_bound`
  都是可学习系数。**关键：`gf` 是逐特征维的（每个 key 维一个值），不是逐 head 一个标量** —— 这正是
  KDA 相对 GDN 的"细粒度门控"。

cumsum（L2009–2021，`cumsum_matmul=True` 默认）：把单步衰减 `gf` 在 chunk 内累加成**从 chunk 头到本行
的总衰减** `GC`（`GC[i] = gf[0]+gf[1]+…+gf[i]`）。实现用一个**下三角全 1 矩阵乘**代替逐元素扫描：
```python
tri_s[i,j] = 1 if i>=j else 0        # 下三角全 1
GC = tri_s @ gf                       # 第 i 行 = 前 i 行 gf 之和 = 前缀和
```
之所以写成矩阵乘，是为了走 MFMA 硬件、比串行 scan 快。下游一切衰减都用 `exp2(GC_a − GC_b)` 表示"从
token b 到 token a 的连乘衰减"，即论文 `Diag(α)` 逐步相乘在对数域的实现（连乘变成减法）。

打包输出（L2023–2043）：
- `Glast[i_g,bh,j] = gcsh[BT-1,j]`：chunk 最后一行的累积门控（scan 的衰减因子）。
- 逐元素写 `QN/KN/GC`（归一化 q/k + 累积门控）。
- `pack_kg=True`（WU 路径）：只写 `WS[0:D] = kf·exp2(glast−gc)`（即 `kg=k_restored`），scan 直接读，
  不在关键路径上重算。`kdec`/`qdec` 留给下游 wu/output kernel 重算——省 base 的写带宽。

### 4.2 A-matrix：`_build_amatrix_c64_row_varlen`（L2047）

**算什么**：chunk 内的两个交互矩阵 `Aqk`（query-key）和 `L`（key-key，供求逆）。
**并行**：grid `(NT_total, NS, H)`，`NS=BT/BC=4`，每个程序算一个 16 行 × 64 列的目标块行
（256 线程 / 4 warp，摆脱 16×16 块对的 64 线程限制）。

`BC=16`（子块行）、`NS=4`（每 chunk 4 个子块）。`gr=si*BC` 是这个块行在 chunk 内的起始行。

相对衰减（L2075–2083）——**这是 chunk=64 防溢出的关键**：
```python
gn[j]  = GC[i_g, gr, bh, j]                         # 子块起点那一行的累积门控
q_rel  = QN · exp2(GC − gn)                          # q 从子块起点往下衰减（指数 ≤ 0）
k_allT = KN · exp2(gn − GC)                          # k 反向"恢复"到子块起点
```
为什么这么写：`Aqk[i,j]` 要的是"token i 的 query 看 token j 的 key"，中间隔着 `GC[i]−GC[j]` 的衰减。
若直接以 chunk 头为基准算 `exp2(GC[i])`，指数会到 −400、fp32 溢出。技巧是**让 q、k 各自相对子块起点
`gn` 衰减**，相乘时 `gn` 抵消：`exp2(GC[i]−gn)·exp2(gn−GC[j]) = exp2(GC[i]−GC[j])`，结果不变，但每个
中间量指数跨度只在 16 行内（约 `2^113`），不溢出。

两个 GEMM（L2084–2085）——`transpose_B` 把两个相对衰减相乘，`gn` 抵消后得到真正的交互矩阵：
```python
T.gemm(q_rel, k_allT, aqk_f, transpose_B=True)      # Aqk[i,j] = q_i·k_j 带 2^(GC_i−GC_j) 衰减
T.gemm(k_rel, k_allT, l_f,   transpose_B=True)      # L[i,j]   = k_i·k_j 带同样衰减
```

三角掩码写出（L2089–2094）：`Aqk` 取**下三角含对角**（`c<=grow`，token 只能看自己和历史）并乘
`scale`；`L` 取**严格下三角**（`c<grow`，对角留给下一步的 `I+L`）并乘写入强度 `σ(β)`（`bs`）。

### 4.3 inverse：`_build_inverse_c64_varlen`（L2099）

**算什么**：`(I+L)^{-1}`，64×64，用分块前向替换。
**为什么要求逆**：chunk 内每个 token 的 delta rule 互相耦合（token i 擦除的内容依赖 token j<i 的结果），
写成方程组就是 `(I+L)·v_new = 右端`。求解它 = 左乘 `(I+L)⁻¹`。因为 `L` 严格下三角、**幂零**
（`L^BT=0`），这个逆有闭式、精确可算，不用迭代。
**并行**：grid `(NT_total, H)`，64 线程。

fp16 中间精度（`inv_dtype="float16"`）。把 64×64 切成 4×4 个 16×16 块，分两步：

**第一步·对角块求逆**（L2124–2140）——每个 16×16 对角块 `(I−La)` 用 **Neumann 级数**
`(I−La)⁻¹ = I + La + La² + La³ + …`。因 `La` 幂零，级数只有有限项、结果精确。代码用平方倍增
（先 `La²` 再 `La⁴`…）少乘几次，累积到 `Ai_sh` 的对角块。

**第二步·非对角块**（L2141–2156）——**块前向替换**，从对角往左下逐块解出。公式
```
Ai[si,sj] = − Ai[si,si] · ( Σ_{m=sj}^{si-1} L[si,m] · Ai[m,sj] )
```
读法：要填第 `si` 块行、第 `sj` 块列的逆块，就把"这一块行已经算好的、更靠左的逆块"
（`m` 从 `sj` 到 `si−1`）与对应的 `L` 块相乘累加（内层 `sm16`），再左乘本行对角逆块 `Ai[si,si]` 并取负。
本质就是解下三角方程组时"用已知量回代未知量"的分块版。最后（L2157–2159）只保留下三角，上三角置 0。

### 4.4 wu：`_build_wu_varlen`（L1532）

**算什么**：WU 的并行前半——`u0 = INV@(v·β)`、`w0 = INV@(kdec·β)`，两者都与 `S` 无关。
**并行**：grid `(NT_total, H)`，每 chunk 一个程序。

关键优化——**单 buffer 复用**（L1560–1587）：
```python
buf = T.alloc_shared((BT, D), input_dtype)   # 一块 shared，先算 u0 再算 w0
...
# u0 = INV @ (v·β)
for i,j: vb = if(t0+i<eos, V[...], 0); buf[i,j] = vb·beta_s[i]
T.gemm(inv_s, buf, u0_f); U0[...] = u0_f
# w0 = INV @ (kdec·β)，kdec = KN·exp2(GC) 现算
for i,j: kdec = KN·exp2(GC); buf[i,j] = kdec·beta_s[i]
T.gemm(inv_s, buf, w0_f); W0[...] = w0_f
```
把两个 GEMM 串行化以共用一块 shared，把 WS-operand 的 LDS 从 40KB 降到 24KB，占用率
34%→55%，wu 快约 25%（wu 是占用/访存受限，串行化的代价被完全隐藏）。
`kdec` 在这里从 KN/GC 现算（不从 base 读），正是 base `pack_kg` 只写 kg 的配套。

### 4.5 scan：`_build_scan_wu_async_varlen`（L1592）

**算什么**：WU 的串行核心——沿每条序列的 chunk 推进两个 loop-carried GEMM。
**并行**：grid `(ceildiv(D,block_V), N*H)`。V 维切成 `block_V` 宽的片分给不同程序，每条序列一条
独立串行链。`N*H` 条链（varlen 有 6×H，比 fixed 的 B×H 多，填得更满）。
**输出**：`Hb`（每 chunk 的状态快照，K-major）、`Vnew`（新 value），供 output kernel 消费。

状态与缓冲（L1627–1636）：
```python
S_f = alloc_fragment((D, block_V), acc)   # fp32 状态，寄存器
S_s = alloc_shared((D, block_V), idt)     # bf16 影子，喂 GEMM
u0_s/w0_s/kg_s/glast_s = ...              # 每步加载的输入
T.annotate_layout({u0_s: make_linear_layout(u0_s)})   # u0 走直连 LDS 异步加载
```

初始状态（L1638–1646）：`use_initial_state` 则从 `H0` 读，否则 `T.clear(S_f)`。

串行循环（L1648 起，`for c in T.Pipelined(ncn, num_stages)`，`ncn` 是这条序列的 chunk 数）：
```python
i_g = gc0 + c
T.copy(W0[i_g,:,bh,:], w0_s)                       # w0 同步加载（transpose_B operand，swizzled）
T.async_copy(U0[i_g,:,bh,v0:v0+bV], u0_s, linear_lds=True)  # u0 直连 LDS 异步
T.copy(Glast[i_g,bh,:], glast_s)
T.copy(WS[i_g,:,bh,0:D], kg_s)                     # base 打包的 kg

T.copy(S_f, S_s)                                    # 状态 fp32→bf16 影子（每步 relayout，见下）
Hb[i_g,bh,ik,v0+iv] = S_s[ik,iv]                    # 写状态快照给 output

# gemm1: u = u0 − w0@S
T.gemm(w0_s, S_s, u_f, clear_accum=True, mfma_shape=_ms, use_ds_read_tr_b=dsread)
u_f[i,j] = u0_s[i,j] − u_f[i,j]
T.copy(u_f, u_s); Vnew[i_g,i,bh,v0+j] = u_s[i,j]

# 衰减 + gemm2: S = S·exp2(glast) + kg^T@u
S_f[ik,iv] *= exp2(glast_s[ik])
T.gemm(kg_s, u_s, S_f, transpose_A=True, mfma_shape=_ms)
```
`T.copy(S_f, S_s)` 是**状态经 shared 的 relayout**：`S` 在 gemm2 里是 C 累加器（MFMA store 布局）、
在 gemm1 里是 B 操作数（MFMA load 布局），两种线程布局在 CDNA 硬件上不同，必须经 LDS 重排。
这一步 + 其 barrier 是这个算法在 gfx950 上的结构性成本（详见 `REGISTER_RESIDENT_SCAN.md`：
register-resident 消除它的尝试已被证伪——permlane 表达不了这个跨 lane 重排，ds_bpermute 太慢）。

末尾（L1672–1678）`store_final_state` 则把 `S_f` 写回 `HT`。

### 4.6 output：`_build_output_varlen`（L1683）

**算什么**：K2 的并行收尾——`o = qdec@Hb + Aqk@Vnew`。
**并行**：grid `(NT_total, ceildiv(D,block_V), H)`，完全并行。

`recompute_qdec=True`（WU 路径，L1747–1750）：`qdec = QN·exp2(GC)·scale` 从 QN/GC 现算
（`WS` 参数此时携带的是 QN），配合 base 不打包 qdec。

两个 GEMM：
```python
T.gemm(qg_s, hb_s, o_f, clear_accum=True)   # o = qdec @ Hb（状态贡献）
T.copy(Aqk[i_g,:,bh,:], aqk_s)
T.gemm(aqk_s, vnew_s, o_f)                   # o += Aqk @ Vnew（chunk 内贡献）
```
`use_ktile`（`block_K>0`）时把 D 维切块做 K-tiling 的软件流水（模仿 Triton 的 `chunk_gla` i_k 循环）。
`vmajor_hbv` 对应 scan_reg 的 V-major Hb/Vnew 布局，用 `transpose_B` 读回，零额外代价。

写出（L1767–1769）带残尾守卫：`if t0+i < eos: O[t0+i,bh,v0+j] = o_f[i,j]`。

---

## 5. Driver：`flash_kda_fwd_varlen`（L2203）

编排上面六个 kernel。关键调度点：

- L2260 `_prepare_varlen_index` 拿到 `ci/co/NT_total/full_ids/ragged_ids`。
- L2284–2288 WU 路径把 base 配成 `pack_ws=False, pack_kg=True`（只打包 kg）。
- L2297–2315 **base 的 full/ragged 分裂发射**：
  - `base_full`：`gather=True, masked=False`，对 `full_ids` 走区域拷贝快路；
  - `base_rag`：`gather=True, masked=True`，对 `ragged_ids`（少量残 chunk）走谓词慢路；
  - 两次发射合起来填满所有 `NT_total` 个 chunk，`ragged_ids` 为空则跳过第二次。
- L2325–2326 `amat` + `invk`。
- L2344–2374 WU 分支：`wuk`（u0/w0）→ `scan`（串行）→ `outk`（输出）。
  `use_scan_reg` 选 V-major warp-local 变体（`_build_scan_wu_reg_varlen`），输出用 `vmajor_hbv`
  配套读回。
- 返回 `out.reshape(1,T_total,H,D)` 和可选 `final_state`。

---

## 6. 定长（fixed）孪生：`flash_kda_fwd`（L2728）

结构与 varlen 完全相同，差异只在**寻址规整**：
- token 布局是规整 `[B, NT*CS, H, D]`，`t = i_c*CS + i` 直接算，无需查 `ChunkIdx/CuSeq`，
  区域拷贝天然向量化、无残 chunk。
- 对应 builder 是不带 `_varlen` 后缀的孪生：`_build_base_c64` / `_build_amatrix_c64_row` /
  `_build_inverse_c64` / `_build_wu` / `_build_scan_wu_async` / `_build_output`。
- scan grid 是 `(D/block_V, B*H)`（B=1 时并行度低于 varlen）。

fixed 因寻址规整、无残尾，跑得比 varlen 快，端到端领先 vLLM Triton 约 17–21%；varlen 逐 kernel
总账略胜（约 0.97×）。差距的本质见 `REGISTER_RESIDENT_SCAN.md` §5b。

此外还有两条 fallback：
- `chunk_size=16`：单体 `_build_prepare` + 融合 `_build_recurrence`（FlashKDA v1 原始粒度）。
- `chunk_size=64, use_wu=False`：解耦 base→amat→inv→融合 recurrence（不拆 WU）。

---

## 7. Autotune（L2402–2723）

`_autotune_space()` 枚举 c64 的配置组合，`_autotune_fwd` / `_autotune_fwd_varlen` 在真实 shape 上
计时选最优、缓存到 `autotune_cache.json`。主要扫的轴：

- **scan**：`block_V ∈ {16,32,64}`（独立串行链数）、`num_stages`、`threads`、`mfma32`（是否用
  32×32×16 MFMA）、`scan_reg`（K-major async vs V-major warp-local）。
- **wu**：`threads ∈ {256,512}`（H64 上 512 约 +15%，H 相关）。
- **output**：`block_V`、`block_K`（K-tiling 宽度）。
- **base/amat**（varlen 额外正交探针）：`threads`、`waves_per_eu`。

`waves_per_eu` 是 gfx950 的占用率提示（`T.annotate_waves_per_eu`），base 默认 3（实测最优，
wpe≥4 反而 thrash）。

---

## 8. gfx950（CDNA4）后端能力

Hopper 版 FlashKDA 依赖 TMA + 硬件 mbarrier + WGMMA；CDNA4 没有前两者、用 MFMA。这份实现不去
模拟它们（软件 mbarrier + warp 特化在延迟受限的串行链上是净亏），而是用六个 gfx950 原生能力：

| 能力 | 语言接口 | 作用 |
|---|---|---|
| 32×32×16 bf16 MFMA | `T.gemm(..., mfma_shape=(32,32,16))` | `v_mfma_f32_32x32x16_bf16`，每 tile 少约 4× MFMA 指令 |
| 硬件 LDS 转置读 | `T.gemm(..., use_ds_read_tr_b=True)` | `ds_read_tr16_b64`，一条指令转置读 B，省标量 gather |
| 直连 global→LDS 异步 | `T.async_copy(..., linear_lds=True)` | `buffer_load_dwordx4 ... lds`，绕过 VGPR，与 MFMA 重叠 |
| 硬件 f32→bf16 打包 | codegen 自动（gfx950 偶数 lane cast） | `v_cvt_pk_bf16_f32`，1 指令转 2 元素 |
| ds_bpermute 跨 lane gather | `T.ds_bpermute(value, src_lane)` | 无 barrier 的 fragment relayout（LDS crossbar） |
| permlane32 半区交换 | `T.permlane32_swap_to(da, db, val)` | 无 barrier 寄存器内 32-lane 半区交换（warp-reduce 等通用） |
| AMD 调度 intrinsic | `T.sched_barrier()` 等 | 钉住调度器会打乱的 MFMA/访存交错 |

`RCP_LN2` + `exp2`：全程用 `exp2(x·RCP_LN2)` 代替 `exp(x)`，因为 gfx950 的 `v_exp_f32` 只做
以 2 为底、单指令。

---

## 9. 数据流一图速查

```
                Q K G Beta A_log dt_bias  (packed [T_total,H,D])
                          │
              ┌───────────▼───────────┐
   base       │ L2norm, gate, cumsum, │→ QN KN GC BetaS Glast  WS(kg)
  (full+rag)  │ pack kg               │
              └───────────┬───────────┘
                          │ QN KN GC BetaS
              ┌───────────▼───────────┐
  A-matrix    │ Aqk = qdec@kres^T     │→ Aqk
              │ L   = kdec@kres^T·σβ  │→ Lm
              └───────────┬───────────┘
                          │ Lm
              ┌───────────▼───────────┐
  inverse     │ (I+L)^-1 分块前替      │→ Inv
              └───────────┬───────────┘
      Inv KN GC V Beta ───┤
              ┌───────────▼───────────┐
  wu          │ u0=INV@(v·β)          │→ U0
              │ w0=INV@(kdec·β)       │→ W0
              └───────────┬───────────┘
     WS(kg) Glast U0 W0 H0┤
              ┌───────────▼───────────┐   串行（每序列一条链）
  scan        │ u = u0 − w0@S         │→ Vnew
              │ S = S·2^glast + kg^T@u│→ Hb（每 chunk 快照）, HT（末状态）
              └───────────┬───────────┘
       QN GC Aqk Hb Vnew ─┤
              ┌───────────▼───────────┐   完全并行
  output      │ o = qdec@Hb + Aqk@Vnew│→ O
              └───────────────────────┘
```

---

## 参考

- **原始论文**：Kimi Team, *Kimi Linear: An Expressive, Efficient Attention Architecture*,
  arXiv:2510.26692 (2025) —— KDA 定义、Eq.(1) 递推、通道级门控、WY 分块形式的出处。
- 上游 CUDA 实现：https://github.com/MoonshotAI/FlashKDA
- 优化历史 / 死胡同 / 中间数据：`OPTIMIZATION_HISTORY.md`
- scan 的架构性差距与 register-resident 证伪：`REGISTER_RESIDENT_SCAN.md`
- 中文技术博客：`BLOG_TILELANG_GFX950.md`
- 同族对照（TileLang 官方 gated delta net）：`examples/gdn/`
