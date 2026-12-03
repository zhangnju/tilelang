# 不可不知小技巧 | MI355 (gfx950) 上用 TileLang 优化 FlashKDA，反超 AMD 自家 Triton 实现

> **编者按：** 线性注意力具有更低的长序列计算复杂度，但理论优势并不会自动转化为 GPU 上的实际性能。即使执行同一套 KDA 算法，线程是否长时间等待、状态保存在什么位置、数据需要搬运多少次，都会直接影响最终延迟——在没有 TMA、没有硬件 mbarrier 的 CDNA4 架构上尤其如此。本文介绍我们如何用 TileLang 在 AMD MI355 (gfx950) 上重新实现 FlashKDA 前向算子：一方面沿用「并行准备 + 顺序递推」的两阶段结构，另一方面针对 CDNA4 的硬件特性，把 chunk 内的小矩阵计算映射到更省指令的 MFMA 形状、让全局到 LDS 的搬运走直连异步通路、并把主状态尽量留在寄存器里。在 gfx950 上，最终实现相对 AMD 自家的 vLLM Triton KDA 内核取得 **1.19×–1.24×** 的加速（H=96 快约 16%、H=64 快约 19%），且与 fp64 参考实现逐 case 数值一致。

---

## 01. FlashKDA 与 KDA 算法

Kimi Delta Attention（KDA）可以看成一条带门控的递归状态链。每个 token 先用 key 从旧状态里读出预测，再用 value 与预测之间的误差更新状态，最后由 query 读取输出。它绕开了标准 attention 的完整 T×T 矩阵，代价是引入了串行依赖：后一个 token 的状态必须等前一个 token 计算完成。

FlashKDA 的做法是把序列切成若干 chunk：chunk 内的 token 被整体改写为向量前缀扫描和小矩阵运算，不再逐 token 推进完整状态；不同 chunk 的局部算子可以并行构造，只有携带状态的 chunk 间递推必须保持时间顺序。这样就把状态依赖从「逐 token」降低为「每个 chunk 一次」，并把依赖之外的计算提前并行完成。

整套计算拆成两个阶段：

- **K1（并行准备）**：启动网格覆盖所有 `(sequence, head, chunk)`，用充足的 chunk 数量提供并行度。每个程序块把该 chunk 的 `q/k/g/beta` 转换成一组 K2 可直接使用的小矩阵与向量——因果掩码后的 `Aqk`、Neumann 展开求得的逆矩阵 `Akk_inv`，以及编码状态读取/更新/衰减的 `w/qg/kg/g_last`。

- **K2（顺序递推）**：启动网格只覆盖 `(sequence, head)`，每个程序块持有一条状态链，沿 chunk 顺序依次消费 K1 生成的工作区，推进同一份状态。

### 为什么用 CHUNK = 64 而不是 16

FlashKDA v1 的原始基本粒度是 `CHUNK = 16`。选 16 有两个数值/硬件上的理由：它把 chunk 内的 `L` 变成 16×16 严格下三角矩阵，由于 `L^16 = 0`，单位下三角矩阵 `(I+L)` 的逆可以用有限 Neumann 展开算出；同时 16 也与矩阵核心（Matrix Core）的计算块自然对齐。

但**在性能关键路径上，本文（以及作为对比基线的 AMD vLLM Triton KDA）都采用 `CHUNK = 64`**——具体是一种两级分块：主 chunk 取 64，chunk 内部再切成 4 个 16 的子块，三角求逆/Neumann 展开等仍在 16×16 子块上完成，保留了 16 的全部数值优势。

之所以 64 明显快于 16，根子在 K2：

- **K2 的串行递推步数正比于 chunk 数**。序列长度固定时，chunk 从 16 增大到 64，序列切出的 chunk 数减少 4 倍（T=8192 时 `num_chunks` 从 512 降到 128），于是 K2 那条**延迟受限的串行状态链缩短 4×**。串行递推是端到端耗时的大头——在 chunk=16 路径下它一度占约 72–78%（见 5.3），缩短它的串行链收益最直接。
- **代价落在可并行的 K1 上**：chunk 变大后，chunk 内的准备计算量增大（从 16×16 级别升到 64×64 级别），但这部分是 K1 的高并行工作，启动网格里 chunk × head 的并行度足以吸收，不进入串行关键路径。

一句话：**把不可并行的串行链变短，把变多的计算量丢给可并行的准备阶段**——这正是 chunk=64 解耦流水线的核心权衡。作为对比基线的 vLLM Triton KDA（flash-linear-attention 的 AMD 路径）默认就用 `chunk_size = 64`，因此本文 5.1/5.2 的对比是 **chunk=64 对 chunk=64 的同粒度公平比较**。

本文固定 `K == V == D == 128`，dtype 为 bf16，状态以 fp32 进出。

> **本文所有实现基于 TileLang，硬件为 AMD Instinct MI355（gfx950 / CDNA4），wave 宽度 64。**

---

## 02. 为什么 CDNA4 需要不同的取舍

原始 FlashKDA 是 CUTLASS + Hopper 实现，它在 K1/K2 里都重度依赖两样 Hopper 特性：**TMA**（张量内存加速器，做 global↔shared 的异步块搬运）和**硬件 mbarrier**（做生产者—消费者的低成本同步）。智源的 Triton-TLE 工作在 H800 上也沿用了这两样东西，通过 warp 特化把 K2 的搬运与递推重叠起来。

但在 gfx950 / CDNA4 上，硬件前提完全不同：

| 能力 | Hopper (H800/H20) | CDNA4 (MI355 / gfx950) |
|---|---|---|
| global→shared 异步搬运 | TMA（`cp.async.bulk`） | `buffer_load ... lds`（直连 LDS，本文启用） |
| 硬件 mbarrier | 有 | **无**（只能软件模拟，代价高） |
| warp 特化流水线 | 硬件 mbarrier 支撑，代价低 | 需软件 barrier，串行链上得不偿失 |
| 矩阵核心 | WGMMA | MFMA（`v_mfma_*`） |

这带来一个关键结论：**在 CDNA4 上照搬「warp 特化 + 软件 mbarrier」来做 K2 的生产者—消费者流水线，对一条计算延迟受限的串行状态链是负优化**——把 wave 拆成生产者组和消费者组，等于把本已受限的计算宽度砍半，而软件 mbarrier 的自旋同步又落在串行递推的关键路径上。我们实测验证了这一点后，放弃了 warp 特化路线，转而把优化重心放在两个更贴合 CDNA4 的方向：

1. **让 chunk 内的小矩阵计算更省指令、更省搬运**（K1 与 K2 的 GEMM 都受益）；
2. **让全局到 LDS 的搬运走硬件直连异步通路，并让主状态尽量留在寄存器**（K2 的关键路径）。

这两个方向落地为 TileLang 编译器后端的六项 gfx950 专用能力，下一节逐一说明。

---

## 03. 六项 gfx950 后端能力

为支撑上面的取舍，我们给 TileLang 的 ROCm/HIP 后端补了六项能力。它们都是通用的 TileLang 原语或 codegen 通路，KDA 只是第一个受益的算子。

### （1）32×32×16 的 bf16 MFMA 指令形状

CDNA4 提供了 `v_mfma_f32_32x32x16_bf16` 指令：一次处理 32×32 的 MN 瓦片、K=16。相比默认的 16×16 形状，同样一块瓦片所需的 MFMA 指令数减少到约 1/4。对 KDA 这种由大量小矩阵乘串起来、且递推链上 MFMA 指令延迟直接进入关键路径的算子，指令数下降是实打实的收益。

我们在 TileLang 里把这条指令的 A/B/C 寄存器布局（32×32 瓦片、K=16、wave-64，C 输出为 N-major）补齐，并通过 `T.gemm(..., mfma_shape=(32, 32, 16))` 暴露出来。KDA 的 scan 阶段用它替换默认形状：

```python
T.gemm(w0_s, S_s, u_f, clear_accum=True, mfma_shape=(32, 32, 16))
```

### （2）硬件 LDS 转置读（ds_read_tr16）

MFMA 的 B 操作数常常需要一个转置布局。默认做法是每条 lane 各自从 LDS 里逐元素收集（scalar gather），指令多且带宽利用差。gfx950 提供了 `ds_read_tr16_b64`：一条指令让每条 lane 一次读出 4 个连续 K 行、直接落到它负责的 N 列上，硬件完成转置。

我们把它做成 `ds_read_tr16_b64_to` 这个「写入寄存器目标」的 store-form 内建（因为值形式的向量返回无法在 TIR 层拆包），并接入 MFMA 生成器，作为非转置 B 加载的快路径，经 `T.gemm(..., use_ds_read_tr_b=True)` 开启。它要求 B 在 LDS 里是非 swizzle 的线性布局（N 连续），因此我们同时让这条路径的 B 走线性布局，保证 8 字节转置读的连续性：

```python
T.gemm(uT_s, kg_s, S_f, use_ds_read_tr_b=True)
```

### （3）直连 global→LDS 异步拷贝（linear_lds）

这是 CDNA4 对标 Hopper TMA 的通路。gfx950 的 `buffer_load_dwordx4 ... lds` 指令能把全局内存**直接**写进 LDS，完全绕过 VGPR，从而与 MFMA 计算重叠。但它有一个硬约束：LDS 目标必须按 lane 连续写入（非 swizzle）。

我们在 TileLang 里做了三件事：codegen 通路 `cp_async_gs_linear`、注入器根据目标 LDS 布局自动识别是否可走直连通路、以及一个「wave 边界填充的线性布局」`make_padded_linear_layout`——它让 A 操作数既满足直连异步的连续性要求，又通过在 wave 边界（而非每行）插入填充来避开 LDS bank 冲突。KDA 的 u0/kg 加载用它把同步 `uint4` 存储换成直连异步：

```python
T.async_copy(U0[bb, t0:t0 + BT, bh, v0:v0 + block_V], u0_s, linear_lds=True)
T.async_copy(WS[bb, t0:t0 + BT, bh, 0:D], kg_s, linear_lds=True)
```

### （4）硬件打包 f32→bf16 转换

主状态以 fp32 累加，但供 MFMA 读取时要转成 bf16。CK-Tile 的 `hip_bfloat16` 软件转换每个元素要约 10 条标量 VALU（指数抽取、NaN/Inf 比较、就近舍入的尾数选择）；gfx950 的 `v_cvt_pk_bf16_f32` 一条指令完成两个元素的转换（含 RNE 与特殊值处理）。我们在 codegen 里为偶数 lane 宽的 f32→bf16 cast 直接发射这条硬件指令，结果与 bf16 存储位级一致。

### （5）ds_bpermute 跨 lane gather

递推链上，一个 GEMM 的 C 累加器有时要重新排布成下一个 GEMM 的 B 操作数布局。走 shared memory 往返意味着一次 `__syncthreads`。gfx950 的 `ds_bpermute` 通过 LDS crossbar 做**无 barrier** 的跨 lane 数据搬移。我们把它做成 `T.ds_bpermute(value, src_lane)` 内建，用于寄存器驻留 scan 的分片重排布，省掉关键路径上的一次全块同步。

### （6）AMD 指令调度内建（sched_barrier / set_prio）

CDNA 的后端指令调度器（post-RA scheduler）有时会打乱我们精心安排的访存/计算交织。我们补了 `sched_barrier` / `sched_group_barrier` / `set_prio` 三个内建，分别对应 `__builtin_amdgcn_sched_barrier` / `sched_group_barrier` / `s_setprio`，让内核可以钉住一段 MFMA/访存的交织节奏、或调整 wave 优先级。它们在非 ROCm 目标上是 no-op。

---

## 04. 落到两个阶段

**K1（chunk 内并行准备）**——K1 面向大量互相独立的 chunk，没有状态依赖。它把原始 `q/k/g/beta` 归一化、做门控前缀扫描、算衰减变换、做小矩阵乘、再用 Neumann 展开求逆。这里的 GEMM 直接受益于能力 (1)(2)(4)：32×32×16 的 MFMA 形状压低指令数，硬件转置读省掉 scalar gather，硬件 f32→bf16 转换省掉软件转换的 VALU。K1 的启动网格覆盖 `(sequence, head, chunk)`，本身并行度充足，重点是让每个程序块的矩阵核心工作更连续。

**K2（状态递推）**——K2 才是关键路径。每个程序块持有一条 fp32 状态链，沿 chunk 顺序推进。我们的取舍是：

- 用能力 (3) 让 u0/kg 的 global→LDS 加载走直连异步，与递推 MFMA 重叠，而不是同步存储后再等 barrier；
- 用能力 (1)(2) 让递推里的 GEMM 更省指令、更省 LDS 往返；
- 用能力 (5) 在需要重排分片布局时走无 barrier 的 ds_bpermute，而不是 shared memory 往返；
- fp32 主状态尽量跨 chunk 留在寄存器，仅在供 MFMA 读取时用能力 (4) 生成 bf16 操作数——避免把更新后的主状态反复写回 LDS 再读出。

需要强调的是，我们**没有**在 K2 上用 warp 特化的生产者—消费者流水线。原因如前所述：CDNA4 没有硬件 mbarrier，软件模拟的自旋同步会落在串行递推的关键路径上；而拆分 wave 会砍半本已受限的计算宽度。实测证实这条路线在 gfx950 上对 KDA 的串行 scan 是负优化。取而代之，我们用直连异步拷贝 + 寄存器驻留 + 无 barrier 重排，在**不拆 wave**的前提下把搬运重叠到计算里。

此外，我们把 K2 的 `threads` 数量纳入自动调优搜索空间——这是一次对串行 scan 有效的调参：`bV64 / threads=256` 相对旧的 `bV32` 默认配置在 H=96 上约快 27%。

---

## 05. 性能结果

测试硬件为 AMD Instinct MI355（gfx950 / CDNA4）。输入 bf16，`K = V = D = 128`，状态以 fp32 进出。最优路径与对比基线均采用 `CHUNK = 64`（chunk 内含 4 个 16 子块）。端到端延迟用 GPU 事件测量，30 次预热 + 200 次计时取最优。所有实现均开启各自框架的自动调优（TileLang 的 autotune 与 vLLM Triton 内核自带的 `@triton.autotune`），因此是 tuned-vs-tuned 的公平对比。

### 5.1 vs AMD 自家 vLLM Triton KDA（同硬件，T=8192，定长，均为 chunk=64）

| H | TileLang 最优 | vLLM Triton | 加速 |
|---|---:|---:|---:|
| 96 | **2.111 ms** | 2.514 ms | **1.19×** |
| 64 | **1.498 ms** | 1.857 ms | **1.24×** |

*（TileLang 最优取 c64 fused / c64 WU 两条路径中的较优者；加速 = vLLM / TileLang。）*

在同一张 MI355 上，**TileLang 全面快于 AMD 自家的 vLLM Triton KDA 内核**：H=96 快约 16%，H=64 快约 19%。这里两边都用足了各自的自动调优能力——TileLang 走 `_autotune_fwd` 搜索 `block_V / threads / num_stages` 等；vLLM 的 Triton 内核用 `@triton.autotune` 搜索 `num_warps / num_stages / BK / BV`，在预热阶段自动完成。

值得一提的是，在我们此前的优化记录里，TileLang 一度还落后 vLLM 约 10–12%；正是上文六项 gfx950 后端能力（尤其 32×32×16 MFMA、硬件转置读、直连异步拷贝）把差距从「落后一成」反转成「领先近两成」。

### 5.2 各路径对比（T=8192，定长）

| H | c16 | c64 fused | c64 WU | vLLM Triton |
|---|---:|---:|---:|---:|
| 96 | 3.649 ms | **2.111 ms** | 2.175 ms | 2.514 ms |
| 64 | 3.171 ms | 1.680 ms | **1.498 ms** | 1.857 ms |

这里的 c16 列是**对照组**（chunk=16 路径），用来量化 chunk 尺寸的影响：它串行链最长（`num_chunks` 是 c64 的 4 倍），也最慢——比 c64 慢约 1.7–1.9×，正是 01 节所说「串行链长度是 K2 的上限」的直接体现。chunk=64 的两条解耦路径（fused / weight-update）最快，也是与 vLLM 对比时采用的路径。H=96 上 fused 略优，H=64 上 WU（用了直连异步拷贝的那条）略优。

### 5.3 阶段级 profiling：最优 c64 路径的六个 kernel

为了让 profiling 与前面的性能结论用**同一套最优配置**，我们用 `rocprofv3` 直接采集了性能最好的 chunk=64（weight-update）路径。它是一条六内核流水线：base（预处理）→ A-matrix → inverse → recompute w/u → **state-scan（串行递推）** → output。`--kernel-trace` 拿每个 kernel 的耗时、启动网格与寄存器用量，`--pmc` 拿 occupancy 与指令构成；MI355 单卡、T=8192、定长，取稳定态多次 dispatch 的均值。

**H=96**（kernel 时间合计 ≈ 2.66 ms）：

| stage | µs | 占比 | grid | occupancy | 主导指令 |
|---|---:|---:|---:|---:|---|
| base（l2norm+门控+cumsum） | 429 | 16.1% | 32768 | 17.9% | 87% VALU |
| A-matrix（kkt） | 571 | 21.4% | 32768 | 62.8% | 88% VALU |
| inverse（Neumann） | 185 | 7.0% | 8192 | 12.7% | 78% VALU |
| recompute w/u | 366 | 13.8% | 65536 | 40.6% | 69% VALU / 23% LDS |
| **state-scan（串行）** | **636** | **23.9%** | **1024** | **14.0%** | 70% VALU / 19% LDS / 8% MFMA |
| output | 476 | 17.9% | 32768 | 61.9% | 82% VALU |

**H=64**（合计 ≈ 2.00 ms）：state-scan 648 µs / **32.3%** / grid 1024 / occ 10.8%。串行 scan 的**绝对耗时与 head 数无关**（链长相同），所以其他 stage 缩小后，它的占比反而升高。

这组数据把前面几节的取舍讲实了：

- **串行 state-scan 是最大的单个 stage（H=96 约 24%、H=64 约 32%），但已经不再一家独大**。chunk=64 把它的串行链砍到 1/4——在 chunk=16 路径里，光这个 scan 就占约 72–78%。这正是 01 节「用 CHUNK=64」权衡的量化证据。
- **scan 的低 occupancy（14% / 11%）是结构决定的，不是资源浪费**：它的启动网格只有 1024（≈ head 数 × 少量并行度），远小于其他阶段（32768–65536），也少于 GPU 的计算单元规模。一条串行状态链**没有更多独立链可供调度**——这才是占用率的上限，而不是单 CTA 占太满。也正因如此，「继续压低单 CTA 资源」或「warp 特化拆 wave」都帮不到 scan。反过来，scan 保持 72 VGPR/线程把 fp32 主状态留在寄存器：在 occupancy 已被网格规模钉死的前提下，这份额外寄存器不会再减少可调度波次，却省下了主状态反复往返 LDS 的开销。
- **高并行阶段占用率就高**（A-matrix 63%、output 62%），印证了「按并行度分工」的设计：token/head 并行的准备与输出能填满机器，串行递推填不满。
- **每个阶段都是 VALU 密集（69–88%）**，MFMA 指令占比都不高——因为矩阵都很小（16×16 子瓦片）。所以 K1 侧的优化不是「堆并行」，而是让每个瓦片少花指令——这正是 32×32×16 MFMA 形状、硬件转置读、硬件 f32→bf16 转换发挥作用的地方。

> 说明：本节数据来自性能最优的 chunk=64（weight-update）路径，与 5.1/5.2 的端到端成绩同配置。耗时/网格/寄存器为 `rocprofv3 --kernel-trace` 实测，occupancy 与指令构成为 `--pmc` 实测。

### 5.4 正确性

对齐 fp64 PyTorch 参考实现（Moonshot AI 官方 `torch_ref` 的数学），涵盖定长/变长、有无初始状态、bf16/fp32 状态等 **30 个 case 全部通过**，误差比（1 − 余弦相似度）均 ≤ 0.005，与官方 `test_fwd_vs_fla` 的阈值一致。

---

## 06. 结语

回顾整条优化路径：FlashKDA 已经完成了最关键的算法一步——用 `CHUNK=16` 在数值稳定性与计算效率之间找到平衡点，并把 token 并行的准备阶段（K1）与 head 并行的递推阶段（K2）拆开。TileLang 沿着这套结构继续优化，但**没有照搬 Hopper 的实现套路**，而是回到 CDNA4 的硬件前提重新做取舍：

- **K1** 用 32×32×16 的 MFMA 形状、硬件转置读和硬件 f32→bf16 转换，压低 chunk 内小矩阵计算的指令与搬运开销；
- **K2** 用直连 global→LDS 异步拷贝把搬运重叠到递推里，用寄存器驻留主状态减少 LDS 往返，用无 barrier 的 ds_bpermute 省掉关键路径上的同步——**并且刻意不用 warp 特化流水线**，因为 CDNA4 没有硬件 mbarrier，拆 wave 对串行链得不偿失。

rocprof 对最优 c64 路径的阶段级数据佐证了这套分工：串行 state-scan 是最大的单个 stage（H=96 约 **24%**、H=64 约 **32%**），仍是优化主战场，但已被 chunk=64 从 chunk=16 路径的 72–78% 压了下来；它 **14% / 11%** 的低 occupancy 由「grid 只有 1024、没有更多独立状态链可调度」这一结构性上限决定，而非资源浪费——这正是「不能靠堆并行、只能压缩单链关键路径」的量化依据。相对地，高并行的 A-matrix / output 阶段 occupancy 达 62%，机器被填满。

这次优化最值得记住的经验是：**同一套算法，换一种架构就得换一套取舍**。指标（occupancy、寄存器、屏障等待）也从来不能脱离具体负载解读——scan 的 14% occupancy 在别的算子里可能是警报，在这条串行状态链上却是硬件与算法结构共同决定的下界。Hopper 上正确的 warp 特化 + TMA + 软件不需要的 mbarrier，在 CDNA4 上未必成立；而 CDNA4 独有的直连 LDS 异步、硬件转置读、32×32×16 MFMA、ds_bpermute，才是这块硬件上的关键杠杆。最终，TileLang 在 MI355 上不仅逐 case 数值正确，性能也稳定反超了 AMD 自家的 vLLM Triton KDA 实现（H=96 快约 16%、H=64 快约 19%）。

---

### 复现

```bash
# 正确性
python examples/kda_flash/test_flash_kda.py

# vs vLLM Triton KDA（需 vLLM 源码树，无需 pip 安装）
PYTHONPATH=/path/to/vllm python examples/kda_flash/bench_vs_vllm.py
```

### 相关能力（TileLang ROCm/HIP 后端）

| 能力 | 暴露方式 |
|---|---|
| 32×32×16 bf16 MFMA | `T.gemm(..., mfma_shape=(32, 32, 16))` |
| 硬件 LDS 转置读 | `T.gemm(..., use_ds_read_tr_b=True)` |
| 直连 global→LDS 异步拷贝 | `T.async_copy(..., linear_lds=True)` / `T.gemm(..., use_padded_a=True)` |
| 硬件打包 f32→bf16 | codegen 自动（gfx950 偶数 lane 宽 cast） |
| ds_bpermute 跨 lane gather | `T.ds_bpermute(value, src_lane)` |
| AMD 指令调度内建 | `T.sched_barrier()` / `T.sched_group_barrier()` / `T.set_prio()` |
