# FlyDSL vs TileLang：布局处理的架构对比与对 TileLang 的改进路径

> 本文是攻 FlashKDA scan（examples/kda_flash）性能时的一个副产品。攻 scan 的
> C-累加器 → B-操作数 relayout 攻不动，反而定位到 TileLang 一个真实的架构边界，
> 并在 AMD 自家的 FlyDSL 里找到了对照。结论对**整个 TileLang** 有意义，不限于 KDA。
>
> 所有断言都带 `file:line` 证据，已逐条核验（2026-08）。区分「好想法」与「对 TileLang
> 可落地」，并标注改动量（小 feature / 中等重构 / 核心重设计）。

对照对象：
- **FlyDSL** `/home/work/FlyDSL` —— "Flexible Layout DSL"，Python DSL + MLIR（Fly 高层
  布局代数 dialect + FlyROCDL 硬件 dialect，按架构分 CDNA3/CDNA4/GFX11/GFX120X/GFX1250）。
- **TileLang** `/home/work/tilelang` —— Python DSL（`T.gemm`/`T.Parallel`/`T.copy`）经
  TVM/TIR 下降到 HIP/CUDA，布局由 `LayoutInference` pass 自动推断。

---

## 0. 三条最高价值结论（TL;DR）

1. **TileLang 其实已经具备 FlyDSL 布局能力的 ~80%，只差「暴露」。** 它有完整的
   CuTe 风格布局代数（`tilelang/layout/cute.py`）、`Fragment` 支持用户自定义
   `forward_thread_fn`/`forward_index_fn`（`tilelang/layout/fragment.py:23`）、
   `T.annotate_layout` 手动 pin 布局（`tilelang/language/annotations.py:30`），
   连 `GemmNode::InferLayout` 都已经会消费被 pin 的 Fragment 布局（`src/op/gemm.cc:246`）。
   **缺的不是机制，是把它接到 ROCm MFMA 的 `T.gemm` 上**——ROCm 路径现在用手写 closure
   （`tilelang/rocm/intrinsics/mfma_layout.py`），CuTe 代数只接了 CUDA 的 wgmma/tcgen05。

2. **FlyDSL 真正的架构优势是 atom → tiled-copy 的「布局按构造匹配」。**
   每个硬件 MMA 是一个 *atom*，发布自己的 thread-value 布局（`getThrValLayoutA/B/C`，
   `lib/Dialect/FlyROCDL/CDNA4/MmaAtom.cpp:122`）；copy 从 MMA *派生*：
   `make_tiled_copy_A(copy_atom, tiled_mma)`（`python/flydsl/expr/derived.py:143`）读
   `tiled_mma.tv_layout_A_tiled`。于是「填操作数的 copy」和「消费它的 MMA」**布局天生一致**，
   无需推断、不会冲突。TileLang 的 `T.gemm` 发一个固定布局、指望周围 `T.Parallel`/`T.copy`
   能被推断成一致，对不上就抛异常。

3. **scan-relayout 限制是真实且结构性的。** TileLang **没有自动 relayout 插入**：两个
   op 对同一 buffer 要求不兼容布局时，推断直接抛 `LayoutConflictException`
   （`src/op/parallel.cc:693`），没有「插一个 shuffle / LDS 中转来调和」的 fallback。
   FlyDSL 绕开它，是因为用户**预先构造**布局使其重合（flash-attn 的 "K-permuted P layout"，
   `kernels/attention/flash_attn_utils.py:3830`）。

---

## 1. 核心哲学差异：显式 vs 自动

| 维度 | FlyDSL | TileLang |
|---|---|---|
| 布局 | CuTe 风格**显式代数**，用户直接 `make_layout`/`crd2idx`/`compose`/`make_tiled_copy_A/B/C` | **自动推断**，`T.gemm`/`T.Parallel` + `LayoutInference` pass |
| 冲突处理 | 不会冲突（用户构造使其重合） | 抛 `LayoutConflictException`，**无自动 relayout** |
| 多架构 | dialect 分 CDNA3/4/GFX11/120X/1250，每代专门 atom | `tilelang/rocm` + `tilelang/cuda`，ROCm MFMA 为手写 closure |
| 抽象 | 显式 MmaAtom/CopyAtom 组合 | `T.gemm` + emitter |
| 代价 | 底层可控，correctness 推给用户（样板多） | 高层简洁、少错，但表达受限于「pass 能推什么」 |

**谁更好？取决于场景**——不是一边倒：
- **常见情况 TileLang 更好**：`T.gemm(A,B,C)` 零布局代码，比 FlyDSL 的
  `make_tiled_mma`/`make_tiled_copy` 样板少错得多。自动推断是优点。
- **专家场景 FlyDSL 更强**：需要「让两个 MMA 的布局按构造重合」时（如 flash-attn 的
  P → 下一个 MMA 的 B 操作数），FlyDSL 直接构造，TileLang 的推断可能拒绝。

理想设计是 **默认自动 + 可选显式覆盖**——TileLang 已经 ~80% 到位（见 §0.1）。

---

## 2. 逐问对照（带 file:line）

### Q1 布局代数完整度
- **FlyDSL**：完整 CuTe 集——`composition, complement, logical_divide/product,
  coalesce, crd2idx/idx2crd, make_composed_layout, Swizzle`
  （`python/flydsl/expr/primitive.py:834-985, 491`）+ TV 构造器（`derived.py:111-175`）。
- **TileLang**：**同样的代数已存在**于 `tilelang/layout/cute.py`
  （`coalesce:178, composition:188, complement:204, logical_divide:208, make_layout:212`），
  但目前**只接到 CUDA 的 wgmma/tcgen05 生成器**
  （`tilelang/cuda/intrinsics/macro/wgmma_macro_generator.py`），**ROCm MFMA 没用它**。
- **逃生舱已成雏形**：`T.annotate_layout({buf: Fragment(shape, forward_thread_fn=...,
  forward_index_fn=...)})` 让专家 pin 一个 fragment 的 thread-value 映射；它在推断前把
  布局种进 `layout_map`/`strict_layout_map`（`src/transform/layout_inference.cc:325,358`）。
  缺的是**让这个 pin 的布局流进 `T.gemm` 的操作数选择**。

### Q2 多架构后端组织
- **FlyDSL**：每个子目标的 atom lowering 独立
  （`lib/Dialect/FlyROCDL/{CDNA3,CDNA4,GFX11,GFX120X,GFX1250}/{MmaAtom,CopyAtom}.cpp`，
  各 ~150-530 行），背后是统一的 atom *接口*（`getThrValLayout*`, `emitAtomCallSSA`）。
- **TileLang**：`tilelang/rocm` vs `tilelang/cuda` 在 Python 生成器层分，但 ROCm MFMA
  布局是硬编码 closure（`mfma_layout.py`），不是统一 atom 接口。**加 gfx1250/WMMA 要写
  新 closure 表，而非派生新 atom 子类。**
- **意义**：FlyDSL 的 atom 接口更易扩展。TileLang 若持续加 AMD 架构，采用 `MmaAtom`
  统一接口是**中等重构**，值得。

### Q3 atom 抽象
- `make_tiled_copy_A(copy_atom, tiled_mma)`（`derived.py:143`）**保证** copy 与 MMA 布局一致——
  这正是 flash-attn 无 LDS 往返 P 交接的使能点。
- TileLang 的 `T.gemm`+emitter 无法表达「给我一个匹配这个 MMA 操作数布局的 copy」，
  必须过推断，而推断可能拒绝。

### Q4 autotune
- 两者精神相似。FlyDSL：`@autotune(configs=[Config(...)])` + `prune_configs_by` + 磁盘缓存
  （按工具链/设备/env 指纹）（`python/flydsl/autotune.py:120,198,343`）。
- TileLang：`@tilelang.autotune(configs=, ref_prog=, rtol/atol, early_stop=)`
  （`tilelang/autotuner/tuner.py`）——**内建 ref-prog 正确性校验 + 早停**，验证更丰富。
- 大致平手；TileLang 的验证更强，FlyDSL 更精简。

### Q5 给 TileLang 的具体改动
- **小-中改动，且是现有代码的增量**：给 `T.gemm` 加可选 `a_layout=`/`c_layout=` kwarg，
  在 `GemmNode::InferLayout`（`src/op/gemm.cc:246`）里**不调 `tl.gemm.infer_layout`、
  而是把用户 `Fragment` 种进 `results`**——复用现成的
  `annotate_layout → strict_layout_map` pin 路径（`layout_inference.cc:325`）。
  **不是重设计，是暴露一个钩子。** 能让专家把「一个 gemm 的 C 累加器」和「下一个 gemm 的
  B 操作数」构造成重合布局，如 FlyDSL。

---

## 3. 诚实的边界

1. **这个逃生舱解不了 KDA scan。** 即便布局重合，KDA 状态 `S` 每步还被 decay（VALU）读
   （`S *= exp2(glast)`），而对 MMA-B 最优的 fragment 布局对 lane-local VALU 不友好。所以
   「让布局重合」的钩子能解 **flash-attn 类**（P 用完即弃）场景，但 **KDA 类**（状态 MMA +
   VALU 双重身份）仍需要 relayout op 或接受次优 VALU 访问。参见 `REGISTER_RESIDENT_SCAN.md`：
   register-resident 的物理 relayout（ds_bpermute / permlane）已被实测证伪。

2. **真正的通用解是自动 relayout 插入** —— 冲突时（`parallel.cc:693`）emit 一个
   shuffle/LDS-bounce op 来调和，而非抛异常。**这是核心重设计**，且收益受限于 relayout 本身
   的物理成本（KDA 上已证太贵）。

3. **TileLang 的自动推断在常见情况下确实更好**，不能只夸 FlyDSL。正确方向是
   **默认自动 + opt-in 显式覆盖**。

---

## 4. 给 TileLang 的落地建议（按改动量排序）

| 建议 | 改动量 | 能解什么 | 关键落点 |
|---|---|---|---|
| `T.gemm` 加 `a_layout=/c_layout=` 钩子，消费用户 Fragment | **小** | flash-attn 类「布局按构造重合」；专家绕过推断 | `src/op/gemm.cc:246`，复用 `annotate_layout` 路径 |
| 把 CuTe 代数（`cute.py`）接到 ROCm MFMA 路径，替代手写 closure | **中** | 布局可组合/可验证；为上一条铺路 | `tilelang/rocm/intrinsics/mfma_layout.py` |
| 引入统一 `MmaAtom`/`CopyAtom` 接口（仿 FlyDSL）替代 per-arch closure | **中** | 多 AMD 架构（gfx1250/WMMA）可扩展性 | `tilelang/rocm/intrinsics/` |
| LayoutInference 冲突时自动插 relayout（shuffle/LDS）而非抛异常 | **核心重设计** | KDA 类状态双角色；但物理成本受限 | `src/op/parallel.cc:693` |

**总判断**：前三条是**增量、有界、值得**的改进（尤其第一条，几乎是纯暴露钩子）；第四条是
根本性的，且对 KDA 这类特定负载收益不确定（relayout 物理成本墙）。这几条对整个 TileLang
的影响面，远大于 FlashKDA 这一个 kernel 的边际优化。

---

## 关键文件索引

**TileLang**：`tilelang/layout/cute.py`（布局代数）、`tilelang/layout/fragment.py:23`
（自定义 Fragment）、`tilelang/language/annotations.py:30`（annotate_layout）、
`src/op/gemm.cc:221-259`（InferLayout hook）、`src/op/parallel.cc:668-731`（冲突抛出）、
`src/transform/layout_inference.cc:325-366`（pin 种入）、
`tilelang/rocm/intrinsics/mfma_layout.py`（ROCm 手写 closure）。

**FlyDSL**：`python/flydsl/expr/primitive.py:834-985`（CuTe 代数）、
`python/flydsl/expr/derived.py:111-175`（TV / tiled-copy 派生）、
`lib/Dialect/FlyROCDL/CDNA4/MmaAtom.cpp:122`（atom thread-value 布局）、
`kernels/attention/flash_attn_utils.py:3830`（K-permuted P layout）、
`python/flydsl/autotune.py`。
