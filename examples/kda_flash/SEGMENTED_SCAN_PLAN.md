# FlashKDA Segmented Parallel Scan — Design & Evidence

Breaking the serial recurrence dependency is the only optimization lever that
(a) touches the actual bottleneck and (b) does not depend on TMA. This doc is the
施工图 (build plan) for a TileLang two-level scan prototype.

## 1. The bottleneck, proven in source

FlashKDA's recurrence kernel is a 128-step serial loop. Evidence from
`MoonshotAI/FlashKDA` (`csrc/smxx/`, read 2026-08-04 on the H100 box):

| # | file:line | what it proves |
|---|-----------|----------------|
| 1 | `fwd_kernel2.cuh:236` | `t_tiles = (seq_len+CHUNK-1)/CHUNK` → T8192/CHUNK64 = **128 iters** |
| 2 | `fwd_kernel2.cuh:434` | `for (int t=0; t<t_tiles; ++t)` — the serial recurrence loop |
| 3 | `fwd_kernel2.cuh:659-660` | Phase 6: `s_acc = s_acc * g_total + k_restored_t @ U` — **loop-carried** state update (shared `s_acc`, line 457, updated in place; read in Phase 2/3 as `out = q@s_acc`) |
| 4 | `fwd_launch.cu:203` | `dim3 grid_k2(N, H)` = 96 blocks — **chunk dim is NOT on the grid**, it lives entirely inside the serial for-loop |

Consequence (ncu, H100): recurrence `warps_active = 9.4%`, `long-scoreboard
stall = 0.43` (memory-wait ≈ 0). The kernel is latency-bound on the serial
dependency, not memory. TMA cannot help (confirmed: gfx950 without TMA sits at
the same 9.1% occupancy / 0.12% mem-stall).

## 2. The recurrence is affine → associative → parallelizable

Each chunk's state update is an **affine map** in the state:

```
S_c = M_c · S_{c-1} + N_c
M_c = diag(exp2(g_total_c)) − k_res_cᵀ · W0_c      [Dk,Dk]
N_c = k_res_cᵀ · u0_c                               [Dk,Dv]
u0_c = INV_c · (β⊙v_c) ,  W0_c = INV_c · (β⊙k_dec_c)   (independent of S)
```

FlashKDA **fuses** M_c's decay part (`* g_total`) and delta part (`kᵀ@U`) into
one Phase-6 step — M_c is never materialized. Affine maps compose associatively:

```
(M_b, N_b) ∘ (M_a, N_a) = (M_b·M_a,  M_b·N_a + N_b)
```

so chunks can be regrouped without changing the result. **fp64 prototype
(`_proto_segscan.py`) verified this is bit-exact: G=2/4/8/16 all give
max-abs err = 0.000e+00 vs the serial scan.**

## 3. How segmentation handles the serial dependency

Split 128 chunks into G segments of L=128/G each. Three phases:

```
Phase A — COMPOSE (parallel: G×H blocks, each does L serial steps)
  For each segment s, fold its L chunk-maps into ONE segment map:
    M_seg[s] = M_{last} · … · M_{first}      (matrix product)
    N_seg[s] = fold of the affine N's
  This IS still serial *inside* a segment (length L=128/G), but the G segments
  run INDEPENDENTLY — no cross-segment dependency, because a segment map is
  computed from ZERO entry state (pure M/N fold, state-independent).

Phase B — SHORT SERIAL SCAN (length G, tiny)
  Scan the G segment maps to get each segment's true ENTRY state:
    S_entry[0] = S0
    S_entry[s] = M_seg[s-1] · S_entry[s-1] + N_seg[s-1]
  This is the ONLY remaining serial chain, and it's length G (e.g. 8), not 128.

Phase C — RECONSTRUCT (parallel: G×H blocks, each does L serial steps)
  Given each segment's correct entry state from Phase B, re-run the L chunks
  inside it to emit per-chunk states/outputs. Segments run in parallel again.
```

**The serial dependency is not removed — it is SHORTENED and RELOCATED.** The
128-long global chain becomes: L-long *independent* folds (A) + a G-long serial
chain (B) + L-long *independent* replays (C). Critical-path serial length drops
from 128 to (L + G) = (128/G + G), minimized near G=√128≈11. More importantly,
grid goes `(N,H)` → `(N,H,G)`: 96 blocks → 96×G blocks, directly lifting the
9.4% occupancy that is the real floor.

## 4. Precision

- **Math**: exact. Affine associativity; fp64 prototype err = 0 at all G.
- **Implementation risk**: composing M_seg = ∏M_c is an explicit bf16 matrix-
  product chain that FlashKDA today avoids (it fuses decay+delta). bf16 rounding
  accumulates over the chain → needs **fp32 intermediate state** in Phase A/B.
  That fp32 cost is part of the compose overhead — precision and the
  "compose-cost vs serial-shortening" perf tradeoff are the same coin.
- **Numeric range of M_c**: benchmark gate → `‖M_c‖≈1e-42` (underflows in a
  product); trained-model gate → `‖M_c‖≈1` (slow drift). fp32 intermediates
  cover both. Decay window measured: p≈0.5 (benchmark) → 1 chunk; p=0.001
  (long-memory channel) → 19 chunks. So compose CANNOT be skipped in general.

## 5. Perf feasibility (first-order) & gate

Microbench (`_proto_perf.py`, gfx950, batched-bmm emulation, HIP-graph):

| G | compose+M | reconstruct | total | vs baseline |
|---|----------:|------------:|------:|------------:|
| baseline (128 serial) | — | — | 1.320ms | 1.00x |
| 8 | 0.668 | 0.450 | **1.202** | **0.91x** |
| 16 | 0.635 | 0.422 | 1.213 | 0.92x |

First-order signal: G=8 → 0.91x (feasible; wider batches amortize each matmul).
This **contradicts** the earlier "two-level scan ~2x slower" rejection — that
rejection composed at chunk granularity with full compose; here compose is a
parallel bmm chain across G×H.

**Caveats (un-quantified at kernel level):** (1) explicit M_c materialization
(new global round-trip; non-WU path never builds M_c today); (2) compose FLOPs
squeeze LDS/registers in a fused kernel — torch's rocBLAS batched-GEMM
efficiency may not port. Upside cap: recurrence is 53% of e2e (1389us); 0.91x →
~1264us → ~−4.8% e2e, minus kernel-level discount.

## 6. Next step

Minimal two-kernel TileLang prototype (compose + reconstruct only, G=8). Measure
real gfx950 wall-clock vs the current 1389us fused recurrence. **STOP if the real
kernel ≥ 1389us** (first-order 0.91x failed to land) → revert to "parity is the
practical optimum". Reuse WU-path u0/W0 (already built) for M_c/N_c.

## 7. VERDICT (2026-08-14): STOP gate triggered — do NOT build the prototype ❌

fp64 math re-verified bit-exact (`_proto_segscan.py`, err=0 at G=2/4/8/16). But the
real gfx950 **Phase-A compose kernel** (`_proto_compose.py`, TileLang, G segments ×
H blocks, each folding L `[D,D]@[D,D]` maps) measured:

| G | L | compose min (gfx950) |
|---|---|---|
| 4  | 32 | 240 µs |
| 8  | 16 | 427 µs |
| 16 | 8  | 249 µs |
| 32 | 4  | 255 µs |

**Compose floors at ~240 µs, flat across G — it is latency-bound, not FLOP-bound**
(FLOP-ideal is ~7 µs). That floor *alone already equals the entire baseline WU
serial scan* (~232 µs H64 measured). The full segmented path is compose + Phase-C
reconstruct (itself a second full scan) + building M_c/N_c → **~2× slower**,
reproducing the round-4 rejection.

**Structural root cause (why it can't be tuned away):** segmentation does NOT
reduce total serial GEMM steps. Baseline = 128 steps (one block/head). Segmented =
compose (G×L = 128 steps) + reconstruct (128 steps) = **256 serial GEMM steps**,
merely spread over ×G blocks. Worse, each compose step is a heavier `[D,D]³`
matmul (vs baseline's thin `[64,64,128]`) and pays the *same* fragment→shared→
barrier round-trip that makes the scan latency-bound in the first place. Splitting
across G blocks lifts occupancy but cannot beat the doubled + heavier step count.

The plan's §5 "0.91×" came from a torch batched-bmm emulation (§5 caveat 2
explicitly flagged rocBLAS efficiency may not port) — it did not port. Same lesson
as the register-resident scan: a microbench that under-models the real per-step
cost gives false green. **The serial scan is confirmed at the architectural floor**
(Triton's equivalent is also latency-bound at 5.9% occupancy). No further scan
algorithm change is pursued; TileLang stays at parity/ahead end-to-end via the
tuning + primitive wins already landed.
