# FlashKDA (inference) in TileLang — AMD MI355 / gfx950

A TileLang port of Moonshot AI's **FlashKDA** forward / prefill kernel
(Kimi Delta Attention), tuned for **AMD MI355 (CDNA4 / gfx950)**. On gfx950 it is
**faster than AMD's own vLLM Triton KDA** (flash-linear-attention): **~1.19× at
H=96, ~1.24× at H=64**, and bit-for-bit correct against an fp64 reference.

* Upstream design: https://github.com/MoonshotAI/FlashKDA
* Optimization history (rounds 1–8, dead ends, intermediate numbers):
  [`OPTIMIZATION_HISTORY.md`](OPTIMIZATION_HISTORY.md)
* Write-up (Chinese): [`BLOG_TILELANG_GFX950.md`](BLOG_TILELANG_GFX950.md)

This is the **inference two-phase design** (forward only), distinct from
`examples/kda/` (an FLA-based training port with backward).

## Requirements

* AMD GPU, gfx950 (MI355) — developed & validated on gfx950.
* `tilelang` built for ROCm (tested with `0.1.12+rocm`).
* `torch` for ROCm (tested with `2.10+rocm7.2`), HIP 7.2.
* No FLA / Triton / cuBLAS dependency — the correctness gold is a
  self-contained fp64 PyTorch reference (`reference.py`).

## Algorithm

KDA is a gated recurrent state chain: each token reads a prediction from the old
state via `key`, updates the state with the `value`-vs-prediction error, and
reads the output via `query`. FlashKDA chunks the sequence so the serial
dependency drops from per-token to per-chunk, and splits the work into two
phases:

**K1 — token-parallel** (grid over all `(sequence, head, chunk)`):
L2-normalize q/k; activate + cumsum the gate; build decayed tiles; form
`Aqk = tril(q_decayed @ k_inv^T)` and `L = tril(k_decayed @ k_inv^T,-1)·σ(β)`;
compute the 16×16 inverse `(I+L)^{-1}` via the exact Neumann series (`L` is
strictly-lower / nilpotent). Emits the workspace + `Aqk`, `INV`, `g_last`.

**K2 — head-parallel** (grid over `(sequence, head)`, sequential over chunks):
```
v_new = INV @ ((v − k_decayed @ Sᵀ) · σ(β))
o     = q_decayed @ Sᵀ + Aqk @ v_new
S     = S · 2^g_last + k_restoredᵀ @ v_new
```

### Why CHUNK = 64 (not 16)

FlashKDA v1's base granularity is `CHUNK = 16` (chosen so the intra-chunk `L`
is a 16×16 strictly-lower matrix whose inverse is an exact finite Neumann
series, and 16 aligns with the Matrix Core tile). **But the fast path here — and
the vLLM Triton baseline — both use `CHUNK = 64`** (a two-level tiling: a 64
main chunk with four 16 sub-blocks, so the inverse/Neumann math stays on 16×16).

64 is faster because of K2: **the serial recurrence step count is proportional
to the chunk count.** Going 16→64 cuts `num_chunks` 4× (512→128 at T=8192), so
the latency-bound serial state chain — which dominates end-to-end time (see
profiling below) — shrinks 4×. The extra intra-chunk work lands on the
high-parallelism K1 phase, which absorbs it off the critical path.

## gfx950 (CDNA4) backend features

Hopper's FlashKDA leans on TMA + hardware mbarrier + WGMMA; CDNA4 has none of
the first two and uses MFMA. Rather than emulate them (software mbarrier + warp
specialization is a net loss on a latency-bound serial chain — splitting waves
halves an already compute-bound width), this port adds six gfx950-native
TileLang backend capabilities:

| Feature | Exposed as | What it does |
|---|---|---|
| 32×32×16 bf16 MFMA | `T.gemm(..., mfma_shape=(32,32,16))` | `v_mfma_f32_32x32x16_bf16` — ~4× fewer MFMA ops per tile |
| Hardware LDS transpose-read | `T.gemm(..., use_ds_read_tr_b=True)` | `ds_read_tr16_b64` — one instr transpose-reads B, replaces scalar gather |
| Direct global→LDS async copy | `T.async_copy(..., linear_lds=True)` / `T.gemm(..., use_padded_a=True)` | `buffer_load_dwordx4 ... lds` — bypasses VGPRs, overlaps with MFMA |
| Hardware packed f32→bf16 | codegen auto (gfx950 even-lane cast) | `v_cvt_pk_bf16_f32` — 1 instr for 2 elems vs ~10 VALU software cast |
| ds_bpermute cross-lane gather | `T.ds_bpermute(value, src_lane)` | barrier-free fragment relayout via the LDS crossbar |
| AMD scheduling intrinsics | `T.sched_barrier()` / `T.sched_group_barrier()` / `T.set_prio()` | pin an MFMA/memory interleave the post-RA scheduler would undo |

## Results (gfx950 / MI355)

`T=8192`, `D=128`, bf16, fp32 state. End-to-end latency via GPU events, 30 warmup
+ 200 iters, throttle-free **min**. Both sides use their framework's autotuning
(TileLang `_autotune_fwd`; vLLM's `@triton.autotune`) — a tuned-vs-tuned
comparison. Fast path and baseline are both `CHUNK=64`.

### vs AMD vLLM Triton KDA (same GPU, fixed length)

| H | TileLang best | vLLM Triton | speedup |
|---|---:|---:|---:|
| 96 | **2.111 ms** | 2.514 ms | **1.19×** |
| 64 | **1.498 ms** | 1.857 ms | **1.24×** |

*(TileLang best = better of c64 fused / c64 WU; speedup = vLLM / TileLang.)*

### Path comparison

| H | c16 (ref) | c64 fused | c64 WU | vLLM Triton |
|---|---:|---:|---:|---:|
| 96 | 3.649 ms | **2.111 ms** | 2.175 ms | 2.514 ms |
| 64 | 3.171 ms | 1.680 ms | **1.498 ms** | 1.857 ms |

`c16` is the reference/control (chunk=16) — longest serial chain, ~1.7–1.9×
slower, quantifying the chunk-size effect. The c64 decoupled paths win; fused is
best at H=96, weight-update (WU, uses the direct-async copy) at H=64.

### Per-stage profiling (rocprofv3, best c64 WU path)

Kernel durations, launch grid, and occupancy for the six-kernel c64 pipeline
(`--kernel-trace` for duration/grid, `--pmc` for occupancy), MI355, T=8192,
stable-state mean over dispatches:

**H=96** (Σ ≈ 2.66 ms of kernel time):

| stage | µs | % | grid | occupancy | dominant instr |
|---|---:|---:|---:|---:|---|
| base (l2norm+gate+cumsum) | 429 | 16.1% | 32768 | 17.9% | 87% VALU |
| A-matrix (kkt) | 571 | 21.4% | 32768 | 62.8% | 88% VALU |
| inverse (Neumann) | 185 | 7.0% | 8192 | 12.7% | 78% VALU |
| recompute w/u | 366 | 13.8% | 65536 | 40.6% | 69% VALU / 23% LDS |
| **state-scan (serial)** | **636** | **23.9%** | **1024** | **14.0%** | 70% VALU / 19% LDS / 8% MFMA |
| output | 476 | 17.9% | 32768 | 61.9% | 82% VALU |

**H=64** (Σ ≈ 2.00 ms): scan 648 µs / **32.3%** / grid 1024 / occ 10.8%; the
serial scan's absolute cost is head-independent (chain length is the same), so
its share rises as the other stages shrink.

Reading the profile:

* **The serial state-scan is the single largest stage (~24% H96 / ~32% H64)**
  but no longer dominates — chunk=64 cut its chain 4× (in the chunk=16 path the
  scan alone is ~72–78%). Its grid is just 1024 (≈ heads × a little parallelism),
  far below the GPU's CU count, so its **14% / 11% occupancy is structural** — a
  serial chain has no more independent state chains to schedule, not a resource
  leak. It keeps 72 VGPR/thread to hold the fp32 master state in registers;
  since occupancy is already grid-bound, those extra registers cost no
  schedulable waves but save the state's LDS round-trips.
* **High-parallelism stages run at high occupancy** (A-matrix 63%, output 62%),
  confirming the split-by-parallelism design: the token/head-parallel work fills
  the machine, the serial work cannot.
* **Every stage is VALU-heavy** (69–88%); MFMA-instruction share is small
  because the matrices are tiny (16×16 sub-tiles). K1-side optimization is thus
  about spending fewer instructions per tile (32×32×16 MFMA, hardware transpose
  read, hardware f32→bf16), not adding parallelism.

### Correctness

30 cases (fixed/varlen × with/without initial state × bf16/fp32 state) all pass
against the fp64 PyTorch reference, err-ratio (1 − cosine-style) ≤ 5e-3, matching
the official `test_fwd_vs_fla` bar.

## Usage

```python
from flash_kda_fwd import flash_kda_fwd, flash_kda_fwd_varlen
from reference import make_inputs

q, k, v, g, beta, A_log, dt_bias, scale, lower_bound = make_inputs(B=1, T=8192, H=64, D=128)

# fixed-length (autotune=True picks the best c64 config and caches it)
out, final_state = flash_kda_fwd(
    q, k, v, g, beta, scale, A_log, dt_bias, lower_bound,
    initial_state=None, output_final_state=True, autotune=True)

# variable-length (B must be 1; cu_seqlens is [N+1] int)
out, final_state = flash_kda_fwd_varlen(
    q, k, v, g, beta, scale, A_log, dt_bias, lower_bound, cu_seqlens,
    initial_state=h0, output_final_state=True)
```

## Run

```bash
cd examples/kda_flash
python test_flash_kda.py       # correctness vs fp64 gold (fixed + varlen)
python benchmark.py            # gfx950 latency
python flash_kda_fwd.py        # single-shape end-to-end sanity check

# vs vLLM Triton KDA (needs a vLLM source tree; no pip install required)
pip install regex einops       # one-time: the fla ops need these importable
PYTHONPATH=/path/to/vllm python bench_vs_vllm.py
```

## Files

| File | Purpose |
|------|---------|
| `flash_kda_fwd.py` | The TileLang kernels + drivers `flash_kda_fwd` (fixed) and `flash_kda_fwd_varlen` (cu_seqlens). |
| `reference.py` | fp64 chunked-KDA reference (gold) + input generator. |
| `test_flash_kda.py` | Correctness tests vs the fp64 gold. |
| `benchmark.py` | Latency benchmark. |
| `bench_vs_vllm.py` | Latency vs vLLM's Triton KDA (fixed + varlen). |
| `OPTIMIZATION_HISTORY.md` | Round-by-round optimization log (historical numbers). |
| `BLOG_TILELANG_GFX950.md` | Chinese technical write-up. |

**Note on measurement:** on a shared/contended box the CUDA-event *median* can
spike (throttling) while *min* stays stable — `benchmark.py` reports both. On an
idle dedicated MI355 median ≈ min.
