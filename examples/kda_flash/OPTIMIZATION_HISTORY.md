# FlashKDA on gfx950 — Optimization History (rounds 1–8)

> This document is the **historical optimization log** for the TileLang FlashKDA
> port on AMD MI355 (gfx950). It records the round-by-round experiments, the
> dead ends, and the intermediate numbers as they were measured at the time.
>
> **These numbers are historical snapshots and are NOT the current results.**
> For the current, up-to-date performance and per-stage profiling, see
> `README.md` (summary) and `BLOG_TILELANG_GFX950.md` (write-up). The final
> standing: TileLang is faster than AMD's own vLLM Triton KDA on gfx950
> (H=96 ~1.19×, H=64 ~1.24×).

---

## Optimization rounds

**Round 1 — the decoupled 4-kernel pipeline.** (1) the **base** kernel
(L2norm/gate/cumsum/workspace) has no `T.gemm`, so it runs at 256 threads — 3×
faster than 64 (2.50→0.83 ms); kernels with 16×16 MFMA are stuck at 64 threads
(one wavefront). (2) The **A-matrix** must be its own kernel — cramming it into
the 64-thread prepare block cost 8.3 ms.

**Round 2 — matching Triton's structure** (from a direct kernel comparison; see
below):

* **Wide A-matrix kernel** (`_build_amatrix_c64_row`): compute a full 16×64
  destination block-*row* per program instead of a 16×16 block-*pair*. The
  16×64 MFMA output maps to 4 warps (256 threads), escaping the 64-thread pin —
  A-matrix drops 0.85→0.54 ms (H96) / 0.56→0.35 ms (H64), bit-exact. This is the
  single biggest fixed-length win and is now the default in `use_split64`.
* **Distributed inverse** (`use_wu=True`, `_build_wu` + `_build_scan_wu`): the
  fused/split scans apply `INV` *inside* the serial loop (`u = INV@(v−w@S)·β`),
  so the inverse-apply sits on the state critical path. Since `vb = vβ − kβ@S`
  is affine in `S`, `u = INV@vb = u0 − w0@S` with `u0 = INV@(vβ)` and
  `w0 = INV@(kdec·β)` **both S-independent**. A parallel K2w precomputes u0/w0;
  the serial scan then runs only 2 loop-carried GEMMs (`w0@S`, `kg^T@u`),
  matching Triton's `recompute_w_u_fwd` + `chunk_gated_delta_rule_fwd_h`. Output
  is the fully-parallel K2b (`_build_output`). `block_V=32` gives 2× more
  independent serial chains to hide latency (num_stages≥2 hurts — LDS pressure
  lowers occupancy).

**Why TileLang was slower than Triton (kernel-level comparison).** Both scans are
strictly serial over the *same* depth (NT=128 chunks; neither uses a parallel-
prefix scan). The gap was per-step serial work: Triton's `recompute_w_u` hoists
the inverse out of the loop (2 GEMMs/chunk), while TileLang's fused K2 kept
`INV@vb` on the critical path (3 GEMMs/chunk) plus the output GEMMs. Secondary
causes were the 64-thread A-matrix/inverse kernels and no scan pipelining. The WU
path + wide A-matrix address the first two; the residual ~1.1× is the remaining
per-step MFMA latency of the serial chain.

**Autotuning.** Triton autotunes tile/warp/stage counts per shape; TileLang used
fixed configs. `flash_kda_fwd(..., autotune=True)` grid-searches the c64 knobs
(recurrence path fused-vs-WU, `block_V ∈ {16,32,64}`, `num_stages ∈ {1,2}`,
A-matrix `threads ∈ {128,256}`), times each end-to-end (min over 60 iters), and
caches the winner per `(B,T,H,D)` to `autotune_cache.json` (subsequent calls hit
the cache, no re-tune). The sweep confirms the manual findings: `num_stages≥2`
always regresses (LDS pressure lowers occupancy) and the wide A-matrix wants the
full 256 threads.

**Round 3 — the base/preprocess kernel** (from the rocprofv3 per-stage profile
below). `rocprofv3` revealed the *biggest* single gap was not the serial scan but
the **base kernel** (l2norm + gate + cumsum + workspace-pack): it ran at 22.7%
occupancy with **37% LDS bank conflicts** and was 3× slower than Triton's split
preprocess. Two fixes (`_build_base_c64`): (1) load q/k/g straight into fragments
instead of staging them in shared memory — that removed ~64 KB of LDS and lifted
occupancy 22.7→41%; (2) pad the one remaining shared array `gc_s` to `D+1`
columns so `T.cumsum(dim=0)`'s strided column reads stop colliding on one bank —
bank conflict 37→4%. Base dropped **0.83→0.66 ms (H96) / 0.58→0.41 ms (H64)**,
bit-exact.

| H | fixed default | **autotuned** | vLLM Triton c64 | tuned / vLLM |
|---|---:|---:|---:|---:|
| 96 | 2.75 ms | **2.75 ms** | 2.54 ms | 1.08× |
| 64 | 2.05 ms | **2.00 ms** | 1.93 ms | 1.04× |

Cumulative: the gap went 1.29–1.42× → 1.10–1.11× → **1.04–1.08×** (H=64 is
essentially at parity). The residual is the serial state-scan, which is
latency-bound on *both* sides — Triton's own `chunk_gated_delta_rule_fwd_h` runs
at 5.9% occupancy — so closing it further needs a structurally different scan,
not more tuning.

**Per-stage profile (rocprofv3, gfx950, H=64, T=8192).** How the six kernels
compare, and where the residual gap lives:

| stage | TileLang | Triton | note |
|---|---:|---:|---|
| preprocess (l2norm+gate+pack) | 0.41 ms | 0.20 ms | was 0.59 ms @ 37% bank-conflict; now 41% occ |
| A-matrix (kkt) | 0.38 ms | 0.34 ms | wide 16×64 row kernel, 67% occ |
| inverse | 0.08 ms | 0.14 ms | TL faster |
| recompute_w_u | 0.21 ms | 0.26 ms | TL faster |
| **state-scan (serial)** | **0.66 ms** | **0.36 ms** | latency-bound both sides (TL 12% / TR 5.9% occ) |
| output | 0.23 ms | 0.25 ms | TL faster |

TileLang wins 3 of 6 stages; the two remaining gaps are the serial scan
(structural) and a residual in preprocess (now compute/VALU-bound, ~50% VALU).

**Round 4 — attacking the serial scan (three structural experiments).** The scan
is the last big gap (0.66 vs 0.36 ms). Three directions were built and measured
in isolation; only one produced a win, and it wasn't the expected one:

1. *Two-level segmented scan* (compose per-chunk affine transitions
   `S_t = A_t·S_{t-1} + B_t`, `A_t = diag(2^g) − kgᵀ·w0`, into `G` groups to cut
   the serial chain 128→~24). Numerically safe on real data (the KDA gate decays
   `A_t`→0 within ~16 chunks, no blow-up; bf16 err ≈ 0). **Rejected on cost**: the
   [D,D] group-composition alone is 0.32 ms, and the finalize pass (16-chunk scan
   × 8× more blocks) is 0.66 ms by itself — the 8× block count saturates the GPU,
   erasing the shorter-chain occupancy benefit. Full Dir-1 would be ~2× slower.
2. *Scan `threads`-count sweep* — the real lever for the scan is its **`threads`
   count**. bV64/threads=256 is ~27% faster than the old bV32 default for H=96.
   Added `threads` to the autotuner.
3. *Fuse recompute_w_u into the scan* (drop the u0/w0 global round-trip, 537–805
   MB). **Rejected**: the scan is latency-bound with `MemUnitBusy=0`, not
   bandwidth-bound, so the round-trip was free; folding the `Inv@` GEMMs into the
   loop puts S-independent work onto the serial critical path — 1.8× slower.

Takeaway: the serial scan is at an architectural floor (Triton's equivalent is
also latency-bound at 5.9% occupancy). The tuner now includes the one real win
(scan `threads`); closing the scan further is not a tuning problem but would need
a fundamentally different algorithm for the state recurrence.

**Round 5 — the preprocess residual (`gc_pad` sweep, reaching parity).** A fresh
rocprofv3 pass showed preprocess was *still* the second-biggest gap (H96 +0.47 ms,
1.7–2.3×), even after round 3. First hypothesis — split it into l2norm + gate to
raise occupancy — was **built and rejected**: the gate half stayed at 41 %
occupancy (the cumsum buffer `gc_s`, not l2norm register pressure, is the
limiter), and the split only added a redundant QN/KN round-trip. The actual win
was a one-line tune: **`gc_pad` (the cumsum buffer's column padding), swept 0→8,
has a clear optimum at 4** — base drops **0.60→0.41 ms (H96) / 0.48→0.35 ms
(H64)**, bit-exact. Occupancy barely moves (40→43 %) but **VALU busy jumps
50→61 %**: pad=4 lands the cumsum's strided-column accesses on a better LDS stride
so the compute stops stalling. (`gc_pad=1` from round 3 was nearly the *worst*
setting — it fixed the bank-conflict counter but not the access stride.)

| H | round-3 | **round-5 (gc_pad=4)** | vLLM Triton c64 | tuned / vLLM |
|---|---:|---:|---:|---:|
| 96 | 2.75 ms | **2.45 ms** | 2.50 ms | **0.98×** |
| 64 | 2.00 ms | **1.89 ms** | 1.84 ms | 1.02× |

Cumulative: **1.29–1.42× → 1.10–1.11× → 1.04–1.08× → 0.98–1.02×**. TileLang is now
at parity with vLLM's Triton KDA on gfx950 (faster at H=96), the residual being
only the architectural serial-scan floor that also bounds Triton.

**Round 6 — porting Triton's kernel techniques.** A line-by-line read of vLLM's
KDA kernels surfaced three portable ideas; two landed, one didn't:

1. *cumsum-as-matmul* (from `kda_gate_cumsum_fwd_kernel`): Triton computes the
   chunk cumsum as `tl.dot(tril_ones, gate)` — an MFMA — not a scan. Ported to
   `_build_base_c64` (`cumsum_matmul=True`, now default): `gc = tril_ones @ g_act`
   runs on the base kernel's **otherwise-idle MFMA units** (MfmaUtil was 0) and
   drops the shared cumsum-scan buffer. Base **0.64→0.55 ms (H96) / 0.44→0.37 ms
   (H64), +14–16 %**, bit-exact; +3.3 % end-to-end (same-run A/B).
2. *state stays in registers in the scan* (Triton keeps `b_h` in fp32 registers,
   never bounced to shared). TileLang's `T.gemm` needs LDS operands on CDNA so the
   fp32→bf16 shared cast can't be fully removed, but routing the `Hb` store off
   the already-cast shared copy (instead of a second fragment read) trimmed the
   scan ~3 %.
3. *split l2norm from gate* (Triton runs them as separate high-occupancy
   kernels): re-tried now that cumsum-as-matmul freed the LDS — **rejected**, it's
   H-dependent (H96 +7 % but H64 −11 %: the extra QN/KN global round-trip outweighs
   the occupancy gain once preprocess is already small). Not worth a second kernel
   + tuner axis.

Net after round 6: base preprocess is 14–16 % faster on the idle MFMA path;
end-to-end stays at parity (the serial scan still dominates and is at its floor).

**Round 7 — porting a Triton *compiler* mechanism (waves-per-eu occupancy hint).**
Reading the Triton AMD backend (`third_party/amd/backend/compiler.py:461-469`)
showed it hands LLVM an explicit per-kernel occupancy contract — it sets
`amdgpu-waves-per-eu` and a tight `amdgpu-flat-work-group-size` on every kernel
before the O3 pipeline, and autotunes `num_warps` per (split) kernel to size that
budget. TileLang emitted **none** of this: `codegen_hip.cc` produced only the
1-arg `__launch_bounds__(threads)`, and there was no waves-per-eu knob (only
`set_max_nreg`, a NVIDIA-PTX no-op on ROCm). This is a TileLang-core gap, so the
fix lives on a separate branch (`feat/rocm-waves-per-eu-launch-bounds`): a new
`T.annotate_waves_per_eu(n)` annotation whose value HIP codegen emits as the 2nd
`__launch_bounds__(threads, n)` argument (= min warps/EU → `amdgpu-waves-per-eu`).
Default codegen is unchanged (attr absent → 1-arg form).

Result on the base kernel: **`waves_per_eu=3` gives +9–10 %** (0.57→0.51 ms H96,
0.36→0.33 ms H64), bit-exact, now the base default. Notably the occupancy *metric*
drops 43→35 % yet it's faster — the win is better instruction scheduling from the
single-register-budget contract (as Triton's own comment predicts), not raw
occupancy. `wpe≥6` spills registers → 1.5–2× slower. The **serial scan gets ~0 %**
(it's latency-bound by the dependency chain, not the register budget). End-to-end:
+1.6 % (base diluted by the other five kernels). This is the first *compiler*-level
lever ported; more (async `buffer_load→lds`, `sched.barrier` pingpong) remain
TileLang backend gaps.

**Round 8 — moving the decayed-tile pack out of base (matching Triton's split).**
A per-stage read of vLLM's kernels showed the "preprocess" gap was an *unequal
work-split* artifact, not a real deficit: TileLang's base packed the decayed tiles
`WS = {kdec, qdec, kres}` (a 3×D-per-token write), whereas Triton's l2norm /
gate_cumsum kernels emit none of that — they defer the decay to `recompute_w_u`
(an already-running GEMM kernel). Ported the same split: base now skips the WS
write (`pack_ws=False` on the WU path); the decayed tiles are recomputed from
`QN`/`KN`/`GC` in the downstream kernels — `kdec` in `_build_wu`, `qdec` in
`_build_output` (`recompute_qdec=True`), `kres` per-chunk in `_build_scan_wu`.
Base drops **0.50→0.35 ms (H96) / 0.33→0.24 ms (H64), −30 %**, now *faster* than
Triton's preprocess (~0.38/0.29 ms); bit-exact. Same-run e2e A/B: **+4–4.7 %**
(the single biggest e2e win — base got a third lighter and the recompute is
near-free on the parallel wu/output kernels, cheap vs the scan's loop GEMMs).
Preprocess went from 1.44–1.53× behind to at/below parity. The residual e2e gap
is now essentially just the serial scan.

**Note on measurement:** this is a shared/contended box; the CUDA-event
**median** intermittently spikes (throttling) while the **min** stays stable —
hence `benchmark.py` reports both. On an idle dedicated MI355 median ≈ min.
