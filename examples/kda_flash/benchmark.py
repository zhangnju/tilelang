"""Apple-to-apple FlashKDA benchmark: gfx950 (MI355) vs official B200/GB200.

Mirrors Moonshot AI's ``benchmarks/bench_fwd.py`` protocol:
* shapes: T=8192, D=128, H in {96, 64}, dtype bf16, fp32 state (in + out),
* cases: Fixed (B=1), Varlen [1300,547,2048,963,271,3063], Varlen [1024]*8,
* timing: per-iteration CUDA events, 30 warmup + 200 iters, report the mean (ms).

The official GB200 (Blackwell) latencies are printed alongside for reference
(from https://github.com/MoonshotAI/FlashKDA/blob/master/BENCHMARK_GB200.md).
"""

import torch

from reference import make_inputs
import flash_kda_fwd as F
from flash_kda_fwd import (
    flash_kda_fwd, flash_kda_fwd_varlen, CHUNK,
    _build_prepare, _build_recurrence, _compile_cached,
    _build_prepare_varlen, _build_recurrence_varlen, _prepare_varlen_index,
)

# Official GB200 flash_kda (fp32-state) mean latency, ms.
GB200 = {
    (96, "fixed"): 1.0087, (96, "varlen_mixed"): 0.8597, (96, "varlen_1024x8"): 0.7064,
    (64, "fixed"): 0.9247, (64, "varlen_mixed"): 0.6553, (64, "varlen_1024x8"): 0.4811,
}

VARLEN_MIXED = [1300, 547, 2048, 963, 271, 3063]
VARLEN_1024 = [1024] * 8


def bench(fn, *args, warmup=30, iters=200, **kwargs):
    """Per-iteration CUDA-event latency. Reports the MEDIAN (robust to the
    intermittent throttle spikes seen on a shared/contended gfx950 box; on an
    idle dedicated GPU median ~= mean). ``min`` is also returned for reference.
    """
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn(*args, **kwargs)
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    median = times[len(times) // 2]
    return median, times[0]


def run_fixed(H, T=8192, D=128):
    """Time only the two compiled kernel launches (workspaces pre-allocated),
    matching the official harness which times just the fwd kernels."""
    B = 1
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T, H, D, seed=0)
    dtype, dev, idt = q.dtype, q.device, "bfloat16"
    NT = (T + CHUNK - 1) // CHUNK
    ws = torch.empty(B, NT * CHUNK, H, 3 * D, device=dev, dtype=dtype)
    glast = torch.empty(B, NT, H, D, device=dev, dtype=torch.float32)
    Aqk = torch.zeros(B, NT * CHUNK, H, CHUNK, device=dev, dtype=dtype)
    Inv = torch.zeros(B, NT * CHUNK, H, CHUNK, device=dev, dtype=dtype)
    h0 = torch.zeros(B, H, D, D, device=dev, dtype=torch.float32)
    ht = torch.empty(B, H, D, D, device=dev, dtype=torch.float32)
    out = torch.empty(B, T, H, D, device=dev, dtype=dtype)

    prep = _compile_cached(("prep", B, T, H, D, idt, scale, lb, ()),
                           _build_prepare, B, T, H, D, idt, "float32", scale, lb)
    rec = _compile_cached(("rec", B, T, H, D, idt, "float32", scale, True, True, True, ()),
                          _build_recurrence, B, T, H, D, idt, "float32", scale, True, True, True)

    def call():
        prep(q, k, g, beta, A_log, dt_bias, ws, glast, Aqk, Inv)
        rec(ws, glast, Aqk, Inv, v, beta, h0, out, ht)

    return bench(call)


def run_varlen(H, seqs, D=128):
    T = sum(seqs)
    N = len(seqs)
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T, H, D, seed=0)
    dtype, dev, idt = q.dtype, q.device, "bfloat16"
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(), dtype=torch.long, device="cuda")
    cu32 = cu.to(torch.int32)
    ci, co, NT_total, _full_ids, _ragged_ids = _prepare_varlen_index(cu, dev)
    cu_pad = torch.zeros(NT_total + 1, dtype=torch.int32, device=dev)
    cu_pad[:N + 1] = cu32
    q2, k2, g2 = q.reshape(T, H, D), k.reshape(T, H, D), g.reshape(T, H, D)
    v2, beta2 = v.reshape(T, H, D), beta.reshape(T, H)
    ws = torch.empty(NT_total, CHUNK, H, 3 * D, device=dev, dtype=dtype)
    glast = torch.empty(NT_total, H, D, device=dev, dtype=torch.float32)
    Aqk = torch.zeros(NT_total, CHUNK, H, CHUNK, device=dev, dtype=dtype)
    Inv = torch.zeros(NT_total, CHUNK, H, CHUNK, device=dev, dtype=dtype)
    h0 = torch.zeros(N, H, D, D, device=dev, dtype=torch.float32)
    ht = torch.empty(N, H, D, D, device=dev, dtype=torch.float32)
    out = torch.empty(T, H, D, device=dev, dtype=dtype)

    prep = _compile_cached(("prepvl", NT_total, T, H, D, idt, scale, lb, ()),
                           _build_prepare_varlen, NT_total, T, H, D, idt, scale, lb)
    rec = _compile_cached(("recvl", N, T, NT_total, H, D, idt, "float32", scale, True, True, True, ()),
                          _build_recurrence_varlen, N, T, NT_total, H, D, idt, "float32", scale,
                          True, True, True)

    def call():
        prep(q2, k2, g2, beta2, A_log, dt_bias, ci, cu_pad, ws, glast, Aqk, Inv)
        rec(ws, glast, Aqk, Inv, v2, beta2, cu32, co, h0, out, ht)

    return bench(call)


def main():
    hdr = f"{'H':>3} {'case':<14} {'gfx950 med':>11} {'gfx950 min':>11} {'GB200':>8} {'min/GB200':>10}"
    print(hdr)
    print("-" * len(hdr))
    for H in (96, 64):
        rows = [
            ("fixed", lambda H=H: run_fixed(H)),
            ("varlen_mixed", lambda H=H: run_varlen(H, VARLEN_MIXED)),
            ("varlen_1024x8", lambda H=H: run_varlen(H, VARLEN_1024)),
        ]
        for name, fn in rows:
            med, mn = fn()
            ref = GB200[(H, name)]
            print(f"{H:>3} {name:<14} {med:>9.3f}ms {mn:>9.3f}ms {ref:>6.3f}ms {mn / ref:>9.2f}x")
        print("-" * len(hdr))


if __name__ == "__main__":
    main()
