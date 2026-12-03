"""Per-kernel breakdown of the varlen mixed case.

Wraps every compiled kernel callable so each launch is timed by tag
(base_full / base_rag / amat / inv / wu / scan / output). Reports the
median per-launch time and the summed share, to attribute the ~20%
fixed->varlen self-overhead to ragged-base vs scan-imbalance.
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flash_kda_fwd as F
from flash_kda_fwd import flash_kda_fwd_varlen, _autotune_fwd_varlen
from reference import make_inputs

VARLEN_MIXED = [1300, 547, 2048, 963, 271, 3063]
VARLEN_1024 = [1024] * 8

# --- monkeypatch _compile_cached to wrap each returned kernel with a timer ---
_orig_compile = F._compile_cached
_TIMINGS = {}          # tag -> list of ms
_ENABLED = {"on": False}

def _tag_of(key):
    # key[0] is the string tag we pass in flash_kda_fwd_varlen
    return key[0] if isinstance(key, tuple) else str(key)

def _wrap(tag, fn):
    def timed(*args, **kwargs):
        if not _ENABLED["on"]:
            return fn(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        r = fn(*args, **kwargs)
        end.record()
        end.synchronize()
        _TIMINGS.setdefault(tag, []).append(start.elapsed_time(end))
        return r
    return timed

def _patched_compile(key, builder, *a, **kw):
    kern = _orig_compile(key, builder, *a, **kw)
    tag = _tag_of(key)
    # wrap once per unique kernel object
    if not getattr(kern, "_prof_wrapped", False):
        wrapped = _wrap(tag, kern)
        wrapped._prof_wrapped = True
        return wrapped
    return kern

F._compile_cached = _patched_compile


def run(H, seqs, label):
    dev = "cuda"
    T = sum(seqs)
    N = len(seqs)
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T, H, D=128, seed=0)
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(),
                      dtype=torch.long, device=dev)
    h0 = torch.zeros(N, H, 128, 128, device=dev, dtype=torch.float32)

    # autotune first (picks WU config), NOT timed per-kernel
    seqlist = (cu[1:] - cu[:-1]).tolist()
    _autotune_fwd_varlen(seqlist, H, 128, torch.bfloat16, dev)

    def call():
        flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                             initial_state=h0, output_final_state=True,
                             autotune=True)

    # warmup (untimed)
    for _ in range(30):
        call()
    torch.cuda.synchronize()

    # timed
    _TIMINGS.clear()
    _ENABLED["on"] = True
    ITERS = 100
    e2e_start = torch.cuda.Event(enable_timing=True)
    e2e_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e2e_start.record()
    for _ in range(ITERS):
        call()
    e2e_end.record()
    torch.cuda.synchronize()
    _ENABLED["on"] = False
    e2e_ms = e2e_start.elapsed_time(e2e_end) / ITERS

    # aggregate: median per-launch, and per-iter summed (some tags launch >1x/iter)
    import statistics as st
    print(f"\n=== H{H} {label}  seqs={seqs} ===")
    print(f"e2e (wall, includes gaps): {e2e_ms:.4f} ms/iter")
    chunks = [(s + 63) // 64 for s in seqs]
    print(f"chunk-lengths per seq: {chunks}  (max={max(chunks)}, sum={sum(chunks)})")
    print(f"{'tag':<18}{'launches/iter':>14}{'med/launch(ms)':>16}{'sum/iter(ms)':>14}{'%e2e':>8}")
    rows = []
    total = 0.0
    for tag, times in _TIMINGS.items():
        n_per_iter = len(times) / ITERS
        med = st.median(times)
        sum_iter = sum(times) / ITERS
        total += sum_iter
        rows.append((tag, n_per_iter, med, sum_iter))
    for tag, npi, med, sumi in sorted(rows, key=lambda r: -r[3]):
        print(f"{tag:<18}{npi:>14.1f}{med:>16.4f}{sumi:>14.4f}{100*sumi/e2e_ms:>7.1f}%")
    print(f"{'SUM kernels':<18}{'':>14}{'':>16}{total:>14.4f}{100*total/e2e_ms:>7.1f}%")
    print(f"{'gap (launch/idle)':<18}{'':>14}{'':>16}{e2e_ms-total:>14.4f}{100*(e2e_ms-total)/e2e_ms:>7.1f}%")


if __name__ == "__main__":
    for H in (96, 64):
        run(H, VARLEN_MIXED, "mixed")
        run(H, VARLEN_1024, "1024x8")
