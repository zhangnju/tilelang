"""Per-kernel fixed-vs-varlen breakdown at EQUAL token count (8192).

Both drivers run the same 6-stage WU pipeline (base / amat / inv / wu / scan /
output). This times every kernel launch by tag for:
  - fixed:   T=8192 single sequence   (flash_kda_fwd, WU path)
  - varlen mixed:  [1300,547,2048,963,271,3063]  (sum 8192)
  - varlen 1024x8: [1024]*8                        (sum 8192)
so we can attribute the fixed->varlen slowdown to specific kernels and see
whether it is data-movement (base/amat/wu/output, parallel) or serial-chain
(scan) that the varlen packing hurts.
"""
import os, sys
import torch
import statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flash_kda_fwd as F
from flash_kda_fwd import (flash_kda_fwd, flash_kda_fwd_varlen,
                           _autotune_fwd, _autotune_fwd_varlen)
from reference import make_inputs

MIXED = [1300, 547, 2048, 963, 271, 3063]
U1024 = [1024] * 8

# canonicalize per-tag: strip the full/rag suffix so base is one row
def _canon(tag):
    if tag.startswith("base64vl"):
        return "base"
    m = {"base64": "base", "amat64row": "amat", "amat64rowvl": "amat",
         "inv64": "inv", "inv64vl": "inv", "wu": "wu", "wuvl": "wu",
         "scanwu_async": "scan", "scanwuasyncvl": "scan",
         "scanwu_reg": "scan", "scanwuregvl": "scan",
         "outk": "output", "outkvl": "output"}
    return m.get(tag, tag)

_orig = F._compile_cached
_T = {}
_ON = {"v": False}

def _wrap(tag, fn):
    def timed(*a, **kw):
        if not _ON["v"]:
            return fn(*a, **kw)
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); r = fn(*a, **kw); e.record(); e.synchronize()
        _T.setdefault(_canon(tag), []).append(s.elapsed_time(e))
        return r
    return timed

def _patched(key, builder, *a, **kw):
    k = _orig(key, builder, *a, **kw)
    if not getattr(k, "_pw", False):
        w = _wrap(key[0] if isinstance(key, tuple) else str(key), k)
        w._pw = True
        return w
    return k
F._compile_cached = _patched

ITERS = 100

def _measure(call):
    for _ in range(30): call()
    torch.cuda.synchronize()
    _T.clear(); _ON["v"] = True
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(ITERS): call()
    e.record(); torch.cuda.synchronize(); _ON["v"] = False
    e2e = s.elapsed_time(e) / ITERS
    agg = {tag: sum(t)/ITERS for tag, t in _T.items()}
    return e2e, agg

def run_fixed(H):
    dev = "cuda"; T = 8192
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T, H, 128, seed=0)
    h0 = torch.zeros(1, H, 128, 128, device=dev, dtype=torch.float32)
    best = _autotune_fwd(1, T, H, 128, torch.bfloat16, dev)
    nonwu = best  # autotune returns overall best; force WU path explicitly
    cfg = _autotune_fwd(1, T, H, 128, torch.bfloat16, dev)
    def call():
        flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                      initial_state=h0, output_final_state=True, autotune=True)
    return _measure(call)

def run_varlen(H, seqs):
    dev = "cuda"; T = sum(seqs); N = len(seqs)
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T, H, 128, seed=0)
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(), dtype=torch.long, device=dev)
    h0 = torch.zeros(N, H, 128, 128, device=dev, dtype=torch.float32)
    _autotune_fwd_varlen((cu[1:]-cu[:-1]).tolist(), H, 128, torch.bfloat16, dev)
    def call():
        flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                             initial_state=h0, output_final_state=True, autotune=True)
    return _measure(call)

ORDER = ["base", "amat", "inv", "wu", "scan", "output"]

def report(H):
    fx_e2e, fx = run_fixed(H)
    mx_e2e, mx = run_varlen(H, MIXED)
    ux_e2e, ux = run_varlen(H, U1024)
    print(f"\n================= H{H}  (all 8192 tokens) =================")
    print(f"{'kernel':<10}{'fixed':>10}{'vl_1024x8':>12}{'vl_mixed':>11}"
          f"{'mix/fix':>10}{'u/fix':>9}")
    for tag in ORDER:
        f, u, m = fx.get(tag,0), ux.get(tag,0), mx.get(tag,0)
        rmf = m/f if f else 0
        ruf = u/f if f else 0
        print(f"{tag:<10}{f:>9.4f}{u:>12.4f}{m:>11.4f}{rmf:>9.2f}x{ruf:>8.2f}x")
    fs, us, ms = sum(fx.values()), sum(ux.values()), sum(mx.values())
    print(f"{'SUM krn':<10}{fs:>9.4f}{us:>12.4f}{ms:>11.4f}{ms/fs:>9.2f}x{us/fs:>8.2f}x")
    print(f"{'e2e wall':<10}{fx_e2e:>9.4f}{ux_e2e:>12.4f}{mx_e2e:>11.4f}"
          f"{mx_e2e/fx_e2e:>9.2f}x{ux_e2e/fx_e2e:>8.2f}x")

if __name__ == "__main__":
    for H in (96, 64):
        report(H)
