"""Benchmark: vLLM's Triton FLA chunk_kda (AMD path) vs TileLang FlashKDA.

Covers both fixed-length (T=8192) and variable-length (cu_seqlens) cases in one
run: the fixed table compares TL c16 / c64 / c64-WU, the varlen table compares
TL c16 / c64 (the varlen driver has no separate WU path), each vs vLLM Triton.

vLLM's AMD KDA is the flash-linear-attention chunked kernel (chunk_size=64),
exposed as chunk_kda_with_fused_gate(raw_g, beta, A_log, g_bias, ...). Its gate
is softplus-based (b_a=-exp(A_log)) — a different formulation from TileLang's
FlashKDA-v1 lower_bound*sigmoid gate — but both are the same KDA algorithm
family and we compare *latency* on identical shapes.

We stub vllm.model_executor.custom_op (only used by an unrelated norm layer) so
importing the KDA Triton kernels does not drag in the full vLLM runtime.
"""

import sys
import types

# --- stub the heavy CustomOp import that kda.py pulls in for an unused norm ---
_stub = types.ModuleType("vllm.model_executor.custom_op")


class _CustomOp:
    @staticmethod
    def register(name):
        def deco(cls):
            return cls
        return deco


_stub.CustomOp = _CustomOp
sys.modules.setdefault("vllm.model_executor.custom_op", _stub)

import math  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, "/home/work/tilelang/examples/kda_flash")
from reference import make_inputs  # noqa: E402
from flash_kda_fwd import (  # noqa: E402
    flash_kda_fwd, flash_kda_fwd_varlen, _autotune_fwd, _AUTOTUNE_CACHE,
)

from vllm.third_party.flash_linear_attention.ops.kda import (  # noqa: E402
    chunk_kda_with_fused_gate,
)

GB200 = {
    (96, "fixed"): 1.0087, (96, "varlen_mixed"): 0.8597, (96, "varlen_1024x8"): 0.7064,
    (64, "fixed"): 0.9247, (64, "varlen_mixed"): 0.6553, (64, "varlen_1024x8"): 0.4811,
}

VARLEN_MIXED = [1300, 547, 2048, 963, 271, 3063]
VARLEN_1024 = [1024] * 8


def _path_cfg(B, T, H, D, path):
    """Return the per-path (wu / nonwu) optimal c64 config from the autotune
    cache, running the autotuner first if the entry is missing."""
    key = f"B{B}_T{T}_H{H}_D{D}_bfloat16__{path}"
    if key not in _AUTOTUNE_CACHE:
        _autotune_fwd(B, T, H, D, torch.bfloat16, "cuda")
    return _AUTOTUNE_CACHE.get(key, {})


def bench(fn, warmup=30, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        s[i].record(); fn(); e[i].record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in zip(s, e))
    return ts[len(ts) // 2], ts[0]


def run_fixed(H, T=8192, D=128):
    B = 1
    dev = "cuda"
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T, H, D, seed=0)

    # --- TileLang FlashKDA chunk=16 (FlashKDA v1) ---
    h0_tl = torch.zeros(B, H, D, D, device=dev, dtype=torch.float32)

    def tl_call():
        flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                      initial_state=h0_tl, output_final_state=True, chunk_size=16)

    tl16_med, tl16_min = bench(tl_call)

    # Per-path optimal rec_cfg (block_V/threads/num_stages) depends strongly on H
    # (wave-quantization). Pull each path's own best from the autotune cache so
    # BOTH the non-WU and WU numbers reflect that path's optimum, not a fixed
    # default that loses one H.
    nonwu_cfg = _path_cfg(B, T, H, D, "nonwu")
    wu_cfg = _path_cfg(B, T, H, D, "wu")

    # --- TileLang KDA chunk=64 decoupled 4-kernel pipeline (base/A-matrix/
    #     inverse/recurrence); fewer serial recurrence steps + high-parallelism
    #     A-matrix. ---
    def tl64_call():
        flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                      initial_state=h0_tl, output_final_state=True,
                      chunk_size=64, use_split64=True,
                      rec_cfg=dict(nonwu_cfg.get("rec_cfg", {})),
                      amat_cfg=dict(nonwu_cfg.get("amat_cfg", {})))

    tl64_med, tl64_min = bench(tl64_call)

    # --- TileLang KDA chunk=64 distributed-inverse pipeline (recompute_w_u): a
    #     parallel K2w emits u0=INV@(v*beta), w0=INV@(kdec*beta); the serial scan
    #     then runs only 2 loop-carried GEMMs (u=u0-w0@S, S+=kg^T@u); output is
    #     the parallel K2b. Matches Triton's chunk_gated_delta_rule_fwd_h math. ---
    def tl64s_call():
        flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                      initial_state=h0_tl, output_final_state=True,
                      chunk_size=64, use_split64=True, use_wu=True,
                      rec_cfg=dict(wu_cfg.get("rec_cfg", {})),
                      amat_cfg=dict(wu_cfg.get("amat_cfg", {})),
                      out_cfg=dict(wu_cfg.get("out_cfg", {"block_V": 32})),
                      wu_cfg=dict(wu_cfg.get("wu_cfg", {})))

    tl64s_med, tl64s_min = bench(tl64s_call)

    # --- vLLM Triton FLA chunk_kda (fused gate) ---
    # vLLM expects [B, T, H, D]; gate as raw_g; initial_state [B, H, D, D].
    h0_vllm = torch.zeros(B, H, D, D, device=dev, dtype=torch.float32)

    def vllm_call():
        chunk_kda_with_fused_gate(
            q=q, k=k, v=v, raw_g=g, beta=beta, A_log=A_log, g_bias=dt_bias,
            scale=scale, initial_state=h0_vllm, output_final_state=True,
            use_qk_l2norm_in_kernel=True)

    vllm_med, vllm_min = bench(vllm_call)
    return tl16_min, tl64_min, tl64s_min, vllm_min


def run_varlen(H, seqs, D=128):
    dev = "cuda"
    T = sum(seqs)
    N = len(seqs)
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T, H, D, seed=0)
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(),
                      dtype=torch.long, device=dev)

    # --- TileLang FlashKDA chunk=16 varlen (monolithic; explicitly not WU) ---
    h0_tl = torch.zeros(N, H, D, D, device=dev, dtype=torch.float32)

    def tl_call():
        flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                             initial_state=h0_tl, output_final_state=True,
                             chunk_size=16, use_wu=False)

    tl16_med, tl16_min = bench(tl_call)

    # --- TileLang KDA chunk=64 decoupled (fused recurrence, not WU) ---
    def tl64_call():
        flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                             initial_state=h0_tl, output_final_state=True,
                             chunk_size=64, use_split64=True, use_wu=False)

    tl64_med, tl64_min = bench(tl64_call)

    # --- TileLang KDA chunk=64 weight-update (WU) pipeline, autotuned ---
    def tl64wu_call():
        flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                             initial_state=h0_tl, output_final_state=True,
                             autotune=True)

    tl64wu_med, tl64wu_min = bench(tl64wu_call)

    # --- vLLM Triton FLA chunk_kda (fused gate), varlen via cu_seqlens ---
    h0_vllm = torch.zeros(N, H, D, D, device=dev, dtype=torch.float32)
    cu32 = cu.to(torch.int32)

    def vllm_call():
        chunk_kda_with_fused_gate(
            q=q, k=k, v=v, raw_g=g, beta=beta, A_log=A_log, g_bias=dt_bias,
            scale=scale, initial_state=h0_vllm, output_final_state=True,
            cu_seqlens=cu32, use_qk_l2norm_in_kernel=True)

    vllm_med, vllm_min = bench(vllm_call)
    return tl16_min, tl64_min, tl64wu_min, vllm_min


def main():
    # --- fixed-length (T=8192): TL c16 / c64 / c64 WU vs vLLM Triton ---
    hdr = (f"{'H':>3} {'case':<14} {'TL c16':>9} {'TL c64':>9} {'TL c64 WU':>11} "
           f"{'vLLM c64':>9} {'GB200':>8} {'best/vLLM':>10}")
    print(hdr)
    print("-" * len(hdr))
    for H in (96, 64):
        tl16, tl64, tl64s, vllm = run_fixed(H)
        ref = GB200[(H, "fixed")]
        best = min(tl64, tl64s)
        print(f"{H:>3} {'fixed':<14} {tl16:>7.3f}ms {tl64:>7.3f}ms {tl64s:>9.3f}ms "
              f"{vllm:>7.3f}ms {ref:>6.3f}ms {best / vllm:>9.2f}x")
    print("-" * len(hdr))

    # --- variable-length (cu_seqlens): TL c16 / c64 / c64 WU vs vLLM Triton ---
    hdr2 = (f"{'H':>3} {'case':<14} {'TL c16':>9} {'TL c64':>9} {'TL c64 WU':>11} "
            f"{'vLLM c64':>9} {'GB200':>8} {'best/vLLM':>10}")
    print("\n" + hdr2)
    print("-" * len(hdr2))
    for H in (96, 64):
        for name, seqs in (("varlen_mixed", VARLEN_MIXED),
                           ("varlen_1024x8", VARLEN_1024)):
            tl16, tl64, tl64wu, vllm = run_varlen(H, seqs)
            ref = GB200[(H, name)]
            best = min(tl64, tl64wu)
            print(f"{H:>3} {name:<14} {tl16:>7.3f}ms {tl64:>7.3f}ms {tl64wu:>9.3f}ms "
                  f"{vllm:>7.3f}ms {ref:>6.3f}ms {best / vllm:>9.2f}x")
        print("-" * len(hdr2))


if __name__ == "__main__":
    main()
