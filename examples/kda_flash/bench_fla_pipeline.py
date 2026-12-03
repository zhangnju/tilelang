"""Benchmark the TileLang FLA-style 5-stage chunk=64 KDA forward vs vLLM Triton.

This wires the existing per-stage TileLang kernels in examples/kda/ (which mirror
the flash-linear-attention chunk=64 / sub_chunk=16 pipeline that vLLM's AMD KDA
also uses) into one end-to-end forward, then times it against vLLM's
chunk_kda_with_fused_gate on identical shapes.

Rationale: the monolithic chunk=64 K1 in flash_kda_fwd.py is 64-thread-bound
(one 64x64 A-matrix + inverse per block). vLLM/FLA instead decouple the intra
(16x16 solve, highly parallel) from the chunk=64 recurrence. This harness tests
whether the TileLang FLA pipeline beats the Triton one.

Run: PYTHONPATH=/home/vllm python bench_fla_pipeline.py
"""

import sys
import types

# stub vLLM CustomOp so importing its KDA Triton kernels stays lightweight
_stub = types.ModuleType("vllm.model_executor.custom_op")


class _CustomOp:
    @staticmethod
    def register(name):
        return lambda cls: cls


_stub.CustomOp = _CustomOp
sys.modules.setdefault("vllm.model_executor.custom_op", _stub)

import math  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, "/home/work/tilelang/examples/kda")
sys.path.insert(0, "/home/work/tilelang/examples/kda_flash")

from chunk_intra_token_parallel import tilelang_chunk_kda_fwd_intra_token_parallel  # noqa: E402
from chunk_inter_solve_fused import tilelang_chunk_kda_fwd_inter_fused  # noqa: E402
from wy_fast import tilelang_recompute_w_u_fwd  # noqa: E402
from chunk_delta_h_fwd import tilelang_chunk_gated_delta_rule_fwd_h  # noqa: E402
from chunk_o import tilelang_chunk_fwd_o  # noqa: E402
from FLA_KDA.cumsum import chunk_local_cumsum  # noqa: E402

from vllm.third_party.flash_linear_attention.ops.kda import (  # noqa: E402
    chunk_kda_with_fused_gate,
)

GB200 = {96: 1.0087, 64: 0.9247}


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


def build_pipeline(B, S, H, DK, DV, CS=64, SCS=16):
    idt, odt, adt, gdt, sdt = "bfloat16", "bfloat16", "float32", "float32", "float32"
    scale = DK ** -0.5
    k_intra = tilelang_chunk_kda_fwd_intra_token_parallel(
        B, S, H, DK, idt, odt, adt, gdt, CS, SCS)
    k_solve = tilelang_chunk_kda_fwd_inter_fused(
        B, S, H, DK, idt, odt, adt, gdt, CS, SCS, scale)
    k_wu = tilelang_recompute_w_u_fwd(
        B, S, H, DK, DV, idt, odt, gdt, adt, CS, True, True)
    k_h = tilelang_chunk_gated_delta_rule_fwd_h(
        B, S, H, DK, DV, idt, odt, adt, gdt, sdt, CS, True, True, True, True)
    k_o = tilelang_chunk_fwd_o(
        B, S, H, DK, DV, idt, odt, adt, gdt, CS, scale)
    return k_intra, k_solve, k_wu, k_h, k_o


def run(H, S=8192, DK=128, DV=128, CS=64, SCS=16):
    B = 1
    dev = "cuda"
    torch.manual_seed(0)
    q = F.normalize(torch.randn(B, S, H, DK, device=dev), dim=-1).bfloat16()
    k = F.normalize(torch.randn(B, S, H, DK, device=dev), dim=-1).bfloat16()
    v = torch.randn(B, S, H, DV, device=dev, dtype=torch.bfloat16)
    beta = torch.randn(B, S, H, device=dev, dtype=torch.bfloat16)
    raw_g = torch.randn(B, S, H, DK, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(H, device=dev, dtype=torch.float32)
    g_bias = torch.rand(H, DK, device=dev, dtype=torch.float32)
    h0 = torch.zeros(B, H, DK, DV, device=dev, dtype=torch.bfloat16)
    scale = DK ** -0.5

    # gate for the TileLang FLA pipeline: chunk-local cumsum of logsigmoid, *log2(e)
    gk = chunk_local_cumsum(F.logsigmoid(raw_g.float()), CS).contiguous()

    k_intra, k_solve, k_wu, k_h, k_o = build_pipeline(B, S, H, DK, DV, CS, SCS)

    def tl_pipeline():
        Aqk, Akk_diag = k_intra(q, k, gk, beta)
        Aqk2, A = k_solve(q, k, gk, beta, Akk_diag)
        W, U, QG, KG = k_wu(k, v, beta, gk, A)
        h, final_state, V_new = k_h(KG, W, U, gk, h0)
        O = k_o(q, V_new, gk, Aqk2, h)
        return O

    tl_med, tl_min = bench(tl_pipeline)

    # vLLM Triton (fused gate, chunk=64)
    h0v = torch.zeros(B, H, DK, DV, device=dev, dtype=torch.float32)

    def vllm_call():
        chunk_kda_with_fused_gate(
            q=q, k=k, v=v, raw_g=raw_g, beta=beta, A_log=A_log, g_bias=g_bias,
            scale=scale, initial_state=h0v, output_final_state=True,
            use_qk_l2norm_in_kernel=True)

    v_med, v_min = bench(vllm_call)
    return tl_min, v_min


def main():
    hdr = f"{'H':>3} {'TL FLA-pipe':>12} {'vLLM Triton':>12} {'GB200':>8} {'TL/vLLM':>8}"
    print(hdr)
    print("-" * len(hdr))
    for H in (96, 64):
        tl, vl = run(H)
        print(f"{H:>3} {tl:>10.3f}ms {vl:>10.3f}ms {GB200[H]:>6.3f}ms {tl / vl:>7.2f}x")


if __name__ == "__main__":
    main()
