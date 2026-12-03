"""Self-contained PyTorch reference for FlashKDA v1 (forward / prefill).

This mirrors the math of Moonshot AI's official ``tests/torch_ref.py``
(https://github.com/MoonshotAI/FlashKDA) but computes everything in fp64 so it
can serve as an accuracy *gold* for the TileLang port, with no dependency on FLA,
Triton, cuBLAS or the custom CUDA sigmoid extension.

Kimi Delta Attention, chunked with ``CHUNK = 16`` and ``K == V == D``:

    q, k        = l2norm(q), l2norm(k)                          # eps 1e-6
    g           = lower_bound*log2(e) * sigmoid(exp(A_log) * (g_raw + dt_bias))
    gc          = cumsum(g over the chunk rows)
    q_decayed   = q * 2**gc * scale
    k_decayed   = k * 2**gc
    k_inv       = k * 2**(-gc)
    k_restored  = k_inv * 2**gc[-1]
    L           = tril(k_decayed @ k_inv^T, -1) * sigmoid(beta)[:, None]
    Mqk         = tril(q_decayed @ k_inv^T)
    INV         = (I - L)^{-1}

    v_new  = (v - k_decayed @ S^T) * sigmoid(beta)[:, None]
    U      = INV @ v_new
    o      = q_decayed @ S^T + Mqk @ U
    S_new  = (k_restored^T @ U + S^T * 2**gc[-1])^T             # state is V-first [Dv, Dk]

The state layout matches the official kernel: ``[N, H, Dv, Dk]`` (``state_v_first``).
"""

from __future__ import annotations

import math

import torch

LOG2E = 1.4426950408889634
CHUNK = 16


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # x: [..., D] fp64
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def kda_chunk_ref(
    q: torch.Tensor,          # [B, T, H, D] (any float dtype)
    k: torch.Tensor,          # [B, T, H, D]
    v: torch.Tensor,          # [B, T, H, D]
    g: torch.Tensor,          # [B, T, H, D] raw gate (pre-activation)
    beta: torch.Tensor,       # [B, T, H] pre-sigmoid logits
    scale: float,
    A_log: torch.Tensor | None,   # [H] fp32
    dt_bias: torch.Tensor | None, # [H, D] fp32
    lower_bound: float,
    initial_state: torch.Tensor | None = None,   # [N, H, Dv, Dk]
    output_final_state: bool = False,
    state_v_first: bool = True,
    cu_seqlens: torch.Tensor | None = None,       # [N+1] int
):
    """Returns (out, final_state).

    out: [B, T, H, D] fp64. final_state: [N, H, Dv, Dk] fp64 or None.
    All math is done in fp64. Cast the result to compare against a bf16 kernel.
    """
    assert q.dim() == 4, f"expected [B,T,H,D], got {q.shape}"
    B = q.shape[0]
    dev = q.device

    qf = q.reshape(-1, *q.shape[2:]).double()
    kf = k.reshape(-1, *k.shape[2:]).double()
    vf = v.reshape(-1, *v.shape[2:]).double()
    gf = g.reshape(-1, *g.shape[2:]).double()
    betaf = beta.reshape(-1, *beta.shape[2:]).double()
    TB, H, D = qf.shape

    if cu_seqlens is None:
        T_seq = TB // B
        cu_seqlens = torch.arange(0, B * T_seq + 1, T_seq, dtype=torch.long, device=dev)
    else:
        assert B == 1, "B must be 1 when cu_seqlens is provided"
        cu_seqlens = cu_seqlens.to(dev)
    N = len(cu_seqlens) - 1

    qf = _l2norm(qf)
    kf = _l2norm(kf)

    if A_log is not None:
        assert dt_bias is not None
        gf = gf + dt_bias.double().unsqueeze(0)                       # [TB, H, D]
        a_log_exp = torch.exp2(A_log.double() * LOG2E).view(1, H, 1)  # [1,H,1]
        gf = (lower_bound * LOG2E) * torch.sigmoid(a_log_exp * gf)

    out = torch.zeros(TB, H, D, dtype=torch.float64, device=dev)

    if initial_state is not None:
        S = initial_state.double().clone()          # [N, H, Dv, Dk]
        if not state_v_first:
            S = S.transpose(-1, -2).contiguous()    # incoming [N,H,Dk,Dv] -> V-first
    else:
        S = torch.zeros(N, H, D, D, dtype=torch.float64, device=dev)

    eye = torch.eye(CHUNK, dtype=torch.float64, device=dev).unsqueeze(0).expand(H, -1, -1)

    for n in range(N):
        bos = int(cu_seqlens[n].item())
        eos = int(cu_seqlens[n + 1].item())
        seq_len = eos - bos
        n_chunks = (seq_len + CHUNK - 1) // CHUNK
        S_h = S[n]                                    # [H, Dv, Dk]

        for c in range(n_chunks):
            t0 = bos + c * CHUNK
            L_act = min(CHUNK, eos - t0)

            # gather chunk, pad to CHUNK with zeros -> [H, CHUNK, D]
            q_c = torch.zeros(H, CHUNK, D, dtype=torch.float64, device=dev)
            k_c = torch.zeros(H, CHUNK, D, dtype=torch.float64, device=dev)
            v_c = torch.zeros(H, CHUNK, D, dtype=torch.float64, device=dev)
            g_c = torch.zeros(H, CHUNK, D, dtype=torch.float64, device=dev)
            b_c = torch.zeros(H, CHUNK, dtype=torch.float64, device=dev)

            q_c[:, :L_act] = qf[t0:t0 + L_act].transpose(0, 1)
            k_c[:, :L_act] = kf[t0:t0 + L_act].transpose(0, 1)
            v_c[:, :L_act] = vf[t0:t0 + L_act].transpose(0, 1)
            g_c[:, :L_act] = gf[t0:t0 + L_act].transpose(0, 1)
            b_c[:, :L_act] = betaf[t0:t0 + L_act].transpose(0, 1)

            gc = g_c.cumsum(dim=1)                    # [H, CHUNK, D]
            g_total = gc[:, -1:]                      # [H, 1, D]
            exp_gc = torch.exp2(gc)
            k_dec = k_c * exp_gc
            q_dec = q_c * exp_gc * scale
            k_inv = k_c * torch.exp2(-gc)
            k_res = k_inv * torch.exp2(g_total)

            beta_s = torch.sigmoid(b_c).unsqueeze(-1)          # [H, CHUNK, 1]

            L = torch.matmul(k_dec, k_inv.transpose(-1, -2))   # [H, C, C]
            L = torch.tril(L, diagonal=-1) * beta_s
            Mqk = torch.tril(torch.matmul(q_dec, k_inv.transpose(-1, -2)))

            # Neumann series INV = I-L; INV += INV@L^2; ... computes (I+L)^{-1}
            # (exact since L is strictly-lower / nilpotent). Match it here.
            INV = torch.linalg.solve_triangular(
                eye + L, eye, upper=False, unitriangular=True
            )                                                   # (I+L)^{-1}, exact

            St = S_h.transpose(-1, -2)                          # [H, Dk, Dv]
            v_new = (v_c - torch.matmul(k_dec, St)) * beta_s    # [H, C, Dv]
            U = torch.matmul(INV, v_new)                        # [H, C, Dv]
            o = torch.matmul(q_dec, St) + torch.matmul(Mqk, U)  # [H, C, Dv]

            delta_s = torch.matmul(k_res.transpose(-1, -2), U)  # [H, Dk, Dv]
            g_tot_col = torch.exp2(g_total).transpose(-1, -2)   # [H, Dk, 1]
            S_new_t = delta_s + St * g_tot_col                  # [H, Dk, Dv]
            S_h = S_new_t.transpose(-1, -2).contiguous()        # [H, Dv, Dk]

            out[t0:t0 + L_act] = o[:, :L_act].transpose(0, 1)

        S[n] = S_h

    out = out.reshape(B, -1, H, D)
    final_state = None
    if output_final_state:
        final_state = S if state_v_first else S.transpose(-1, -2).contiguous()
    return out, final_state


def make_inputs(B, T, H, D, device="cuda", dtype=torch.bfloat16, seed=0):
    """Official-benchmark-style inputs."""
    g_ = torch.Generator(device=device).manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device, generator=g_), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, D, device=device, generator=g_), dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, device=device, dtype=dtype, generator=g_)
    g = torch.randn(B, T, H, D, device=device, dtype=dtype, generator=g_)
    beta = torch.randn(B, T, H, device=device, dtype=dtype, generator=g_)
    A_log = torch.rand(H, device=device, dtype=torch.float32, generator=g_)
    dt_bias = torch.rand(H, D, device=device, dtype=torch.float32, generator=g_)
    scale = 1.0 / math.sqrt(D)
    lower_bound = -5.0
    return q, k, v, g, beta, A_log, dt_bias, scale, lower_bound


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, H, D = 1, 64, 2, 128
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T, H, D)
    h0 = torch.randn(B, H, D, D, device="cuda", dtype=torch.float32)
    out, ht = kda_chunk_ref(
        q, k, v, g, beta, scale, A_log, dt_bias, lb,
        initial_state=h0, output_final_state=True, state_v_first=True,
    )
    print("out", out.shape, out.dtype, "final_state", ht.shape)
    print("out mean/std:", out.float().mean().item(), out.float().std().item())
