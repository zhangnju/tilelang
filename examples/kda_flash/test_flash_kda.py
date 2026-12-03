"""Correctness tests for the TileLang FlashKDA forward vs the fp64 reference.

Gold = ``reference.kda_chunk_ref`` (pure-PyTorch, fp64). Threshold mirrors the
official ``test_fwd_vs_fla`` bar: err-ratio (1 - cosine-style similarity) <= ~0.005.
Run: ``python test_flash_kda.py`` or ``pytest test_flash_kda.py``.
"""

import itertools

import pytest
import torch

from reference import kda_chunk_ref, make_inputs
from flash_kda_fwd import flash_kda_fwd, flash_kda_fwd_varlen

EPS = 5e-3


def _err(a, b):
    a, b = a.double(), b.double()
    denom = (a * a + b * b).sum()
    if denom == 0:
        return 0.0
    return (1.0 - 2 * (a * b).sum() / denom).item()


def _state_tensor(N, H, D, dtype, device):
    return (torch.randn(N, H, D, D, device=device, dtype=torch.float32) * 0.1).to(dtype)


@pytest.mark.parametrize(
    "B,T,H,state",
    list(itertools.product([1, 2], [64, 255], [1, 4], ["none", "bf16", "fp32"])),
)
def test_fixed(B, T, H, state):
    torch.manual_seed(B * 131 + T + H)
    D = 128
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T, H, D, seed=B * 7 + T + H)
    h0 = None
    if state != "none":
        h0 = _state_tensor(B, H, D, torch.bfloat16 if state == "bf16" else torch.float32, q.device)
    out, ht = flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                            initial_state=h0, output_final_state=True)
    ro, rh = kda_chunk_ref(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                           initial_state=h0, output_final_state=True)
    assert _err(out, ro) <= EPS, f"out err {_err(out, ro):.2e}"
    assert _err(ht, rh) <= EPS, f"state err {_err(ht, rh):.2e}"


@pytest.mark.parametrize("seqs", [[1300, 547, 2048, 963, 271, 3063], [1024] * 8, [7, 100, 255]])
@pytest.mark.parametrize("state", ["none", "fp32"])
def test_varlen(seqs, state):
    T_total = sum(seqs)
    H, D = 4, 128
    N = len(seqs)
    torch.manual_seed(T_total)
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(), dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T_total, H, D, seed=T_total % 1000)
    h0 = _state_tensor(N, H, D, torch.float32, q.device) if state == "fp32" else None
    out, ht = flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                                   initial_state=h0, output_final_state=True)
    ro, rh = kda_chunk_ref(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                           initial_state=h0, output_final_state=True, cu_seqlens=cu)
    assert _err(out, ro) <= EPS, f"out err {_err(out, ro):.2e}"
    assert _err(ht, rh) <= EPS, f"state err {_err(ht, rh):.2e}"


if __name__ == "__main__":
    n_ok = 0
    for B, T, H, state in itertools.product([1, 2], [64, 255], [1, 4], ["none", "bf16", "fp32"]):
        test_fixed(B, T, H, state)
        n_ok += 1
        print(f"[fixed]  B{B} T{T} H{H} state={state:4s} OK")
    for seqs in [[1300, 547, 2048, 963, 271, 3063], [1024] * 8, [7, 100, 255]]:
        for state in ["none", "fp32"]:
            test_varlen(seqs, state)
            n_ok += 1
            print(f"[varlen] {str(seqs)[:28]:28s} state={state:4s} OK")
    print(f"\nAll {n_ok} cases passed (err-ratio <= {EPS}).")
