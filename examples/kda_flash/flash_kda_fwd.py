"""FlashKDA v1 forward (prefill) in TileLang, tuned for AMD MI355 / gfx950.

Two-kernel design, matching Moonshot AI's FlashKDA
(https://github.com/MoonshotAI/FlashKDA) and its v1 deep-dive:

* **K1 `_kda_fwd_prepare`** (token-parallel, one block per (chunk, head)):
  L2-normalize q/k, activate+cumsum the gate, build the decayed tiles,
  form ``Aqk = tril(q_decayed @ k_inv^T)`` (Mqk) and
  ``L = tril(k_decayed @ k_inv^T, -1) * sigmoid(beta)``, then compute the
  16x16 inverse ``(I + L)^{-1}`` via the exact 3-term Neumann series
  (``INV = I-L; INV += INV@L^2; INV += INV@L^4; INV += INV@L^8``).
  Writes a packed workspace (w=k_decayed, qg=q_decayed, kg=k_restored),
  the per-chunk last-row cumulative gate ``g_last``, ``Aqk`` and ``INV``.

* **K2 `_kda_fwd_recurrence`** (head-parallel, one block per (seq, head),
  sequential over chunks):
  ``v_new = INV @ ((v - k_decayed @ S^T) * beta)``,
  ``o = q_decayed @ S^T + Aqk @ v_new``,
  ``S = S * 2^g_last + k_restored^T @ v_new``.

Differences vs the SM90 CUDA original, forced/enabled by CDNA4:

* No TMA / warp-specialization — plain ``T.copy`` + ``T.Pipelined``.
* CDNA4 has no fp16-accumulate MFMA, so the Neumann inverse accumulates in
  fp32 (more accurate than the original fp16-accumulate cuBLAS path; still
  well within the ~0.005 err-ratio bar).
* State kept fp32 on-chip, cast to bf16 only for the GEMMs that read it.

Fixed FlashKDA constraints: ``CHUNK = 16``, ``K == V == D == 128``.
"""

import json
import math
import os

import torch

import tilelang
import tilelang.language as T

RCP_LN2 = 1.4426950216
CHUNK = 16

# Compiled-kernel cache so repeated calls (benchmark / tests) don't recompile.
_KERNEL_CACHE = {}


def _compile_cached(key, builder, *build_args, **build_kwargs):
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = tilelang.compile(
            builder(*build_args, **build_kwargs),
            out_idx=[], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
    return _KERNEL_CACHE[key]


# =============================================================================
# Kernel 1 (chunk=64): sub-chunked prepare
#
# At chunk=64 the intra-chunk cumulative gate reaches ~-400, so exp2(-cumsum)
# = 2^400 overflows fp32. Only the A-matrix build (L, Aqk = decay(i) * decay(j)^-1)
# hits this; the recurrence workspace tiles (w=exp2(gc), qg, kg=exp2(g_last-gc))
# all have exponents <= 0 and are safe at 64. So we build w/qg/kg over the full
# 64 rows, but build the 64x64 A-matrix and its inverse from 4x4 sub-blocks of
# 16, decaying each sub-block relative to its own start (exponent stays within a
# 16-row span, ~2^113, safe). Math mirrors examples/kda/chunk_inter_solve_fused.py.
# =============================================================================
def _build_prepare_c64(B, T_len, H, D, input_dtype, gate_dtype, scale, lower_bound,
                       threads=64, chunk_size=64):
    BT = chunk_size
    BC = 16
    NS = BT // BC  # sub-chunks
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    inv_dtype = "float16"

    q_shape = (B, T_len, H, D)
    beta_shape = (B, T_len, H)
    ws_shape = (B, NT * BT, H, 3 * D)
    glast_shape = (B, NT, H, D)
    Aqk_shape = (B, NT * BT, H, BT)
    Inv_shape = (B, NT * BT, H, BT)

    @T.prim_func
    def kernel(
        Q: T.Tensor(q_shape, input_dtype),
        K: T.Tensor(q_shape, input_dtype),
        G: T.Tensor(q_shape, input_dtype),
        Beta: T.Tensor(beta_shape, input_dtype),
        A_log: T.Tensor((H,), "float32"),
        dt_bias: T.Tensor((H, D), "float32"),
        WS: T.Tensor(ws_shape, input_dtype),
        Glast: T.Tensor(glast_shape, "float32"),
        Aqk: T.Tensor(Aqk_shape, input_dtype),
        Inv: T.Tensor(Inv_shape, input_dtype),
    ):
        with T.Kernel(NT, B * H, threads=threads) as (i_t, i_bh):
            bb, bh = i_bh // H, i_bh % H
            t0 = i_t * BT

            q_s = T.alloc_shared((BT, D), input_dtype)
            k_s = T.alloc_shared((BT, D), input_dtype)
            g_s = T.alloc_shared((BT, D), gate_dtype)
            gc_s = T.alloc_shared((BT, D), gate_dtype)      # chunk-local cumsum (fp32, safe)
            beta_s = T.alloc_shared((BT,), acc)
            dtb_s = T.alloc_shared((D,), "float32")
            gn_s = T.alloc_shared((NS, D), gate_dtype)      # per-sub-block start gate

            qf = T.alloc_fragment((BT, D), acc)
            kf = T.alloc_fragment((BT, D), acc)
            nrm = T.alloc_fragment((BT,), acc)
            sq = T.alloc_fragment((BT, D), acc)

            # sub-block-relative decayed tiles for the A-matrix GEMMs (bounded exp2)
            q_rel_s = T.alloc_shared((BC, D), input_dtype)    # q*exp2(gc - gn[si])
            k_rel_s = T.alloc_shared((BC, D), input_dtype)    # k*exp2(gc - gn[si])
            k_relT_s = T.alloc_shared((BC, D), input_dtype)   # k*exp2(gn[si]-gc), src-relative

            L_sh = T.alloc_shared((BT, BT), acc)      # assembled 64x64 L (strictly-lower)
            Mqk_sh = T.alloc_shared((BT, BT), acc)    # assembled 64x64 Aqk (lower incl diag)
            blk_f = T.alloc_fragment((BC, BC), acc)

            # ---- load 64 rows (mask past T_len) ----
            for i, j in T.Parallel(BT, D):
                valid = t0 + i < T_len
                q_s[i, j] = T.if_then_else(valid, Q[bb, t0 + i, bh, j], T.cast(0, input_dtype))
                k_s[i, j] = T.if_then_else(valid, K[bb, t0 + i, bh, j], T.cast(0, input_dtype))
                g_s[i, j] = T.if_then_else(valid, G[bb, t0 + i, bh, j], T.cast(0, gate_dtype))
            for i in T.Parallel(BT):
                beta_s[i] = T.if_then_else(t0 + i < T_len,
                                           T.sigmoid(Beta[bb, t0 + i, bh].astype(acc)), 0.0)
            T.copy(dt_bias[bh, :], dtb_s)

            # ---- L2 normalize q, k ----
            T.copy(q_s, qf)
            for i, j in T.Parallel(BT, D):
                sq[i, j] = qf[i, j] * qf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                qf[i, j] = qf[i, j] * nrm[i]
            T.copy(k_s, kf)
            for i, j in T.Parallel(BT, D):
                sq[i, j] = kf[i, j] * kf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                kf[i, j] = kf[i, j] * nrm[i]

            # ---- gate activate + cumsum over 64 ----
            a_log_exp = T.exp2(A_log[bh].astype(acc) * RCP_LN2)
            for i, j in T.Parallel(BT, D):
                gc_s[i, j] = T.if_then_else(
                    t0 + i < T_len,
                    (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (g_s[i, j].astype(acc) + dtb_s[j])),
                    0.0)
            T.cumsum(gc_s, dim=0)
            for j in T.Parallel(D):
                Glast[bb, i_t, bh, j] = gc_s[BT - 1, j]
                gn_s[0, j] = gc_s[0, j]
                gn_s[1, j] = gc_s[BC, j]
                gn_s[2, j] = gc_s[2 * BC, j]
                gn_s[3, j] = gc_s[3 * BC, j]

            # ---- safe workspace tiles over full 64 (exponent <= 0), written inline ----
            for i, j in T.Parallel(BT, D):
                e = T.exp2(gc_s[i, j])
                WS[bb, t0 + i, bh, j] = (kf[i, j] * e).astype(input_dtype)                       # w=kdec
                WS[bb, t0 + i, bh, D + j] = (qf[i, j] * e * scale).astype(input_dtype)           # qg=qdec
                WS[bb, t0 + i, bh, 2 * D + j] = (kf[i, j] * T.exp2(gc_s[BT - 1, j] - gc_s[i, j])).astype(input_dtype)  # kg=kres

            # ---- 64x64 A-matrix (Aqk = tril(q_dec@k_inv^T), L = tril(k_dec@k_inv^T,-1)*beta)
            # built per (dest sub-block si, src sub-block sj<=si) with decay relative to
            # sub-block si's start so every exp2 argument stays <= 0 (bounded).
            for i, j in T.Parallel(BT, BT):
                L_sh[i, j] = 0.0
                Mqk_sh[i, j] = 0.0
            for si in range(NS):           # Python unroll -> literal offsets
                gn_row = si * BC
                # rows of sub-block si: q,k * exp2(gc - gn[si])   (<=0 within/above si)
                for i, j in T.Parallel(BC, D):
                    e = T.exp2(gc_s[gn_row + i, j] - gn_s[si, j])
                    q_rel_s[i, j] = (qf[gn_row + i, j] * e).astype(input_dtype)
                    k_rel_s[i, j] = (kf[gn_row + i, j] * e).astype(input_dtype)
                for sj in range(si + 1):
                    src = sj * BC
                    # src sub-block sj: k * exp2(gn[si] - gc)  (<=0 since sj<=si)
                    for i, j in T.Parallel(BC, D):
                        k_relT_s[i, j] = (kf[src + i, j] * T.exp2(gn_s[si, j] - gc_s[src + i, j])).astype(input_dtype)
                    # Aqk block [si,sj] = q_rel @ k_relT^T ; L block = k_rel @ k_relT^T
                    T.gemm(q_rel_s, k_relT_s, blk_f, transpose_B=True, clear_accum=True)
                    for a, b in T.Parallel(BC, BC):
                        Mqk_sh[gn_row + a, src + b] = blk_f[a, b] * scale
                    T.gemm(k_rel_s, k_relT_s, blk_f, transpose_B=True, clear_accum=True)
                    for a, b in T.Parallel(BC, BC):
                        L_sh[gn_row + a, src + b] = blk_f[a, b] * beta_s[gn_row + a]

            # mask: Aqk lower-incl-diag, L strictly-lower
            for i, j in T.Parallel(BT, BT):
                Mqk_sh[i, j] = T.if_then_else(i >= j, Mqk_sh[i, j], 0.0)
                L_sh[i, j] = T.if_then_else(i > j, L_sh[i, j], 0.0)
            T.copy(Mqk_sh, Aqk[bb, t0:t0 + BT, bh, :])

            # ---- (I+L)^{-1} over 64x64 via BLOCK forward-substitution ----
            # L is block-lower-triangular in 4 sub-blocks of 16. A full 64x64
            # Neumann (10 GEMMs of 64^3 on one wavefront) is far too slow; instead
            # invert per block (mirrors the Triton solve_tril_16x16 design):
            #   Ai_ii = (I + L_ii)^{-1}          (16x16, 3-term Neumann)
            #   Ai_ij = -Ai_ii @ (sum_{j<=m<i} L_im @ Ai_mj)   (i>j)
            # Ai_sh holds the assembled 64x64 inverse; small fp16 scratch tiles
            # feed the 16x16 MFMAs.
            Ai_sh = T.alloc_shared((BT, BT), inv_dtype)
            La = T.alloc_shared((BC, BC), inv_dtype)     # a 16x16 block of L
            Lb = T.alloc_shared((BC, BC), inv_dtype)     # a 16x16 inverse/temp block
            Lc = T.alloc_shared((BC, BC), inv_dtype)     # scratch
            acc16 = T.alloc_fragment((BC, BC), acc)
            sm16 = T.alloc_shared((BC, BC), inv_dtype)   # running sum of L_im@Ai_mj

            # diagonal inverses Ai_ss = (I + L_ss)^{-1} via 3-term Neumann
            # (exact for 16-nilpotent): (I-L)(I+L^2)(I+L^4).
            for s in range(NS):
                r0 = s * BC
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = L_sh[r0 + a, r0 + b].astype(inv_dtype)
                    Lb[a, b] = (T.if_then_else(a == b, 1.0, 0.0) - L_sh[r0 + a, r0 + b]).astype(inv_dtype)
                T.gemm(La, La, acc16, clear_accum=True)           # L^2
                for a, b in T.Parallel(BC, BC):
                    Lc[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, Lc, acc16, clear_accum=True)           # Lb@L^2
                for a, b in T.Parallel(BC, BC):
                    Lb[a, b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                T.gemm(Lc, Lc, acc16, clear_accum=True)           # L^4
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, La, acc16, clear_accum=True)           # Lb@L^4
                for a, b in T.Parallel(BC, BC):
                    Ai_sh[r0 + a, r0 + b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)

            # off-diagonal blocks in dependency order
            for si in range(1, NS):
                for sj in range(si):
                    # sm = sum_{sj<=m<si} L[si,m] @ Ai[m,sj]
                    for a, b in T.Parallel(BC, BC):
                        sm16[a, b] = T.cast(0, inv_dtype)
                    for m in range(sj, si):
                        for a, b in T.Parallel(BC, BC):
                            La[a, b] = L_sh[si * BC + a, m * BC + b].astype(inv_dtype)
                            Lb[a, b] = Ai_sh[m * BC + a, sj * BC + b]
                        T.gemm(La, Lb, acc16, clear_accum=True)
                        for a, b in T.Parallel(BC, BC):
                            sm16[a, b] = (sm16[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                    # Ai[si,sj] = -Ai[si,si] @ sm
                    for a, b in T.Parallel(BC, BC):
                        La[a, b] = Ai_sh[si * BC + a, si * BC + b]
                    T.gemm(La, sm16, acc16, clear_accum=True)
                    for a, b in T.Parallel(BC, BC):
                        Ai_sh[si * BC + a, sj * BC + b] = (-acc16[a, b]).astype(inv_dtype)

            for i, j in T.Parallel(BT, BT):
                Inv[bb, t0 + i, bh, j] = T.if_then_else(i >= j, Ai_sh[i, j].astype(input_dtype),
                                                        T.cast(0, input_dtype))

    return kernel


# =============================================================================
# DECOUPLED chunk=64 pipeline (4 kernels): base -> A-matrix -> inverse -> K2.
# The monolithic _build_prepare_c64 crams the whole 64x64 A-matrix into one
# 64-thread block (serial NS(NS+1)/2 sub-block GEMM pairs); splitting the
# A-matrix into its own grid-(NT,NS,B*H) kernel cut it 8.3ms -> 0.71ms. Each
# stage below is a separate high-parallelism kernel.
# =============================================================================
def _build_base_c64(B, T_len, H, D, input_dtype, gate_dtype, scale, lower_bound,
                    threads=256, chunk_size=64, gc_pad=4, cumsum_matmul=True,
                    waves_per_eu=0, pack_ws=True, pack_kg=False):
    """Stage 1: load, L2-norm q/k, activate+cumsum gate, pack workspace. Emits
    QN/KN (normed q/k), GC (cumsum gate), Glast, betaS for the A-matrix stage,
    and WS (w,qg,kg) + Glast for the recurrence. Grid (NT, B*H).

    cumsum_matmul=True (default): the chunk cumsum is done as a matmul
    gc = tril_ones @ g_act (like vLLM's kda_gate_cumsum_fwd_kernel) instead of
    T.cumsum. This runs on the otherwise-idle MFMA units (base was VALU-bound at
    ~44% occ, MfmaUtil=0) and lets the cumsum result live in a fragment gc_f
    rather than a 32 KB shared buffer — the per-column decay reference glast is a
    reduce_sum(g_act, dim=0), so no shared cumsum buffer is needed at all.
    cumsum_matmul=False falls back to T.cumsum on a padded shared gc_s (gc_pad
    columns break the strided-scan bank conflict; sweet spot gc_pad=4)."""
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    PD = D + gc_pad

    tok_shape = (B, T_len, H, D)
    padtok = (B, NT * BT, H, D)

    @T.prim_func
    def kernel(
        Q: T.Tensor(tok_shape, input_dtype),
        K: T.Tensor(tok_shape, input_dtype),
        G: T.Tensor(tok_shape, input_dtype),
        Beta: T.Tensor((B, T_len, H), input_dtype),
        A_log: T.Tensor((H,), "float32"),
        dt_bias: T.Tensor((H, D), "float32"),
        QN: T.Tensor(padtok, input_dtype),
        KN: T.Tensor(padtok, input_dtype),
        GC: T.Tensor(padtok, "float32"),
        BetaS: T.Tensor((B, NT * BT, H), "float32"),
        WS: T.Tensor((B, NT * BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((B, NT, H, D), "float32"),
    ):
        with T.Kernel(NT, B * H, threads=threads) as (i_t, i_bh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            bb, bh = i_bh // H, i_bh % H
            t0 = i_t * BT
            dtb_f = T.alloc_fragment((D,), "float32")
            qf = T.alloc_fragment((BT, D), acc)
            kf = T.alloc_fragment((BT, D), acc)
            gf = T.alloc_fragment((BT, D), acc)
            nrm = T.alloc_fragment((BT,), acc)
            sq = T.alloc_fragment((BT, D), acc)
            gcsh_s = T.alloc_shared((BT, D), "float32")   # cumsum in shared (row-indexable)
            if cumsum_matmul:
                gc_f = T.alloc_fragment((BT, D), acc)      # cumsum result (fragment)
                ga_s = T.alloc_shared((BT, D), input_dtype)   # activated gate (matmul rhs)
                tri_s = T.alloc_shared((BT, BT), input_dtype)  # lower-tri ones (matmul lhs)
            else:
                gc_s = T.alloc_shared((BT, PD), gate_dtype)   # fallback cumsum buffer

            # load straight into fragments (masked); no shared staging
            for i, j in T.Parallel(BT, D):
                valid = t0 + i < T_len
                qf[i, j] = T.if_then_else(valid, Q[bb, t0 + i, bh, j].astype(acc), 0.0)
                kf[i, j] = T.if_then_else(valid, K[bb, t0 + i, bh, j].astype(acc), 0.0)
                gf[i, j] = T.if_then_else(valid, G[bb, t0 + i, bh, j].astype(acc), 0.0)
            for i in T.Parallel(BT):
                BetaS[bb, t0 + i, bh] = T.if_then_else(
                    t0 + i < T_len, T.sigmoid(Beta[bb, t0 + i, bh].astype(acc)), 0.0)
            for j in T.Parallel(D):
                dtb_f[j] = dt_bias[bh, j]

            for i, j in T.Parallel(BT, D):
                sq[i, j] = qf[i, j] * qf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                qf[i, j] = qf[i, j] * nrm[i]
            for i, j in T.Parallel(BT, D):
                sq[i, j] = kf[i, j] * kf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                kf[i, j] = kf[i, j] * nrm[i]

            a_log_exp = T.exp2(A_log[bh].astype(acc) * RCP_LN2)
            for i, j in T.Parallel(BT, D):
                gf[i, j] = T.if_then_else(
                    t0 + i < T_len,
                    (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (gf[i, j] + dtb_f[j])),
                    0.0)

            if cumsum_matmul:
                # gc = tril_ones @ g_act  (MFMA cumsum), on idle MFMA units.
                for i, j in T.Parallel(BT, BT):
                    tri_s[i, j] = T.cast(T.if_then_else(i >= j, 1.0, 0.0), input_dtype)
                for i, j in T.Parallel(BT, D):
                    ga_s[i, j] = gf[i, j].astype(input_dtype)
                T.gemm(tri_s, ga_s, gc_f, clear_accum=True)
                T.copy(gc_f, gcsh_s)
            else:
                for i, j in T.Parallel(BT, D):
                    gc_s[i, j] = gf[i, j]
                T.cumsum(gc_s, dim=0)
                for i, j in T.Parallel(BT, D):
                    gcsh_s[i, j] = gc_s[i, j]

            for j in T.Parallel(D):
                Glast[bb, i_t, bh, j] = gcsh_s[BT - 1, j]

            for i, j in T.Parallel(BT, D):
                gc = gcsh_s[i, j]
                QN[bb, t0 + i, bh, j] = qf[i, j].astype(input_dtype)
                KN[bb, t0 + i, bh, j] = kf[i, j].astype(input_dtype)
                GC[bb, t0 + i, bh, j] = gc
                if pack_ws:
                    # decayed tiles (kdec/qdec/kres) — only needed by pipelines
                    # that read WS directly. The WU path recomputes them in the
                    # downstream parallel/scan kernels from QN/KN/GC, so base can
                    # skip this 3xD write entirely (pack_ws=False).
                    e = T.exp2(gc)
                    WS[bb, t0 + i, bh, j] = (kf[i, j] * e).astype(input_dtype)              # w=kdec
                    WS[bb, t0 + i, bh, D + j] = (qf[i, j] * e * scale).astype(input_dtype)  # qg=qdec
                    WS[bb, t0 + i, bh, 2 * D + j] = (kf[i, j] * T.exp2(gcsh_s[BT - 1, j] - gc)).astype(input_dtype)  # kg
                elif pack_kg:
                    # WU path: emit ONLY kres (kg) here in the parallel base kernel
                    # so the serial scan reads it instead of recomputing it on the
                    # critical path (measured -36% on the scan). Written into
                    # WS[0:D] (the WS buffer is reused, only width D is touched).
                    WS[bb, t0 + i, bh, j] = (kf[i, j] * T.exp2(gcsh_s[BT - 1, j] - gc)).astype(input_dtype)  # kg

    return kernel


def _build_amatrix_c64_row(B, T_len, H, D, input_dtype, scale, chunk_size=64, threads=256):
    """Stage 2 (wide): one full 16x64 destination block-ROW per program instead
    of a 16x16 block-PAIR. The 16x64 MFMA output maps to 4 warps (256 threads)
    vs the 16x16 pair pinned to 1 wavefront, escaping the 64-thread trap. Grid
    (NT, NS, B*H). All 64 source rows share the destination's gn, so one GEMM
    against k_allT[64,D] builds the whole row; causal mask is applied on write.

    NOTE: this kernel is compute-bound, not HBM-bound. A grid-(NT,B*H) variant
    that caches KN/GC in shared and loops the NS block-rows internally (removing
    the ~4x redundant KN/GC read) measured SLOWER (978 vs 588us): collapsing the
    NS grid axis serializes 4 block-rows per program and the redundant read was
    never the bottleneck. Kept the wide-row grid."""
    BT = chunk_size
    BC = 16
    NS = BT // BC
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    padtok = (B, NT * BT, H, D)
    mat = (B, NT * BT, H, BT)

    @T.prim_func
    def kernel(
        QN: T.Tensor(padtok, input_dtype),
        KN: T.Tensor(padtok, input_dtype),
        GC: T.Tensor(padtok, "float32"),
        BetaS: T.Tensor((B, NT * BT, H), "float32"),
        Aqk: T.Tensor(mat, input_dtype),
        Lm: T.Tensor(mat, input_dtype),
    ):
        with T.Kernel(NT, NS, B * H, threads=threads) as (i_t, si, i_bh):
            bb, bh = i_bh // H, i_bh % H
            base = i_t * BT
            gr = si * BC
            q_rel = T.alloc_shared((BC, D), input_dtype)
            k_rel = T.alloc_shared((BC, D), input_dtype)
            k_allT = T.alloc_shared((BT, D), input_dtype)
            aqk_f = T.alloc_fragment((BC, BT), acc)
            l_f = T.alloc_fragment((BC, BT), acc)
            gn = T.alloc_shared((D,), "float32")
            for j in T.Parallel(D):
                gn[j] = GC[bb, base + gr, bh, j]
            for i, j in T.Parallel(BC, D):
                e = T.exp2(GC[bb, base + gr + i, bh, j] - gn[j])
                q_rel[i, j] = (QN[bb, base + gr + i, bh, j].astype(acc) * e).astype(input_dtype)
                k_rel[i, j] = (KN[bb, base + gr + i, bh, j].astype(acc) * e).astype(input_dtype)
            for r, j in T.Parallel(BT, D):
                k_allT[r, j] = (KN[bb, base + r, bh, j].astype(acc)
                                * T.exp2(gn[j] - GC[bb, base + r, bh, j])).astype(input_dtype)
            T.gemm(q_rel, k_allT, aqk_f, transpose_B=True, clear_accum=True)
            T.gemm(k_rel, k_allT, l_f, transpose_B=True, clear_accum=True)
            bs = T.alloc_shared((BC,), "float32")
            for i in T.Parallel(BC):
                bs[i] = BetaS[bb, base + gr + i, bh]
            for i, c in T.Parallel(BC, BT):
                grow = gr + i
                Aqk[bb, base + gr + i, bh, c] = T.if_then_else(
                    c <= grow, (aqk_f[i, c] * scale).astype(input_dtype), T.cast(0, input_dtype))
                Lm[bb, base + gr + i, bh, c] = T.if_then_else(
                    c < grow, (l_f[i, c] * bs[i]).astype(input_dtype), T.cast(0, input_dtype))

    return kernel


def _build_inverse_c64(B, T_len, H, D, input_dtype, chunk_size=64, threads=64):
    """Stage 3: (I+L)^{-1} via block forward-substitution. Grid (NT, B*H)."""
    BT = chunk_size
    BC = 16
    NS = BT // BC
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    inv_dtype = "float16"
    mat = (B, NT * BT, H, BT)

    @T.prim_func
    def kernel(
        Lm: T.Tensor(mat, input_dtype),
        Inv: T.Tensor(mat, input_dtype),
    ):
        with T.Kernel(NT, B * H, threads=threads) as (i_t, i_bh):
            bb, bh = i_bh // H, i_bh % H
            t0 = i_t * BT
            L_sh = T.alloc_shared((BT, BT), acc)
            Ai_sh = T.alloc_shared((BT, BT), inv_dtype)
            La = T.alloc_shared((BC, BC), inv_dtype)
            Lb = T.alloc_shared((BC, BC), inv_dtype)
            Lc = T.alloc_shared((BC, BC), inv_dtype)
            acc16 = T.alloc_fragment((BC, BC), acc)
            sm16 = T.alloc_shared((BC, BC), inv_dtype)
            for i, j in T.Parallel(BT, BT):
                L_sh[i, j] = Lm[bb, t0 + i, bh, j].astype(acc)
            # diagonal inverses via 3-term Neumann
            for s in range(NS):
                r0 = s * BC
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = L_sh[r0 + a, r0 + b].astype(inv_dtype)
                    Lb[a, b] = (T.if_then_else(a == b, 1.0, 0.0) - L_sh[r0 + a, r0 + b]).astype(inv_dtype)
                T.gemm(La, La, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Lc[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, Lc, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Lb[a, b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                T.gemm(Lc, Lc, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, La, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Ai_sh[r0 + a, r0 + b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
            for si in range(1, NS):
                for sj in range(si):
                    for a, b in T.Parallel(BC, BC):
                        sm16[a, b] = T.cast(0, inv_dtype)
                    for m in range(sj, si):
                        for a, b in T.Parallel(BC, BC):
                            La[a, b] = L_sh[si * BC + a, m * BC + b].astype(inv_dtype)
                            Lb[a, b] = Ai_sh[m * BC + a, sj * BC + b]
                        T.gemm(La, Lb, acc16, clear_accum=True)
                        for a, b in T.Parallel(BC, BC):
                            sm16[a, b] = (sm16[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                    for a, b in T.Parallel(BC, BC):
                        La[a, b] = Ai_sh[si * BC + a, si * BC + b]
                    T.gemm(La, sm16, acc16, clear_accum=True)
                    for a, b in T.Parallel(BC, BC):
                        Ai_sh[si * BC + a, sj * BC + b] = (-acc16[a, b]).astype(inv_dtype)
            for i, j in T.Parallel(BT, BT):
                Inv[bb, t0 + i, bh, j] = T.if_then_else(i >= j, Ai_sh[i, j].astype(input_dtype),
                                                        T.cast(0, input_dtype))

    return kernel


# =============================================================================
# Kernel 1: token-parallel prepare
# =============================================================================
def _build_prepare(B, T_len, H, D, input_dtype, gate_dtype, scale, lower_bound,
                   threads=64, block_D=64, block_T=1):
    BT = CHUNK
    NT = (T_len + BT - 1) // BT
    NTB = (NT + block_T - 1) // block_T  # blocks along the chunk axis
    acc = "float32"
    inv_dtype = "float16"

    q_shape = (B, T_len, H, D)
    beta_shape = (B, T_len, H)
    A_log_shape = (H,)
    dt_bias_shape = (H, D)
    # workspace: packed [w | qg | kg] of width 3*D, per padded token
    ws_shape = (B, NT * BT, H, 3 * D)
    glast_shape = (B, NT, H, D)
    Aqk_shape = (B, NT * BT, H, BT)
    Inv_shape = (B, NT * BT, H, BT)

    @T.prim_func
    def kernel(
        Q: T.Tensor(q_shape, input_dtype),
        K: T.Tensor(q_shape, input_dtype),
        G: T.Tensor(q_shape, input_dtype),
        Beta: T.Tensor(beta_shape, input_dtype),
        A_log: T.Tensor(A_log_shape, "float32"),
        dt_bias: T.Tensor(dt_bias_shape, "float32"),
        WS: T.Tensor(ws_shape, input_dtype),
        Glast: T.Tensor(glast_shape, "float32"),
        Aqk: T.Tensor(Aqk_shape, input_dtype),
        Inv: T.Tensor(Inv_shape, input_dtype),
    ):
        # One block handles block_T independent chunks of a head (K1 has no
        # cross-chunk dependency), looping over them so 64 threads have enough
        # in-flight work to hide the transcendental / memory latency that a
        # single 16-row chunk cannot on its own.
        with T.Kernel(NTB, B * H, threads=threads) as (i_tb, i_bh):
            bb, bh = i_bh // H, i_bh % H

            q_s = T.alloc_shared((BT, D), input_dtype)
            k_s = T.alloc_shared((BT, D), input_dtype)
            g_s = T.alloc_shared((BT, D), gate_dtype)      # raw gate -> activated -> cumsum
            gc_s = T.alloc_shared((BT, D), gate_dtype)     # cumulative gate
            qdec_s = T.alloc_shared((BT, D), input_dtype)
            kdec_s = T.alloc_shared((BT, D), input_dtype)
            kinv_s = T.alloc_shared((BT, D), input_dtype)
            kres_s = T.alloc_shared((BT, D), input_dtype)
            beta_s = T.alloc_shared((BT,), gate_dtype)
            dtb_s = T.alloc_shared((D,), "float32")

            qf = T.alloc_fragment((BT, D), acc)
            kf = T.alloc_fragment((BT, D), acc)
            qn = T.alloc_fragment((BT,), acc)   # rsqrt norms
            kn = T.alloc_fragment((BT,), acc)
            sq = T.alloc_fragment((BT, D), acc)

            L_f = T.alloc_fragment((BT, BT), acc)
            Mqk_f = T.alloc_fragment((BT, BT), acc)
            L_s = T.alloc_shared((BT, BT), inv_dtype)
            INV_s = T.alloc_shared((BT, BT), inv_dtype)
            L2_s = T.alloc_shared((BT, BT), inv_dtype)
            tmp_f = T.alloc_fragment((BT, BT), acc)

            T.copy(dt_bias[bh, :], dtb_s)

            for i_tt in T.serial(block_T):
                i_t = i_tb * block_T + i_tt
                t0 = i_t * BT
                if t0 < T_len:
                    # ---- load (mask rows beyond T_len for the final partial chunk) ----
                    for i, j in T.Parallel(BT, D):
                        valid = t0 + i < T_len
                        q_s[i, j] = T.if_then_else(valid, Q[bb, t0 + i, bh, j], T.cast(0, input_dtype))
                        k_s[i, j] = T.if_then_else(valid, K[bb, t0 + i, bh, j], T.cast(0, input_dtype))
                        g_s[i, j] = T.if_then_else(valid, G[bb, t0 + i, bh, j], T.cast(0, gate_dtype))
                    for i in T.Parallel(BT):
                        beta_s[i] = T.if_then_else(t0 + i < T_len,
                                                   T.sigmoid(Beta[bb, t0 + i, bh].astype(acc)), 0.0)

                    # ---- L2 normalize q, k over D ----
                    T.copy(q_s, qf)
                    for i, j in T.Parallel(BT, D):
                        sq[i, j] = qf[i, j] * qf[i, j]
                    T.reduce_sum(sq, qn, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        qn[i] = T.rsqrt(qn[i] + 1e-6)
                    T.copy(k_s, kf)
                    for i, j in T.Parallel(BT, D):
                        sq[i, j] = kf[i, j] * kf[i, j]
                    T.reduce_sum(sq, kn, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        kn[i] = T.rsqrt(kn[i] + 1e-6)
                    for i, j in T.Parallel(BT, D):
                        qf[i, j] = qf[i, j] * qn[i]
                        kf[i, j] = kf[i, j] * kn[i]

                    # ---- gate: activate then cumsum along BT ----
                    # padded rows (t0+i >= T_len) must add 0 to the cumsum -> zero
                    # the *activated* gate (its activation of a zero gate is nonzero).
                    a_log_exp = T.exp2(A_log[bh].astype(acc) * RCP_LN2)
                    for i, j in T.Parallel(BT, D):
                        gc_s[i, j] = T.if_then_else(
                            t0 + i < T_len,
                            (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (g_s[i, j].astype(acc) + dtb_s[j])),
                            0.0)
                    T.cumsum(gc_s, dim=0)  # in-place cumulative gate

                    for j in T.Parallel(D):
                        Glast[bb, i_t, bh, j] = gc_s[BT - 1, j]

                    # ---- decayed tiles ----
                    for i, j in T.Parallel(BT, D):
                        e = T.exp2(gc_s[i, j])
                        ei = T.exp2(-gc_s[i, j])
                        el = T.exp2(gc_s[BT - 1, j])
                        qdec_s[i, j] = (qf[i, j] * e * scale).astype(input_dtype)
                        kdec_s[i, j] = (kf[i, j] * e).astype(input_dtype)
                        kinv_s[i, j] = (kf[i, j] * ei).astype(input_dtype)
                        kres_s[i, j] = (kf[i, j] * ei * el).astype(input_dtype)

                    # ---- L = tril(kdec@kinv^T,-1)*beta ; Mqk = tril(qdec@kinv^T) ----
                    T.gemm(kdec_s, kinv_s, L_f, transpose_B=True, clear_accum=True)
                    T.gemm(qdec_s, kinv_s, Mqk_f, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(BT, BT):
                        L_f[i, j] = T.if_then_else(i > j, L_f[i, j] * beta_s[i], 0.0)
                        Mqk_f[i, j] = T.if_then_else(i >= j, Mqk_f[i, j], 0.0)
                    T.copy(Mqk_f, Aqk[bb, t0:t0 + BT, bh, :])

                    # ---- Neumann inverse: INV = (I+L)^{-1}, fp32 accumulate ----
                    for i, j in T.Parallel(BT, BT):
                        L_s[i, j] = L_f[i, j].astype(inv_dtype)
                        INV_s[i, j] = (T.if_then_else(i == j, 1.0, 0.0) - L_f[i, j]).astype(inv_dtype)
                    T.gemm(L_s, L_s, tmp_f, clear_accum=True)
                    T.copy(tmp_f, L2_s)
                    T.gemm(INV_s, L2_s, tmp_f, clear_accum=True)
                    for i, j in T.Parallel(BT, BT):
                        INV_s[i, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(inv_dtype)
                    T.gemm(L2_s, L2_s, tmp_f, clear_accum=True)
                    T.copy(tmp_f, L_s)  # reuse L_s as L4
                    T.gemm(INV_s, L_s, tmp_f, clear_accum=True)
                    for i, j in T.Parallel(BT, BT):
                        INV_s[i, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(inv_dtype)
                    T.gemm(L_s, L_s, tmp_f, clear_accum=True)
                    T.copy(tmp_f, L2_s)  # reuse L2_s as L8
                    T.gemm(INV_s, L2_s, tmp_f, clear_accum=True)
                    for i, j in T.Parallel(BT, BT):
                        Inv[bb, t0 + i, bh, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(input_dtype)

                    # ---- pack workspace [w=kdec | qg=qdec | kg=kres] ----
                    for i, j in T.Parallel(BT, D):
                        WS[bb, t0 + i, bh, j] = kdec_s[i, j]
                        WS[bb, t0 + i, bh, D + j] = qdec_s[i, j]
                        WS[bb, t0 + i, bh, 2 * D + j] = kres_s[i, j]

    return kernel


# =============================================================================
# Kernel 2: head-parallel recurrence over chunks
# =============================================================================
def _build_recurrence(B, T_len, H, D, input_dtype, state_dtype, scale,
                      use_initial_state, store_final_state, state_v_first,
                      threads=256, block_V=64, num_stages=1, chunk_size=CHUNK):
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"

    ws_shape = (B, NT * BT, H, 3 * D)
    glast_shape = (B, NT, H, D)
    Aqk_shape = (B, NT * BT, H, BT)
    Inv_shape = (B, NT * BT, H, BT)
    v_shape = (B, T_len, H, D)
    beta_shape = (B, T_len, H)
    o_shape = (B, T_len, H, D)
    state_shape = (B, H, D, D)   # v-first [Dv, Dk] if state_v_first else [Dk, Dv]

    @T.prim_func
    def kernel(
        WS: T.Tensor(ws_shape, input_dtype),
        Glast: T.Tensor(glast_shape, "float32"),
        Aqk: T.Tensor(Aqk_shape, input_dtype),
        Inv: T.Tensor(Inv_shape, input_dtype),
        V: T.Tensor(v_shape, input_dtype),
        Beta: T.Tensor(beta_shape, input_dtype),
        H0: T.Tensor(state_shape, state_dtype),
        O: T.Tensor(o_shape, input_dtype),
        HT: T.Tensor(state_shape, state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), B * H, threads=threads) as (i_v, i_bh):
            bb, bh = i_bh // H, i_bh % H
            v0 = i_v * block_V

            # state S: [Dk, block_V] (K-major); we compute o = qdec @ S, v_new via kdec @ S
            S_f = T.alloc_fragment((D, block_V), acc)
            S_s = T.alloc_shared((D, block_V), input_dtype)

            w_s = T.alloc_shared((BT, D), input_dtype)     # kdec
            qg_s = T.alloc_shared((BT, D), input_dtype)    # qdec
            kg_s = T.alloc_shared((BT, D), input_dtype)    # kres
            aqk_s = T.alloc_shared((BT, BT), input_dtype)
            inv_s = T.alloc_shared((BT, BT), input_dtype)
            v_s = T.alloc_shared((BT, block_V), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            beta_s = T.alloc_shared((BT,), acc)

            vb_f = T.alloc_fragment((BT, block_V), acc)      # (v - kdec@S)*beta
            vb_s = T.alloc_shared((BT, block_V), input_dtype)
            u_f = T.alloc_fragment((BT, block_V), acc)       # INV @ vb
            u_s = T.alloc_shared((BT, block_V), input_dtype)
            o_f = T.alloc_fragment((BT, block_V), acc)

            # ---- load initial state into S_f (as [Dk, block_V]) ----
            if use_initial_state:
                if state_v_first:
                    # H0 is [Dv, Dk]; we need [Dk, block_V] slice -> transpose read
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[bb, bh, v0 + iv, ik].astype(acc)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[bb, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            for i_t in T.Pipelined(NT, num_stages=num_stages):
                t0 = i_t * BT
                T.copy(WS[bb, t0:t0 + BT, bh, 0:D], w_s)
                T.copy(WS[bb, t0:t0 + BT, bh, D:2 * D], qg_s)
                T.copy(WS[bb, t0:t0 + BT, bh, 2 * D:3 * D], kg_s)
                T.copy(Aqk[bb, t0:t0 + BT, bh, :], aqk_s)
                T.copy(Inv[bb, t0:t0 + BT, bh, :], inv_s)
                for i, j in T.Parallel(BT, block_V):
                    v_s[i, j] = T.if_then_else(t0 + i < T_len, V[bb, t0 + i, bh, v0 + j],
                                               T.cast(0, input_dtype))
                T.copy(Glast[bb, i_t, bh, :], glast_s)
                for i in T.Parallel(BT):
                    beta_s[i] = T.if_then_else(t0 + i < T_len,
                                               T.sigmoid(Beta[bb, t0 + i, bh].astype(acc)), 0.0)

                T.copy(S_f, S_s)

                # vb = (v - kdec @ S) * beta
                T.gemm(w_s, S_s, vb_f, clear_accum=True)   # [BT,D]x[D,bV]->[BT,bV]
                for i, j in T.Parallel(BT, block_V):
                    vb_f[i, j] = (v_s[i, j].astype(acc) - vb_f[i, j]) * beta_s[i]
                T.copy(vb_f, vb_s)

                # u = INV @ vb
                T.gemm(inv_s, vb_s, u_f, clear_accum=True)  # [BT,BT]x[BT,bV]->[BT,bV]
                T.copy(u_f, u_s)

                # o = qdec @ S + Aqk @ u
                T.gemm(qg_s, S_s, o_f, clear_accum=True)
                T.gemm(aqk_s, u_s, o_f)   # accumulate
                for i, j in T.Parallel(BT, block_V):
                    if t0 + i < T_len:
                        O[bb, t0 + i, bh, v0 + j] = o_f[i, j].astype(input_dtype)

                # S = S * 2^g_last + kres^T @ u
                for ik, iv in T.Parallel(D, block_V):
                    S_f[ik, iv] = S_f[ik, iv] * T.exp2(glast_s[ik])
                T.gemm(kg_s, u_s, S_f, transpose_A=True)   # [D,BT]x[BT,bV]->[D,bV]

            # ---- store final state ----
            if store_final_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[bb, bh, v0 + iv, ik] = S_f[ik, iv].astype(state_dtype)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[bb, bh, ik, v0 + iv] = S_f[ik, iv].astype(state_dtype)

    return kernel


def _build_output(B, T_len, H, D, input_dtype, scale,
                  threads=256, block_V=64, block_T=1, chunk_size=CHUNK,
                  recompute_qdec=False, block_K=0, num_stages=1, vmajor_hbv=False):
    """K2b: fully-parallel output. Grid (NT_blk, ceildiv(D,bV), B*H).
    o = qdec @ Hb[i_t] + Aqk @ Vnew[i_t], one chunk (BT rows) per program.

    recompute_qdec=True: qdec = QN * exp2(GC) * scale is recomputed here from
    QN/GC (passed as the first two tensors) instead of read from a base-packed
    WS[D:2D], letting base skip the WS write. False: read qdec from WS[D:2D].

    block_K>0 tiles the qdec@Hb GEMM over K=D in block_K slices inside a
    T.Pipelined loop (mirroring Triton's chunk_gla_fwd_kernel_o i_k loop), so
    qdec/Hb loads overlap with MFMA and the per-program qg/hb shared tiles shrink
    from [BT,D]/[D,bV] to [BT,bK]/[bK,bV] — which lets block_V=64 fit and run
    ~1.2-1.3x faster than the single-block path (measured gfx950, bit-exact).
    block_K=0 (default) keeps the original single-block GEMM. Only the
    recompute_qdec path supports K-tiling (the WS-read path is unused for c64)."""
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"

    ws_shape = (B, NT * BT, H, 3 * D) if not recompute_qdec else (B, NT * BT, H, D)
    gc_shape = (B, NT * BT, H, D)
    Aqk_shape = (B, NT * BT, H, BT)
    # vmajor_hbv: Hb/Vnew are V-major (from _build_scan_wu_reg): Hb [B,NT,H,Dv,Dk],
    # Vnew [B,NT,H,Dv,BT]. Read with transpose_B in both GEMMs (zero extra cost),
    # avoiding the transpose-write penalty a K-major consumer would force on the
    # V-major scan. Default (False) keeps the K-major layout for _build_scan_wu_async.
    hb_shape = (B, NT, H, D, D)                         # [Dv,Dk] if vmajor else [Dk,Dv]
    vnew_shape = (B, NT, H, D, BT) if vmajor_hbv else (B, NT * BT, H, D)
    o_shape = (B, T_len, H, D)

    use_ktile = block_K > 0 and recompute_qdec

    @T.prim_func
    def kernel(
        WS: T.Tensor(ws_shape, input_dtype),   # recompute_qdec: this is QN
        GC: T.Tensor(gc_shape, "float32"),     # unused when not recompute_qdec
        Aqk: T.Tensor(Aqk_shape, input_dtype),
        Hb: T.Tensor(hb_shape, input_dtype),
        Vnew: T.Tensor(vnew_shape, input_dtype),
        O: T.Tensor(o_shape, input_dtype),
    ):
        with T.Kernel(NT, T.ceildiv(D, block_V), B * H, threads=threads) as (i_t, i_v, i_bh):
            bb, bh = i_bh // H, i_bh % H
            t0 = i_t * BT
            v0 = i_v * block_V

            aqk_s = T.alloc_shared((BT, BT), input_dtype)
            vnew_s = (T.alloc_shared((block_V, BT), input_dtype) if vmajor_hbv
                      else T.alloc_shared((BT, block_V), input_dtype))
            o_f = T.alloc_fragment((BT, block_V), acc)

            if use_ktile:
                BK = block_K
                qg_s = T.alloc_shared((BT, BK), input_dtype)
                # vmajor: Hb tile is [Dv=bV, Dk=bK] (transpose_B); else [Dk=bK, Dv=bV].
                hb_s = (T.alloc_shared((block_V, BK), input_dtype) if vmajor_hbv
                        else T.alloc_shared((BK, block_V), input_dtype))
                T.clear(o_f)
                for i_k in T.Pipelined(T.ceildiv(D, BK), num_stages=num_stages):
                    k0 = i_k * BK
                    for i, j in T.Parallel(BT, BK):
                        qg_s[i, j] = (WS[bb, t0 + i, bh, k0 + j].astype(acc)
                                      * T.exp2(GC[bb, t0 + i, bh, k0 + j]) * scale).astype(input_dtype)
                    if vmajor_hbv:
                        T.copy(Hb[bb, i_t, bh, v0:v0 + block_V, k0:k0 + BK], hb_s)
                        T.gemm(qg_s, hb_s, o_f, transpose_B=True)   # qdec[BT,bK]@Hb[bK,bV]
                    else:
                        T.copy(Hb[bb, i_t, bh, k0:k0 + BK, v0:v0 + block_V], hb_s)
                        T.gemm(qg_s, hb_s, o_f)   # accumulate over K tiles
            else:
                qg_s = T.alloc_shared((BT, D), input_dtype)
                hb_s = (T.alloc_shared((block_V, D), input_dtype) if vmajor_hbv
                        else T.alloc_shared((D, block_V), input_dtype))
                if recompute_qdec:
                    for i, j in T.Parallel(BT, D):
                        qg_s[i, j] = (WS[bb, t0 + i, bh, j].astype(acc)
                                      * T.exp2(GC[bb, t0 + i, bh, j]) * scale).astype(input_dtype)
                else:
                    T.copy(WS[bb, t0:t0 + BT, bh, D:2 * D], qg_s)
                if vmajor_hbv:
                    T.copy(Hb[bb, i_t, bh, v0:v0 + block_V, :], hb_s)
                    T.gemm(qg_s, hb_s, o_f, clear_accum=True, transpose_B=True)
                else:
                    T.copy(Hb[bb, i_t, bh, :, v0:v0 + block_V], hb_s)
                    T.gemm(qg_s, hb_s, o_f, clear_accum=True)   # [BT,D]x[D,bV]

            T.copy(Aqk[bb, t0:t0 + BT, bh, :], aqk_s)
            if vmajor_hbv:
                T.copy(Vnew[bb, i_t, bh, v0:v0 + block_V, :], vnew_s)   # [Dv,BT]
                T.gemm(aqk_s, vnew_s, o_f, transpose_B=True)   # Aqk[BT,BT]@Vnew[BT,bV]
            else:
                T.copy(Vnew[bb, t0:t0 + BT, bh, v0:v0 + block_V], vnew_s)
                T.gemm(aqk_s, vnew_s, o_f)                  # [BT,BT]x[BT,bV] accumulate
            for i, j in T.Parallel(BT, block_V):
                if t0 + i < T_len:
                    O[bb, t0 + i, bh, v0 + j] = o_f[i, j].astype(input_dtype)

    return kernel


# =============================================================================
# Distributed-inverse recurrence (Triton's recompute_w_u trick).
#
# The fused/split scans apply INV *inside* the serial loop: u = INV@(v-w@S)*beta,
# where vb depends on the running state S, so INV@vb sits on the critical path.
# Since vb = vbeta - kbeta@S is affine in S and INV is constant per chunk:
#     u = INV@vb = INV@vbeta - (INV@kbeta)@S = u0 - w0 @ S,
# with u0 = INV@(v*beta) and w0 = INV@(kdec*beta) BOTH independent of S. K2w
# precomputes u0/w0 in a fully-parallel kernel; the serial scan then runs only
# TWO loop-carried GEMMs (w0@S and kg^T@u), matching Triton's h-kernel.
# =============================================================================
def _build_wu(B, T_len, H, D, input_dtype, scale, threads=256, chunk_size=CHUNK):
    """K2w: u0 = INV @ (v*beta) [V-indexed], w0 = INV @ (kdec*beta) [K-indexed].
    Fully parallel, grid (NT, B*H). One chunk (BT rows, full D) per program.

    kdec = KN * exp2(GC) is recomputed here from KN/GC (read directly) instead of
    from a base-packed WS[0:D] — this lets the base kernel skip the WS write."""
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    pad = (B, NT * BT, H, D)
    Inv_shape = (B, NT * BT, H, BT)
    v_shape = (B, T_len, H, D)
    beta_shape = (B, T_len, H)
    wu_shape = (B, NT * BT, H, D)

    @T.prim_func
    def kernel(
        KN: T.Tensor(pad, input_dtype),
        GC: T.Tensor(pad, "float32"),
        Inv: T.Tensor(Inv_shape, input_dtype),
        V: T.Tensor(v_shape, input_dtype),
        Beta: T.Tensor(beta_shape, input_dtype),
        U0: T.Tensor(wu_shape, input_dtype),
        W0: T.Tensor(wu_shape, input_dtype),
    ):
        with T.Kernel(NT, B * H, threads=threads) as (i_t, i_bh):
            bb, bh = i_bh // H, i_bh % H
            t0 = i_t * BT
            inv_s = T.alloc_shared((BT, BT), input_dtype)
            # ONE [BT,D] shared buffer, reused for vb (→u0) then kb (→w0). Serializing
            # the two GEMMs to share this buffer halves the WS-operand LDS (40KB→24KB),
            # lifting occupancy and cutting wu time (measured -25% on the varlen twin);
            # wu is occupancy/memory-bound (VALU ~25%) so the serialization is hidden.
            buf = T.alloc_shared((BT, D), input_dtype)
            beta_s = T.alloc_shared((BT,), acc)
            u0_f = T.alloc_fragment((BT, D), acc)
            w0_f = T.alloc_fragment((BT, D), acc)

            T.copy(Inv[bb, t0:t0 + BT, bh, :], inv_s)
            for i in T.Parallel(BT):
                beta_s[i] = T.if_then_else(t0 + i < T_len,
                                           T.sigmoid(Beta[bb, t0 + i, bh].astype(acc)), 0.0)
            # u0 = INV @ (v*beta)
            for i, j in T.Parallel(BT, D):
                vb = T.if_then_else(t0 + i < T_len, V[bb, t0 + i, bh, j].astype(acc), 0.0)
                buf[i, j] = (vb * beta_s[i]).astype(input_dtype)
            T.gemm(inv_s, buf, u0_f, clear_accum=True)
            for i, j in T.Parallel(BT, D):
                U0[bb, t0 + i, bh, j] = u0_f[i, j].astype(input_dtype)
            # w0 = INV @ (kdec*beta); kdec = KN * exp2(GC)
            for i, j in T.Parallel(BT, D):
                kdec = KN[bb, t0 + i, bh, j].astype(acc) * T.exp2(GC[bb, t0 + i, bh, j])
                buf[i, j] = (kdec * beta_s[i]).astype(input_dtype)
            T.gemm(inv_s, buf, w0_f, clear_accum=True)
            for i, j in T.Parallel(BT, D):
                W0[bb, t0 + i, bh, j] = w0_f[i, j].astype(input_dtype)

    return kernel


def _build_scan_wu_async(B, T_len, H, D, input_dtype, state_dtype, scale,
                         use_initial_state, store_final_state, state_v_first,
                         threads=256, block_V=32, num_stages=1, chunk_size=CHUNK,
                         waves_per_eu=0, mfma32=False, dsread=False):
    """Weight-update scan whose u0 global->shared load uses
    T.async_copy(linear_lds=True) on a LINEAR (un-swizzled) LDS buffer, taking the
    gfx950 direct-to-LDS `buffer_load_dwordx4 ... lds` async path (copy.h
    cp_async_gs_linear) instead of the synchronous uint4 store the auto-pipeliner
    emits for swizzled LDS.

    RESULT (gfx950, 2026-08-06, ns=1, 256t/32bV): bit-exact vs the synchronous-copy
    baseline (hb/vnew/ht maxerr = 0.0 on bounded decaying-gate inputs) and ~9% faster:
    ~641us vs ~703us baseline (Triton 446us). ns=2 is slower (1066us), same as
    the baseline's ns behavior. Only the u0 load is async; w0_s/kg_s are GEMM A
    operands forced to make_swizzled_layout (gemm_mfma.py:61 — the ds_read_tr
    linear fast path is B-operand-only), so they stay on the sync path.

    This depends on a fix to src/tl_templates/hip/copy.h cp_async_gs_linear:
    the direct-to-LDS `buffer_load_dwordx4 ... lds` path previously assumed a
    CONTIGUOUS global source (it reconstructed the wave base as
    global_ptr - threadIdx.x*N and hardcoded voffset = threadIdx.x*N).  The scan
    reads a strided 4-D slice U0[b, t0:t0+BT, h, v0:v0+bV], so that assumption
    produced wrong addresses (garbage / memory faults).  The fix broadcasts
    lane-0's pointer as the wave base (correct 64-bit readfirstlane) and sets
    voffset to the true per-lane byte delta, which handles arbitrary stride and
    reduces to threadIdx.x*N for the contiguous case.

    HISTORICAL NOTE: an earlier version of this docstring claimed the approach
    produced WRONG results due to a "linear-write / swizzled-read layout
    mismatch" in the pipeliner. That diagnosis was incorrect — controlled numeric
    tests showed swizzled-read + linear-write are equivalent (the layout system
    composes them correctly). The real defect was the copy.h contiguous-source
    assumption above, which only manifests on strided/sliced global sources.
    """
    from tilelang.layout.swizzle import make_linear_layout
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    ws_shape = (B, NT * BT, H, 3 * D)
    glast_shape = (B, NT, H, D)
    wu_shape = (B, NT * BT, H, D)
    state_shape = (B, H, D, D)
    hb_shape = (B, NT, H, D, D)
    vnew_shape = (B, NT * BT, H, D)

    @T.prim_func
    def kernel(
        WS: T.Tensor(ws_shape, input_dtype),
        Glast: T.Tensor(glast_shape, "float32"),
        U0: T.Tensor(wu_shape, input_dtype),
        W0: T.Tensor(wu_shape, input_dtype),
        H0: T.Tensor(state_shape, state_dtype),
        Hb: T.Tensor(hb_shape, input_dtype),
        Vnew: T.Tensor(vnew_shape, input_dtype),
        HT: T.Tensor(state_shape, state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), B * H, threads=threads) as (i_v, i_bh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            bb, bh = i_bh // H, i_bh % H
            v0 = i_v * block_V

            S_f = T.alloc_fragment((D, block_V), acc)
            S_s = T.alloc_shared((D, block_V), input_dtype)
            u0_s = T.alloc_shared((BT, block_V), input_dtype)
            w0_s = T.alloc_shared((BT, D), input_dtype)
            kg_s = T.alloc_shared((BT, D), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            u_f = T.alloc_fragment((BT, block_V), acc)
            u_s = T.alloc_shared((BT, block_V), input_dtype)

            # Only u0_s can be linear: w0_s and kg_s are GEMM *A* operands, which
            # gemm_mfma.py forces to make_swizzled_layout (A never gets the
            # ds_read_tr linear path — only B does). u0_s is consumed only by the
            # elementwise `u_f = u0_s - w0@S`, so it is free to be linear and take
            # the async direct-to-LDS path. This narrows the async win to 1 of 3
            # loads; the assembly check will show whether even that overlaps.
            T.annotate_layout({
                u0_s: make_linear_layout(u0_s),
            })

            if use_initial_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[bb, bh, v0 + iv, ik].astype(acc)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[bb, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            for i_t in T.Pipelined(NT, num_stages=num_stages):
                t0 = i_t * BT
                T.copy(W0[bb, t0:t0 + BT, bh, :], w0_s)
                T.async_copy(U0[bb, t0:t0 + BT, bh, v0:v0 + block_V], u0_s, linear_lds=True)
                T.copy(Glast[bb, i_t, bh, :], glast_s)
                T.copy(WS[bb, t0:t0 + BT, bh, 0:D], kg_s)

                T.copy(S_f, S_s)
                for ik, iv in T.Parallel(D, block_V):
                    Hb[bb, i_t, bh, ik, v0 + iv] = S_s[ik, iv]

                # NOTE: use_ds_read_tr_b=True (gfx950 hardware transpose LDS read,
                # matching Triton's state-operand read) was measured NEUTRAL here
                # (627.3us vs 627us baseline) — the serial recurrence is latency-
                # bound on the 128-step dependency chain, so a faster per-iter LDS
                # read is off the critical path. Kept off.
                # mfma_shape=(32,32,16) uses v_mfma_f32_32x32x16_bf16 (4x fewer
                # MFMA ops/tile) — the big win for this latency-bound serial scan.
                # Requires N=block_V a multiple of 32.
                _ms = (32, 32, 16) if (mfma32 and block_V % 32 == 0) else None
                # gemm1 reads state S_s as the (non-transposed) B operand. Enable
                # the gfx950 hardware LDS transpose-read (ds_read_tr16_b64) to
                # replace the ~56 scalar ds_read_u16 the default path emits per
                # step — the biggest per-step LDS cost on this latency-bound chain.
                T.gemm(w0_s, S_s, u_f, clear_accum=True, mfma_shape=_ms,
                       use_ds_read_tr_b=dsread)
                for i, j in T.Parallel(BT, block_V):
                    u_f[i, j] = u0_s[i, j].astype(acc) - u_f[i, j]
                T.copy(u_f, u_s)
                for i, j in T.Parallel(BT, block_V):
                    Vnew[bb, t0 + i, bh, v0 + j] = u_s[i, j]

                for ik, iv in T.Parallel(D, block_V):
                    S_f[ik, iv] = S_f[ik, iv] * T.exp2(glast_s[ik])
                T.gemm(kg_s, u_s, S_f, transpose_A=True, mfma_shape=_ms)

            if store_final_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[bb, bh, v0 + iv, ik] = S_f[ik, iv].astype(state_dtype)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[bb, bh, ik, v0 + iv] = S_f[ik, iv].astype(state_dtype)

    return kernel


def _build_scan_wu_reg(B, T_len, H, D, input_dtype, state_dtype, scale,
                       use_initial_state, store_final_state, state_v_first,
                       threads=256, block_V=64, num_stages=1, chunk_size=CHUNK,
                       waves_per_eu=0, prefetch_w0=True):
    """Triton-style V-major *warp-local* scan. State S is laid out V-major
    [block_V, Dk] and BOTH scan GEMMs keep the Dv axis (block_V) on the MFMA
    M-side, matching fla's chunk_gated_delta_rule_fwd_kernel_h_blockdim64:
        gemm1  uT[bV,BT] = S[bV,Dk] @ w0^T[Dk,BT]   (S as A, M=bV)
        gemm2  S[bV,Dk] += uT[bV,BT] @ kg[BT,Dk]    (S as C, M=bV)

    WHY THIS IS FASTER (measured, gfx950): the K-major baseline
    (_build_scan_wu_async) has the two GEMMs *disagree* on which S axis is
    warp-partitioned — gemm2 produces S with Dk split across warps, but gemm1
    consumes S with Dk as the contraction (every warp needs all of Dk). That
    per-step layout flip forces a cross-warp __syncthreads on the serial critical
    path. Keeping Dv on the M-side in BOTH GEMMs makes every warp own its own S
    rows end-to-end, so the state's shared round-trip is warp-LOCAL and needs no
    cross-warp barrier. Measured: scan loop body drops from ~11 to ~3 barriers,
    pure dependency chain 299us -> 262us, and with u0/kg async the full scan is
    ~409us vs the K-major optimum ~462us (H64, bV64/th256/ns1).

    The state still round-trips through shared (S_f -> S_s) — this is NOT the
    failed register-resident path (frag->frag, rejected by LayoutInference for the
    replicate:2 mismatch). Here S goes fragment->shared->MFMA like Triton's
    trans->local_alloc->local_load, but the round-trip is warp-local.

    Loads: u0 and kg take the gfx950 direct-to-LDS async path (u0 is elementwise;
    kg is gemm2's non-transposed B operand, eligible for use_ds_read_tr_b -> linear
    LDS -> async). w0 is gemm1's transpose_B operand (swizzled, sync) — its
    per-step load is the residual ~40us gap to Triton's 368us; hiding it needs a
    non-transposed w0 layout which conflicts with warp-local, so it is left sync.
    num_stages>1 is a net loss here (shared double-buffering halves occupancy on
    the small grid), so ns=1 is the default."""
    from tilelang.layout.swizzle import make_linear_layout
    BT = chunk_size
    NT = (T_len + BT - 1) // BT
    acc = "float32"
    ws_shape = (B, NT * BT, H, 3 * D)
    glast_shape = (B, NT, H, D)
    wu_shape = (B, NT * BT, H, D)
    state_shape = (B, H, D, D)
    # V-major outputs: Hb [B,NT,H,Dv,Dk] and Vnew [B,NT,H,Dv,BT] (chunk-blocked)
    # let the scan's V-major state/uT tiles write COALESCED (no transpose); the
    # output kernel (vmajor_hbv=True) reads them back with transpose_B at zero extra
    # cost. Internal-only buffers, so the layout is free.
    hb_shape = (B, NT, H, D, D)
    vnew_shape = (B, NT, H, D, BT)

    @T.prim_func
    def kernel(
        WS: T.Tensor(ws_shape, input_dtype),
        Glast: T.Tensor(glast_shape, "float32"),
        U0: T.Tensor(wu_shape, input_dtype),
        W0: T.Tensor(wu_shape, input_dtype),
        H0: T.Tensor(state_shape, state_dtype),
        Hb: T.Tensor(hb_shape, input_dtype),
        Vnew: T.Tensor(vnew_shape, input_dtype),
        HT: T.Tensor(state_shape, state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), B * H, threads=threads) as (i_v, i_bh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            bb, bh = i_bh // H, i_bh % H
            v0 = i_v * block_V

            # V-major state [block_V, Dk]: gemm2 C accumulator, gemm1 A operand.
            S_f = T.alloc_fragment((block_V, D), acc)
            S_s = T.alloc_shared((block_V, D), input_dtype)   # warp-local round-trip
            w0_s = T.alloc_shared((BT, D), input_dtype)
            kg_s = T.alloc_shared((BT, D), input_dtype)
            u0_s = T.alloc_shared((BT, block_V), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            uT_f = T.alloc_fragment((block_V, BT), acc)        # gemm1 C: uT[bV,BT]
            uT_s = T.alloc_shared((block_V, BT), input_dtype)  # uT as gemm2 A operand
            # prefetch_w0: carry the NEXT chunk's w0 tile in a per-lane register
            # buffer across the loop, so its global load is issued mid-iteration
            # (LLVM defers the s_waitcnt past the two loop-carried MFMAs) and only
            # written to shared at the top of the next iteration. This is the
            # Triton buffer_load->VGPR->deferred-store trick: w0 is gemm1's
            # transpose_B operand (swizzled, so it can't take the linear async
            # path like u0/kg), yet its ~110us/step load sits on the serial
            # critical path. Register-staging hides it (~426 -> ~380us, bit-exact).
            NPT = (BT * D) // threads  # w0 elems per lane (BT*D = 64*128 = 8192)
            w0_r = T.alloc_local((NPT,), input_dtype) if prefetch_w0 else None

            # u0 (elementwise) and kg (gemm2 non-transposed B) go linear -> async.
            T.annotate_layout({
                u0_s: make_linear_layout(u0_s),
                kg_s: make_linear_layout(kg_s),
            })

            if use_initial_state:
                if state_v_first:
                    for iv, ik in T.Parallel(block_V, D):
                        S_f[iv, ik] = H0[bb, bh, v0 + iv, ik].astype(acc)
                else:
                    for iv, ik in T.Parallel(block_V, D):
                        S_f[iv, ik] = H0[bb, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            if prefetch_w0:
                # prologue: load chunk 0's w0 into registers
                tid0 = T.get_thread_binding()
                for x in T.serial(NPT):
                    w0_r[x] = W0[bb, (tid0 * NPT + x) // D, bh, (tid0 * NPT + x) % D]

            for i_t in T.Pipelined(NT, num_stages=num_stages):
                t0 = i_t * BT
                if prefetch_w0:
                    # deferred store of the (previously prefetched) w0 registers -> shared
                    tid = T.get_thread_binding()
                    for x in T.serial(NPT):
                        w0_s[(tid * NPT + x) // D, (tid * NPT + x) % D] = w0_r[x]
                else:
                    T.copy(W0[bb, t0:t0 + BT, bh, :], w0_s)
                T.async_copy(U0[bb, t0:t0 + BT, bh, v0:v0 + block_V], u0_s, linear_lds=True)
                T.async_copy(WS[bb, t0:t0 + BT, bh, 0:D], kg_s, linear_lds=True)
                T.copy(Glast[bb, i_t, bh, :], glast_s)
                if prefetch_w0:
                    # issue NEXT chunk's w0 global load into registers (async; its
                    # waitcnt is deferred past the two GEMMs below, hiding latency).
                    if i_t + 1 < NT:
                        tid = T.get_thread_binding()
                        for x in T.serial(NPT):
                            w0_r[x] = W0[bb, (i_t + 1) * BT + (tid * NPT + x) // D,
                                         bh, (tid * NPT + x) % D]

                # state -> shared (warp-local: each warp reads back its own rows)
                T.copy(S_f, S_s)
                # entering state -> Hb V-major [Dv, Dk]: S_s is already [Dv, Dk],
                # so this write is COALESCED (no transpose).
                for iv, ik in T.Parallel(block_V, D):
                    Hb[bb, i_t, bh, v0 + iv, ik] = S_s[iv, ik]

                # gemm1: uT[bV,BT] = S[bV,Dk] @ w0^T[Dk,BT]  (S as A, M=bV; w0 transpose_B)
                T.gemm(S_s, w0_s, uT_f, transpose_B=True, clear_accum=True)
                # u = u0 - uT^T (u0 is [BT,bV], uT is [bV,BT])
                for iv, i in T.Parallel(block_V, BT):
                    uT_f[iv, i] = u0_s[i, iv].astype(acc) - uT_f[iv, i]
                T.copy(uT_f, uT_s)
                # Vnew V-major [Dv, BT]: uT_s is [Dv, BT], write COALESCED.
                for iv, i in T.Parallel(block_V, BT):
                    Vnew[bb, i_t, bh, v0 + iv, i] = uT_s[iv, i]

                # S = S * 2^g_last (per Dk column, broadcast over Dv rows)
                for iv, ik in T.Parallel(block_V, D):
                    S_f[iv, ik] = S_f[iv, ik] * T.exp2(glast_s[ik])
                # gemm2: S[bV,Dk] += uT[bV,BT] @ kg[BT,Dk]  (uT as A, M=bV; kg non-transposed B)
                T.gemm(uT_s, kg_s, S_f, use_ds_read_tr_b=True)

            if store_final_state:
                if state_v_first:
                    for iv, ik in T.Parallel(block_V, D):
                        HT[bb, bh, v0 + iv, ik] = S_f[iv, ik].astype(state_dtype)
                else:
                    for iv, ik in T.Parallel(block_V, D):
                        HT[bb, bh, ik, v0 + iv] = S_f[iv, ik].astype(state_dtype)

    return kernel


# =============================================================================
# Varlen kernels (cu_seqlens). B == 1. Workspace is chunk-indexed:
# [NT_total, CHUNK, H, ...], so K2 iterates each sequence's chunks by offset.
# =============================================================================
def _build_prepare_varlen(NT_total, T_total, H, D, input_dtype, scale, lower_bound,
                          threads=64):
    BT = CHUNK
    acc = "float32"
    inv_dtype = "float16"

    tok_shape = (T_total, H, D)
    beta_shape = (T_total, H)

    @T.prim_func
    def kernel(
        Q: T.Tensor(tok_shape, input_dtype),
        K: T.Tensor(tok_shape, input_dtype),
        G: T.Tensor(tok_shape, input_dtype),
        Beta: T.Tensor(beta_shape, input_dtype),
        A_log: T.Tensor((H,), "float32"),
        dt_bias: T.Tensor((H, D), "float32"),
        ChunkIdx: T.Tensor((NT_total, 2), "int32"),
        CuSeq: T.Tensor((NT_total + 1,), "int32"),  # padded; only first N+1 valid
        WS: T.Tensor((NT_total, BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((NT_total, H, D), "float32"),
        Aqk: T.Tensor((NT_total, BT, H, BT), input_dtype),
        Inv: T.Tensor((NT_total, BT, H, BT), input_dtype),
    ):
        with T.Kernel(NT_total, H, threads=threads) as (i_g, bh):
            i_n = ChunkIdx[i_g, 0]
            i_c = ChunkIdx[i_g, 1]
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            t0 = bos + i_c * BT

            q_s = T.alloc_shared((BT, D), input_dtype)
            k_s = T.alloc_shared((BT, D), input_dtype)
            g_s = T.alloc_shared((BT, D), acc)
            gc_s = T.alloc_shared((BT, D), acc)
            qdec_s = T.alloc_shared((BT, D), input_dtype)
            kdec_s = T.alloc_shared((BT, D), input_dtype)
            kinv_s = T.alloc_shared((BT, D), input_dtype)
            kres_s = T.alloc_shared((BT, D), input_dtype)
            beta_s = T.alloc_shared((BT,), acc)
            dtb_s = T.alloc_shared((D,), "float32")

            qf = T.alloc_fragment((BT, D), acc)
            kf = T.alloc_fragment((BT, D), acc)
            qn = T.alloc_fragment((BT,), acc)
            kn = T.alloc_fragment((BT,), acc)
            sq = T.alloc_fragment((BT, D), acc)
            L_f = T.alloc_fragment((BT, BT), acc)
            Mqk_f = T.alloc_fragment((BT, BT), acc)

            # masked load: rows beyond eos are zeroed
            for i, j in T.Parallel(BT, D):
                valid = t0 + i < eos
                q_s[i, j] = T.if_then_else(valid, Q[t0 + i, bh, j], T.cast(0, input_dtype))
                k_s[i, j] = T.if_then_else(valid, K[t0 + i, bh, j], T.cast(0, input_dtype))
                g_s[i, j] = T.if_then_else(valid, G[t0 + i, bh, j].astype(acc), 0.0)
            for i in T.Parallel(BT):
                beta_s[i] = T.if_then_else(t0 + i < eos,
                                           T.sigmoid(Beta[t0 + i, bh].astype(acc)), 0.0)
            T.copy(dt_bias[bh, :], dtb_s)

            T.copy(q_s, qf)
            for i, j in T.Parallel(BT, D):
                sq[i, j] = qf[i, j] * qf[i, j]
            T.reduce_sum(sq, qn, dim=1, clear=True)
            for i in T.Parallel(BT):
                qn[i] = T.rsqrt(qn[i] + 1e-6)
            T.copy(k_s, kf)
            for i, j in T.Parallel(BT, D):
                sq[i, j] = kf[i, j] * kf[i, j]
            T.reduce_sum(sq, kn, dim=1, clear=True)
            for i in T.Parallel(BT):
                kn[i] = T.rsqrt(kn[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                qf[i, j] = qf[i, j] * qn[i]
                kf[i, j] = kf[i, j] * kn[i]

            a_log_exp = T.exp2(A_log[bh].astype(acc) * RCP_LN2)
            for i, j in T.Parallel(BT, D):
                # padded rows (t0+i >= eos) must contribute 0 to the cumsum, so
                # zero the *activated* gate there (its activation is nonzero).
                gc_s[i, j] = T.if_then_else(
                    t0 + i < eos,
                    (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (g_s[i, j] + dtb_s[j])),
                    0.0)
            T.cumsum(gc_s, dim=0)
            for j in T.Parallel(D):
                Glast[i_g, bh, j] = gc_s[BT - 1, j]

            for i, j in T.Parallel(BT, D):
                e = T.exp2(gc_s[i, j])
                ei = T.exp2(-gc_s[i, j])
                el = T.exp2(gc_s[BT - 1, j])
                qdec_s[i, j] = (qf[i, j] * e * scale).astype(input_dtype)
                kdec_s[i, j] = (kf[i, j] * e).astype(input_dtype)
                kinv_s[i, j] = (kf[i, j] * ei).astype(input_dtype)
                kres_s[i, j] = (kf[i, j] * ei * el).astype(input_dtype)

            T.gemm(kdec_s, kinv_s, L_f, transpose_B=True, clear_accum=True)
            T.gemm(qdec_s, kinv_s, Mqk_f, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(BT, BT):
                L_f[i, j] = T.if_then_else(i > j, L_f[i, j] * beta_s[i], 0.0)
                Mqk_f[i, j] = T.if_then_else(i >= j, Mqk_f[i, j], 0.0)
            T.copy(Mqk_f, Aqk[i_g, :, bh, :])

            L_s = T.alloc_shared((BT, BT), inv_dtype)
            INV_s = T.alloc_shared((BT, BT), inv_dtype)
            L2_s = T.alloc_shared((BT, BT), inv_dtype)
            tmp_f = T.alloc_fragment((BT, BT), acc)
            for i, j in T.Parallel(BT, BT):
                L_s[i, j] = L_f[i, j].astype(inv_dtype)
                INV_s[i, j] = (T.if_then_else(i == j, 1.0, 0.0) - L_f[i, j]).astype(inv_dtype)
            T.gemm(L_s, L_s, tmp_f, clear_accum=True)
            T.copy(tmp_f, L2_s)
            T.gemm(INV_s, L2_s, tmp_f, clear_accum=True)
            for i, j in T.Parallel(BT, BT):
                INV_s[i, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(inv_dtype)
            T.gemm(L2_s, L2_s, tmp_f, clear_accum=True)
            T.copy(tmp_f, L_s)
            T.gemm(INV_s, L_s, tmp_f, clear_accum=True)
            for i, j in T.Parallel(BT, BT):
                INV_s[i, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(inv_dtype)
            T.gemm(L_s, L_s, tmp_f, clear_accum=True)
            T.copy(tmp_f, L2_s)
            T.gemm(INV_s, L2_s, tmp_f, clear_accum=True)
            for i, j in T.Parallel(BT, BT):
                Inv[i_g, i, bh, j] = (INV_s[i, j].astype(acc) + tmp_f[i, j]).astype(input_dtype)

            for i, j in T.Parallel(BT, D):
                WS[i_g, i, bh, j] = kdec_s[i, j]
                WS[i_g, i, bh, D + j] = qdec_s[i, j]
                WS[i_g, i, bh, 2 * D + j] = kres_s[i, j]

    return kernel


def _build_recurrence_varlen(N, T_total, NT_total, H, D, input_dtype, state_dtype, scale,
                             use_initial_state, store_final_state, state_v_first,
                             threads=256, block_V=64, chunk_size=CHUNK):
    BT = chunk_size
    acc = "float32"

    @T.prim_func
    def kernel(
        WS: T.Tensor((NT_total, BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((NT_total, H, D), "float32"),
        Aqk: T.Tensor((NT_total, BT, H, BT), input_dtype),
        Inv: T.Tensor((NT_total, BT, H, BT), input_dtype),
        V: T.Tensor((T_total, H, D), input_dtype),
        Beta: T.Tensor((T_total, H), input_dtype),
        CuSeq: T.Tensor((N + 1,), "int32"),
        ChunkOff: T.Tensor((N + 1,), "int32"),   # global chunk start per seq
        H0: T.Tensor((N, H, D, D), state_dtype),
        O: T.Tensor((T_total, H, D), input_dtype),
        HT: T.Tensor((N, H, D, D), state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), N * H, threads=threads) as (i_v, i_nh):
            i_n, bh = i_nh // H, i_nh % H
            v0 = i_v * block_V
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            gc0 = ChunkOff[i_n]
            ncn = ChunkOff[i_n + 1] - gc0

            S_f = T.alloc_fragment((D, block_V), acc)
            S_s = T.alloc_shared((D, block_V), input_dtype)
            w_s = T.alloc_shared((BT, D), input_dtype)
            qg_s = T.alloc_shared((BT, D), input_dtype)
            kg_s = T.alloc_shared((BT, D), input_dtype)
            aqk_s = T.alloc_shared((BT, BT), input_dtype)
            inv_s = T.alloc_shared((BT, BT), input_dtype)
            v_s = T.alloc_shared((BT, block_V), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            beta_s = T.alloc_shared((BT,), acc)
            vb_f = T.alloc_fragment((BT, block_V), acc)
            vb_s = T.alloc_shared((BT, block_V), input_dtype)
            u_f = T.alloc_fragment((BT, block_V), acc)
            u_s = T.alloc_shared((BT, block_V), input_dtype)
            o_f = T.alloc_fragment((BT, block_V), acc)

            if use_initial_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[i_n, bh, v0 + iv, ik].astype(acc)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[i_n, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            for c in T.Pipelined(ncn, num_stages=1):
                i_g = gc0 + c
                t0 = bos + c * BT
                T.copy(WS[i_g, :, bh, 0:D], w_s)
                T.copy(WS[i_g, :, bh, D:2 * D], qg_s)
                T.copy(WS[i_g, :, bh, 2 * D:3 * D], kg_s)
                T.copy(Aqk[i_g, :, bh, :], aqk_s)
                T.copy(Inv[i_g, :, bh, :], inv_s)
                T.copy(Glast[i_g, bh, :], glast_s)
                for i, j in T.Parallel(BT, block_V):
                    v_s[i, j] = T.if_then_else(t0 + i < eos, V[t0 + i, bh, v0 + j],
                                               T.cast(0, input_dtype))
                for i in T.Parallel(BT):
                    beta_s[i] = T.if_then_else(t0 + i < eos,
                                               T.sigmoid(Beta[t0 + i, bh].astype(acc)), 0.0)

                T.copy(S_f, S_s)
                T.gemm(w_s, S_s, vb_f, clear_accum=True)
                for i, j in T.Parallel(BT, block_V):
                    vb_f[i, j] = (v_s[i, j].astype(acc) - vb_f[i, j]) * beta_s[i]
                T.copy(vb_f, vb_s)
                T.gemm(inv_s, vb_s, u_f, clear_accum=True)
                T.copy(u_f, u_s)
                T.gemm(qg_s, S_s, o_f, clear_accum=True)
                T.gemm(aqk_s, u_s, o_f)
                for i, j in T.Parallel(BT, block_V):
                    if t0 + i < eos:
                        O[t0 + i, bh, v0 + j] = o_f[i, j].astype(input_dtype)
                for ik, iv in T.Parallel(D, block_V):
                    S_f[ik, iv] = S_f[ik, iv] * T.exp2(glast_s[ik])
                T.gemm(kg_s, u_s, S_f, transpose_A=True)

            if store_final_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[i_n, bh, v0 + iv, ik] = S_f[ik, iv].astype(state_dtype)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[i_n, bh, ik, v0 + iv] = S_f[ik, iv].astype(state_dtype)

    return kernel


# =============================================================================
# VARLEN weight-update (WU / distributed-inverse) pipeline — the varlen twin of
# the fixed-length _build_wu / _build_scan_wu_* / _build_output. Ports the
# recompute_w_u trick (u = u0 - w0@S, u0/w0 S-independent) to packed sequences:
# u0/w0 are chunk-parallel; the serial scan iterates each sequence's own chunks
# via ChunkOff; output is fully parallel. Chunk-first workspace [NT_total,BT,H,*].
# =============================================================================
def _build_wu_varlen(NT_total, T_total, H, D, input_dtype, scale,
                     threads=256, chunk_size=64):
    """K2w varlen: u0 = INV @ (v*beta), w0 = INV @ (kdec*beta). Fully parallel,
    grid (NT_total, H); one chunk (BT rows) per program. kdec = KN * exp2(GC)
    recomputed from KN/GC. Ragged tails (t0+i >= eos) zeroed."""
    BT = chunk_size
    acc = "float32"
    pad = (NT_total, BT, H, D)

    @T.prim_func
    def kernel(
        KN: T.Tensor(pad, input_dtype),
        GC: T.Tensor(pad, "float32"),
        Inv: T.Tensor((NT_total, BT, H, BT), input_dtype),
        V: T.Tensor((T_total, H, D), input_dtype),
        Beta: T.Tensor((T_total, H), input_dtype),
        ChunkIdx: T.Tensor((NT_total, 2), "int32"),
        CuSeq: T.Tensor((NT_total + 1,), "int32"),
        U0: T.Tensor(pad, input_dtype),
        W0: T.Tensor(pad, input_dtype),
    ):
        with T.Kernel(NT_total, H, threads=threads) as (i_g, bh):
            i_n = ChunkIdx[i_g, 0]
            i_c = ChunkIdx[i_g, 1]
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            t0 = bos + i_c * BT

            inv_s = T.alloc_shared((BT, BT), input_dtype)
            # ONE [BT,D] shared buffer, reused for vb (→u0) then kb (→w0). Serializing
            # the two GEMMs to share this buffer halves the WS-operand LDS (40KB→24KB),
            # lifting occupancy 34%→55% and cutting wu ~25% (measured); wu is occupancy/
            # memory-bound (VALU ~25%), so the serialization cost is fully hidden.
            buf = T.alloc_shared((BT, D), input_dtype)
            beta_s = T.alloc_shared((BT,), acc)
            u0_f = T.alloc_fragment((BT, D), acc)
            w0_f = T.alloc_fragment((BT, D), acc)

            T.copy(Inv[i_g, :, bh, :], inv_s)
            for i in T.Parallel(BT):
                beta_s[i] = T.if_then_else(t0 + i < eos,
                                           T.sigmoid(Beta[t0 + i, bh].astype(acc)), 0.0)
            # u0 = INV @ (v*beta)
            for i, j in T.Parallel(BT, D):
                vb = T.if_then_else(t0 + i < eos, V[t0 + i, bh, j].astype(acc), 0.0)
                buf[i, j] = (vb * beta_s[i]).astype(input_dtype)
            T.gemm(inv_s, buf, u0_f, clear_accum=True)
            for i, j in T.Parallel(BT, D):
                U0[i_g, i, bh, j] = u0_f[i, j].astype(input_dtype)
            # w0 = INV @ (kdec*beta); kdec = KN * exp2(GC) (KN/GC are 0 on ragged tails)
            for i, j in T.Parallel(BT, D):
                kdec = KN[i_g, i, bh, j].astype(acc) * T.exp2(GC[i_g, i, bh, j])
                buf[i, j] = (kdec * beta_s[i]).astype(input_dtype)
            T.gemm(inv_s, buf, w0_f, clear_accum=True)
            for i, j in T.Parallel(BT, D):
                W0[i_g, i, bh, j] = w0_f[i, j].astype(input_dtype)

    return kernel


def _build_scan_wu_async_varlen(N, T_total, NT_total, H, D, input_dtype, state_dtype,
                                scale, use_initial_state, store_final_state,
                                state_v_first, threads=256, block_V=32, num_stages=1,
                                chunk_size=64, waves_per_eu=0, mfma32=False, dsread=False):
    """K2s varlen serial scan (WU): 2 loop-carried GEMMs per chunk
    (u = u0 - w0@S ; S = S*exp2(glast) + kg^T@u), iterating each sequence's own
    chunks via ChunkOff. Emits K-major Hb[NT_total,H,D,Dv] / Vnew[NT_total,BT,H,D]
    for the parallel output. u0 takes the gfx950 direct-to-LDS async load."""
    from tilelang.layout.swizzle import make_linear_layout
    BT = chunk_size
    acc = "float32"

    @T.prim_func
    def kernel(
        WS: T.Tensor((NT_total, BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((NT_total, H, D), "float32"),
        U0: T.Tensor((NT_total, BT, H, D), input_dtype),
        W0: T.Tensor((NT_total, BT, H, D), input_dtype),
        CuSeq: T.Tensor((N + 1,), "int32"),
        ChunkOff: T.Tensor((N + 1,), "int32"),
        H0: T.Tensor((N, H, D, D), state_dtype),
        Hb: T.Tensor((NT_total, H, D, D), input_dtype),
        Vnew: T.Tensor((NT_total, BT, H, D), input_dtype),
        HT: T.Tensor((N, H, D, D), state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), N * H, threads=threads) as (i_v, i_nh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            i_n, bh = i_nh // H, i_nh % H
            v0 = i_v * block_V
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            gc0 = ChunkOff[i_n]
            ncn = ChunkOff[i_n + 1] - gc0

            S_f = T.alloc_fragment((D, block_V), acc)
            S_s = T.alloc_shared((D, block_V), input_dtype)
            u0_s = T.alloc_shared((BT, block_V), input_dtype)
            w0_s = T.alloc_shared((BT, D), input_dtype)
            kg_s = T.alloc_shared((BT, D), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            u_f = T.alloc_fragment((BT, block_V), acc)
            u_s = T.alloc_shared((BT, block_V), input_dtype)

            T.annotate_layout({u0_s: make_linear_layout(u0_s)})

            if use_initial_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[i_n, bh, v0 + iv, ik].astype(acc)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        S_f[ik, iv] = H0[i_n, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            for c in T.Pipelined(ncn, num_stages=num_stages):
                i_g = gc0 + c
                T.copy(W0[i_g, :, bh, :], w0_s)
                T.async_copy(U0[i_g, :, bh, v0:v0 + block_V], u0_s, linear_lds=True)
                T.copy(Glast[i_g, bh, :], glast_s)
                T.copy(WS[i_g, :, bh, 0:D], kg_s)   # WU base packs kg at WS[0:D]

                T.copy(S_f, S_s)
                for ik, iv in T.Parallel(D, block_V):
                    Hb[i_g, bh, ik, v0 + iv] = S_s[ik, iv]

                _ms = (32, 32, 16) if (mfma32 and block_V % 32 == 0) else None
                T.gemm(w0_s, S_s, u_f, clear_accum=True, mfma_shape=_ms,
                       use_ds_read_tr_b=dsread)
                for i, j in T.Parallel(BT, block_V):
                    u_f[i, j] = u0_s[i, j].astype(acc) - u_f[i, j]
                T.copy(u_f, u_s)
                for i, j in T.Parallel(BT, block_V):
                    Vnew[i_g, i, bh, v0 + j] = u_s[i, j]

                for ik, iv in T.Parallel(D, block_V):
                    S_f[ik, iv] = S_f[ik, iv] * T.exp2(glast_s[ik])
                T.gemm(kg_s, u_s, S_f, transpose_A=True, mfma_shape=_ms)

            if store_final_state:
                if state_v_first:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[i_n, bh, v0 + iv, ik] = S_f[ik, iv].astype(state_dtype)
                else:
                    for ik, iv in T.Parallel(D, block_V):
                        HT[i_n, bh, ik, v0 + iv] = S_f[ik, iv].astype(state_dtype)

    return kernel


def _build_output_varlen(N, T_total, NT_total, H, D, input_dtype, scale,
                         threads=256, block_V=64, chunk_size=64, block_K=0,
                         num_stages=1, vmajor_hbv=False, recompute_qdec=False):
    """K2b varlen: fully-parallel output o = qdec@Hb + Aqk@Vnew. Grid
    (NT_total, ceildiv(D,bV), H). Ragged-tail writes guarded by eos.

    recompute_qdec=True (WU path): qdec = QN * exp2(GC) * scale is recomputed here
    from QN/GC (WS arg carries QN) so the base kernel can skip packing qdec.
    False: read qdec straight from WS[D:2D] (the full-pack fused path)."""
    BT = chunk_size
    acc = "float32"
    hb_shape = (NT_total, H, D, D)
    vnew_shape = (NT_total, H, D, BT) if vmajor_hbv else (NT_total, BT, H, D)
    use_ktile = block_K > 0
    ws_shape = (NT_total, BT, H, D) if recompute_qdec else (NT_total, BT, H, 3 * D)

    @T.prim_func
    def kernel(
        WS: T.Tensor(ws_shape, input_dtype),   # recompute_qdec: this is QN
        GC: T.Tensor((NT_total, BT, H, D), "float32"),   # used only when recompute_qdec
        Aqk: T.Tensor((NT_total, BT, H, BT), input_dtype),
        Hb: T.Tensor(hb_shape, input_dtype),
        Vnew: T.Tensor(vnew_shape, input_dtype),
        ChunkIdx: T.Tensor((NT_total, 2), "int32"),
        CuSeq: T.Tensor((NT_total + 1,), "int32"),
        O: T.Tensor((T_total, H, D), input_dtype),
    ):
        with T.Kernel(NT_total, T.ceildiv(D, block_V), H, threads=threads) as (i_g, i_v, bh):
            i_n = ChunkIdx[i_g, 0]
            i_c = ChunkIdx[i_g, 1]
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            t0 = bos + i_c * BT
            v0 = i_v * block_V

            aqk_s = T.alloc_shared((BT, BT), input_dtype)
            vnew_s = (T.alloc_shared((block_V, BT), input_dtype) if vmajor_hbv
                      else T.alloc_shared((BT, block_V), input_dtype))
            o_f = T.alloc_fragment((BT, block_V), acc)

            if use_ktile:
                BK = block_K
                qg_s = T.alloc_shared((BT, BK), input_dtype)
                hb_s = (T.alloc_shared((block_V, BK), input_dtype) if vmajor_hbv
                        else T.alloc_shared((BK, block_V), input_dtype))
                T.clear(o_f)
                for i_k in T.Pipelined(T.ceildiv(D, BK), num_stages=num_stages):
                    k0 = i_k * BK
                    if recompute_qdec:
                        for i, j in T.Parallel(BT, BK):
                            qg_s[i, j] = (WS[i_g, i, bh, k0 + j].astype(acc)
                                          * T.exp2(GC[i_g, i, bh, k0 + j]) * scale).astype(input_dtype)
                    else:
                        T.copy(WS[i_g, :, bh, D + k0:D + k0 + BK], qg_s)  # qdec at WS[D:2D]
                    if vmajor_hbv:
                        T.copy(Hb[i_g, bh, v0:v0 + block_V, k0:k0 + BK], hb_s)
                        T.gemm(qg_s, hb_s, o_f, transpose_B=True)
                    else:
                        T.copy(Hb[i_g, bh, k0:k0 + BK, v0:v0 + block_V], hb_s)
                        T.gemm(qg_s, hb_s, o_f)
            else:
                qg_s = T.alloc_shared((BT, D), input_dtype)
                hb_s = (T.alloc_shared((block_V, D), input_dtype) if vmajor_hbv
                        else T.alloc_shared((D, block_V), input_dtype))
                if recompute_qdec:
                    for i, j in T.Parallel(BT, D):
                        qg_s[i, j] = (WS[i_g, i, bh, j].astype(acc)
                                      * T.exp2(GC[i_g, i, bh, j]) * scale).astype(input_dtype)
                else:
                    T.copy(WS[i_g, :, bh, D:2 * D], qg_s)   # qdec = WS[D:2D]
                if vmajor_hbv:
                    T.copy(Hb[i_g, bh, v0:v0 + block_V, :], hb_s)
                    T.gemm(qg_s, hb_s, o_f, clear_accum=True, transpose_B=True)
                else:
                    T.copy(Hb[i_g, bh, :, v0:v0 + block_V], hb_s)
                    T.gemm(qg_s, hb_s, o_f, clear_accum=True)

            T.copy(Aqk[i_g, :, bh, :], aqk_s)
            if vmajor_hbv:
                T.copy(Vnew[i_g, bh, v0:v0 + block_V, :], vnew_s)
                T.gemm(aqk_s, vnew_s, o_f, transpose_B=True)
            else:
                T.copy(Vnew[i_g, :, bh, v0:v0 + block_V], vnew_s)
                T.gemm(aqk_s, vnew_s, o_f)
            for i, j in T.Parallel(BT, block_V):
                if t0 + i < eos:
                    O[t0 + i, bh, v0 + j] = o_f[i, j].astype(input_dtype)

    return kernel


def _build_scan_wu_reg_varlen(N, T_total, NT_total, H, D, input_dtype, state_dtype,
                              scale, use_initial_state, store_final_state,
                              state_v_first, threads=256, block_V=64, num_stages=1,
                              chunk_size=64, waves_per_eu=0, prefetch_w0=True):
    """Varlen V-major warp-local WU scan (twin of _build_scan_wu_reg). State S is
    V-major [block_V, Dk]; both scan GEMMs keep Dv on the MFMA M-side so the
    state round-trip is warp-local (no cross-warp barrier). Emits V-major
    Hb[NT_total,H,Dv,Dk] / Vnew[NT_total,H,Dv,BT], iterating each sequence's own
    chunks via ChunkOff. kg read from WS[2D:3D]; u0/kg take the async LDS path."""
    from tilelang.layout.swizzle import make_linear_layout
    BT = chunk_size
    acc = "float32"

    @T.prim_func
    def kernel(
        WS: T.Tensor((NT_total, BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((NT_total, H, D), "float32"),
        U0: T.Tensor((NT_total, BT, H, D), input_dtype),
        W0: T.Tensor((NT_total, BT, H, D), input_dtype),
        CuSeq: T.Tensor((N + 1,), "int32"),
        ChunkOff: T.Tensor((N + 1,), "int32"),
        H0: T.Tensor((N, H, D, D), state_dtype),
        Hb: T.Tensor((NT_total, H, D, D), input_dtype),   # [Dv, Dk]
        Vnew: T.Tensor((NT_total, H, D, BT), input_dtype),         # [Dv, BT]
        HT: T.Tensor((N, H, D, D), state_dtype),
    ):
        with T.Kernel(T.ceildiv(D, block_V), N * H, threads=threads) as (i_v, i_nh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            i_n, bh = i_nh // H, i_nh % H
            v0 = i_v * block_V
            gc0 = ChunkOff[i_n]
            ncn = ChunkOff[i_n + 1] - gc0

            S_f = T.alloc_fragment((block_V, D), acc)
            S_s = T.alloc_shared((block_V, D), input_dtype)
            w0_s = T.alloc_shared((BT, D), input_dtype)
            kg_s = T.alloc_shared((BT, D), input_dtype)
            u0_s = T.alloc_shared((BT, block_V), input_dtype)
            glast_s = T.alloc_shared((D,), "float32")
            uT_f = T.alloc_fragment((block_V, BT), acc)
            uT_s = T.alloc_shared((block_V, BT), input_dtype)
            NPT = (BT * D) // threads
            w0_r = T.alloc_local((NPT,), input_dtype) if prefetch_w0 else None

            T.annotate_layout({
                u0_s: make_linear_layout(u0_s),
                kg_s: make_linear_layout(kg_s),
            })

            if use_initial_state:
                if state_v_first:
                    for iv, ik in T.Parallel(block_V, D):
                        S_f[iv, ik] = H0[i_n, bh, v0 + iv, ik].astype(acc)
                else:
                    for iv, ik in T.Parallel(block_V, D):
                        S_f[iv, ik] = H0[i_n, bh, ik, v0 + iv].astype(acc)
            else:
                T.clear(S_f)

            if prefetch_w0:
                tid0 = T.get_thread_binding()
                for x in T.serial(NPT):
                    w0_r[x] = W0[gc0, (tid0 * NPT + x) // D, bh, (tid0 * NPT + x) % D]

            for c in T.Pipelined(ncn, num_stages=num_stages):
                i_g = gc0 + c
                if prefetch_w0:
                    tid = T.get_thread_binding()
                    for x in T.serial(NPT):
                        w0_s[(tid * NPT + x) // D, (tid * NPT + x) % D] = w0_r[x]
                else:
                    T.copy(W0[i_g, :, bh, :], w0_s)
                T.async_copy(U0[i_g, :, bh, v0:v0 + block_V], u0_s, linear_lds=True)
                T.async_copy(WS[i_g, :, bh, 0:D], kg_s, linear_lds=True)
                T.copy(Glast[i_g, bh, :], glast_s)
                if prefetch_w0:
                    if c + 1 < ncn:
                        tid = T.get_thread_binding()
                        for x in T.serial(NPT):
                            w0_r[x] = W0[gc0 + c + 1, (tid * NPT + x) // D,
                                         bh, (tid * NPT + x) % D]

                T.copy(S_f, S_s)
                for iv, ik in T.Parallel(block_V, D):
                    Hb[i_g, bh, v0 + iv, ik] = S_s[iv, ik]

                T.gemm(S_s, w0_s, uT_f, transpose_B=True, clear_accum=True)
                for iv, i in T.Parallel(block_V, BT):
                    uT_f[iv, i] = u0_s[i, iv].astype(acc) - uT_f[iv, i]
                T.copy(uT_f, uT_s)
                for iv, i in T.Parallel(block_V, BT):
                    Vnew[i_g, bh, v0 + iv, i] = uT_s[iv, i]

                for iv, ik in T.Parallel(block_V, D):
                    S_f[iv, ik] = S_f[iv, ik] * T.exp2(glast_s[ik])
                T.gemm(uT_s, kg_s, S_f, use_ds_read_tr_b=True)

            if store_final_state:
                if state_v_first:
                    for iv, ik in T.Parallel(block_V, D):
                        HT[i_n, bh, v0 + iv, ik] = S_f[iv, ik].astype(state_dtype)
                else:
                    for iv, ik in T.Parallel(block_V, D):
                        HT[i_n, bh, ik, v0 + iv] = S_f[iv, ik].astype(state_dtype)

    return kernel


# =============================================================================
# DECOUPLED chunk=64 VARLEN pipeline (4 kernels): base -> A-matrix -> inverse
# -> recurrence_varlen(chunk_size=64). Same decomposition as the fixed-length
# c64 pipeline, but the workspace is chunk-first [NT_total, 64, H, ...] and the
# base kernel resolves per-chunk (bos, eos) from ChunkIdx/CuSeq for masking.
# =============================================================================
def _build_base_c64_varlen(NT_total, T_total, H, D, input_dtype, gate_dtype, scale,
                           lower_bound, threads=256, chunk_size=64, gc_pad=4,
                           cumsum_matmul=True, waves_per_eu=3,
                           pack_ws=True, pack_kg=False,
                           gather=False, n_group=0, masked=True):
    """Stage 1 (varlen): L2-norm q/k, activate+cumsum gate, pack workspace.
    Grid (NT_total, H). Emits QN/KN/GC/BetaS for the A-matrix stage and
    WS(kdec,qdec,kres)+Glast for the recurrence, all chunk-first.

    gather=True: grid is (n_group, H); the real chunk id is read from a gather
    list `ChunkGather[bid]` (one scalar load per workgroup). Lets the driver run
    two launches over disjoint chunk subsets (full vs ragged).
    masked=False (full chunks only): loads q/k/g via a region T.copy with NO
    per-element bounds predicate, so the loads vectorize (SALU ~2x lower, ~17%
    faster base). Only valid when every row is in-bounds (full chunks). masked=True
    keeps the element-wise if_then_else path for ragged tail chunks.

    cumsum_matmul=True (default): chunk cumsum via gc = tril_ones @ g_act (MFMA)."""
    BT = chunk_size
    acc = "float32"
    PD = D + gc_pad
    tok_shape = (T_total, H, D)
    pad = (NT_total, BT, H, D)
    grid0 = n_group if gather else NT_total

    @T.prim_func
    def kernel(
        Q: T.Tensor(tok_shape, input_dtype),
        K: T.Tensor(tok_shape, input_dtype),
        G: T.Tensor(tok_shape, input_dtype),
        Beta: T.Tensor((T_total, H), input_dtype),
        A_log: T.Tensor((H,), "float32"),
        dt_bias: T.Tensor((H, D), "float32"),
        ChunkIdx: T.Tensor((NT_total, 2), "int32"),
        CuSeq: T.Tensor((NT_total + 1,), "int32"),
        ChunkGather: T.Tensor((grid0,), "int32"),
        QN: T.Tensor(pad, input_dtype),
        KN: T.Tensor(pad, input_dtype),
        GC: T.Tensor(pad, "float32"),
        BetaS: T.Tensor((NT_total, BT, H), "float32"),
        WS: T.Tensor((NT_total, BT, H, 3 * D), input_dtype),
        Glast: T.Tensor((NT_total, H, D), "float32"),
    ):
        with T.Kernel(grid0, H, threads=threads) as (bid, bh):
            if waves_per_eu > 0:
                T.annotate_waves_per_eu(waves_per_eu)
            i_g = ChunkGather[bid] if gather else bid
            i_n = ChunkIdx[i_g, 0]
            i_c = ChunkIdx[i_g, 1]
            bos = CuSeq[i_n]
            eos = CuSeq[i_n + 1]
            t0 = bos + i_c * BT

            gcsh_s = T.alloc_shared((BT, D), "float32")
            dtb_f = T.alloc_fragment((D,), "float32")
            qf = T.alloc_fragment((BT, D), acc)
            kf = T.alloc_fragment((BT, D), acc)
            gf = T.alloc_fragment((BT, D), acc)
            nrm = T.alloc_fragment((BT,), acc)
            sq = T.alloc_fragment((BT, D), acc)
            if cumsum_matmul:
                gc_f = T.alloc_fragment((BT, D), acc)
                ga_s = T.alloc_shared((BT, D), input_dtype)
                tri_s = T.alloc_shared((BT, BT), input_dtype)
            else:
                gc_s = T.alloc_shared((BT, PD), gate_dtype)

            if masked:
                for i, j in T.Parallel(BT, D):
                    valid = t0 + i < eos
                    qf[i, j] = T.if_then_else(valid, Q[t0 + i, bh, j].astype(acc), 0.0)
                    kf[i, j] = T.if_then_else(valid, K[t0 + i, bh, j].astype(acc), 0.0)
                    gf[i, j] = T.if_then_else(valid, G[t0 + i, bh, j].astype(acc), 0.0)
                for i in T.Parallel(BT):
                    BetaS[i_g, i, bh] = T.if_then_else(
                        t0 + i < eos, T.sigmoid(Beta[t0 + i, bh].astype(acc)), 0.0)
            else:
                # FULL chunk: all BT rows in-bounds -> region copy, no predicate,
                # so the loads vectorize (the SALU/perf win).
                q_s = T.alloc_shared((BT, D), input_dtype)
                k_s = T.alloc_shared((BT, D), input_dtype)
                gg_s = T.alloc_shared((BT, D), input_dtype)
                T.copy(Q[t0:t0 + BT, bh, :], q_s)
                T.copy(K[t0:t0 + BT, bh, :], k_s)
                T.copy(G[t0:t0 + BT, bh, :], gg_s)
                for i, j in T.Parallel(BT, D):
                    qf[i, j] = q_s[i, j].astype(acc)
                    kf[i, j] = k_s[i, j].astype(acc)
                    gf[i, j] = gg_s[i, j].astype(acc)
                for i in T.Parallel(BT):
                    BetaS[i_g, i, bh] = T.sigmoid(Beta[t0 + i, bh].astype(acc))
            for j in T.Parallel(D):
                dtb_f[j] = dt_bias[bh, j]

            for i, j in T.Parallel(BT, D):
                sq[i, j] = qf[i, j] * qf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                qf[i, j] = qf[i, j] * nrm[i]
            for i, j in T.Parallel(BT, D):
                sq[i, j] = kf[i, j] * kf[i, j]
            T.reduce_sum(sq, nrm, dim=1, clear=True)
            for i in T.Parallel(BT):
                nrm[i] = T.rsqrt(nrm[i] + 1e-6)
            for i, j in T.Parallel(BT, D):
                kf[i, j] = kf[i, j] * nrm[i]

            a_log_exp = T.exp2(A_log[bh].astype(acc) * RCP_LN2)
            if masked:
                for i, j in T.Parallel(BT, D):
                    gf[i, j] = T.if_then_else(
                        t0 + i < eos,
                        (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (gf[i, j] + dtb_f[j])),
                        0.0)
            else:
                for i, j in T.Parallel(BT, D):
                    gf[i, j] = (lower_bound * RCP_LN2) * T.sigmoid(a_log_exp * (gf[i, j] + dtb_f[j]))

            if cumsum_matmul:
                for i, j in T.Parallel(BT, BT):
                    tri_s[i, j] = T.cast(T.if_then_else(i >= j, 1.0, 0.0), input_dtype)
                for i, j in T.Parallel(BT, D):
                    ga_s[i, j] = gf[i, j].astype(input_dtype)
                T.gemm(tri_s, ga_s, gc_f, clear_accum=True)
                T.copy(gc_f, gcsh_s)
            else:
                for i, j in T.Parallel(BT, D):
                    gc_s[i, j] = gf[i, j]
                T.cumsum(gc_s, dim=0)
                for i, j in T.Parallel(BT, D):
                    gcsh_s[i, j] = gc_s[i, j]

            for j in T.Parallel(D):
                Glast[i_g, bh, j] = gcsh_s[BT - 1, j]

            for i, j in T.Parallel(BT, D):
                gc = gcsh_s[i, j]
                QN[i_g, i, bh, j] = qf[i, j].astype(input_dtype)
                KN[i_g, i, bh, j] = kf[i, j].astype(input_dtype)
                GC[i_g, i, bh, j] = gc
                if pack_ws:
                    # Full 3xD decayed pack (kdec/qdec/kres) for pipelines that read
                    # WS directly (the fused-recurrence varlen path).
                    e = T.exp2(gc)
                    WS[i_g, i, bh, j] = (kf[i, j] * e).astype(input_dtype)              # w=kdec
                    WS[i_g, i, bh, D + j] = (qf[i, j] * e * scale).astype(input_dtype)  # qg=qdec
                    WS[i_g, i, bh, 2 * D + j] = (kf[i, j] * T.exp2(gcsh_s[BT - 1, j] - gc)).astype(input_dtype)  # kg
                elif pack_kg:
                    # WU path: emit ONLY kg into WS[0:D] so the serial scan reads it
                    # instead of recomputing on the critical path; kdec/qdec are
                    # recomputed downstream (wu from KN/GC, output from QN/GC).
                    WS[i_g, i, bh, j] = (kf[i, j] * T.exp2(gcsh_s[BT - 1, j] - gc)).astype(input_dtype)  # kg

    return kernel


def _build_amatrix_c64_row_varlen(NT_total, H, D, input_dtype, scale,
                                  chunk_size=64, threads=256):
    """Stage 2 (varlen, wide): one full 16x64 destination block-ROW per program
    (4 warps @ 256 threads), escaping the 64-thread pin. Grid (NT_total, NS, H)."""
    BT = chunk_size
    BC = 16
    NS = BT // BC
    acc = "float32"
    pad = (NT_total, BT, H, D)
    mat = (NT_total, BT, H, BT)

    @T.prim_func
    def kernel(
        QN: T.Tensor(pad, input_dtype),
        KN: T.Tensor(pad, input_dtype),
        GC: T.Tensor(pad, "float32"),
        BetaS: T.Tensor((NT_total, BT, H), "float32"),
        Aqk: T.Tensor(mat, input_dtype),
        Lm: T.Tensor(mat, input_dtype),
    ):
        with T.Kernel(NT_total, NS, H, threads=threads) as (i_g, si, bh):
            gr = si * BC
            q_rel = T.alloc_shared((BC, D), input_dtype)
            k_rel = T.alloc_shared((BC, D), input_dtype)
            k_allT = T.alloc_shared((BT, D), input_dtype)
            aqk_f = T.alloc_fragment((BC, BT), acc)
            l_f = T.alloc_fragment((BC, BT), acc)
            gn = T.alloc_shared((D,), "float32")
            for j in T.Parallel(D):
                gn[j] = GC[i_g, gr, bh, j]
            for i, j in T.Parallel(BC, D):
                e = T.exp2(GC[i_g, gr + i, bh, j] - gn[j])
                q_rel[i, j] = (QN[i_g, gr + i, bh, j].astype(acc) * e).astype(input_dtype)
                k_rel[i, j] = (KN[i_g, gr + i, bh, j].astype(acc) * e).astype(input_dtype)
            for r, j in T.Parallel(BT, D):
                k_allT[r, j] = (KN[i_g, r, bh, j].astype(acc)
                                * T.exp2(gn[j] - GC[i_g, r, bh, j])).astype(input_dtype)
            T.gemm(q_rel, k_allT, aqk_f, transpose_B=True, clear_accum=True)
            T.gemm(k_rel, k_allT, l_f, transpose_B=True, clear_accum=True)
            bs = T.alloc_shared((BC,), "float32")
            for i in T.Parallel(BC):
                bs[i] = BetaS[i_g, gr + i, bh]
            for i, c in T.Parallel(BC, BT):
                grow = gr + i
                Aqk[i_g, gr + i, bh, c] = T.if_then_else(
                    c <= grow, (aqk_f[i, c] * scale).astype(input_dtype), T.cast(0, input_dtype))
                Lm[i_g, gr + i, bh, c] = T.if_then_else(
                    c < grow, (l_f[i, c] * bs[i]).astype(input_dtype), T.cast(0, input_dtype))

    return kernel


def _build_inverse_c64_varlen(NT_total, H, D, input_dtype, chunk_size=64, threads=64):
    """Stage 3 (varlen): (I+L)^{-1} via block forward-substitution. Grid
    (NT_total, H). Chunk-first workspace indexed by i_g."""
    BT = chunk_size
    BC = 16
    NS = BT // BC
    acc = "float32"
    inv_dtype = "float16"
    mat = (NT_total, BT, H, BT)

    @T.prim_func
    def kernel(
        Lm: T.Tensor(mat, input_dtype),
        Inv: T.Tensor(mat, input_dtype),
    ):
        with T.Kernel(NT_total, H, threads=threads) as (i_g, bh):
            L_sh = T.alloc_shared((BT, BT), acc)
            Ai_sh = T.alloc_shared((BT, BT), inv_dtype)
            La = T.alloc_shared((BC, BC), inv_dtype)
            Lb = T.alloc_shared((BC, BC), inv_dtype)
            Lc = T.alloc_shared((BC, BC), inv_dtype)
            acc16 = T.alloc_fragment((BC, BC), acc)
            sm16 = T.alloc_shared((BC, BC), inv_dtype)
            for i, j in T.Parallel(BT, BT):
                L_sh[i, j] = Lm[i_g, i, bh, j].astype(acc)
            for s in range(NS):
                r0 = s * BC
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = L_sh[r0 + a, r0 + b].astype(inv_dtype)
                    Lb[a, b] = (T.if_then_else(a == b, 1.0, 0.0) - L_sh[r0 + a, r0 + b]).astype(inv_dtype)
                T.gemm(La, La, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Lc[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, Lc, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Lb[a, b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                T.gemm(Lc, Lc, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    La[a, b] = acc16[a, b].astype(inv_dtype)
                T.gemm(Lb, La, acc16, clear_accum=True)
                for a, b in T.Parallel(BC, BC):
                    Ai_sh[r0 + a, r0 + b] = (Lb[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
            for si in range(1, NS):
                for sj in range(si):
                    for a, b in T.Parallel(BC, BC):
                        sm16[a, b] = T.cast(0, inv_dtype)
                    for m in range(sj, si):
                        for a, b in T.Parallel(BC, BC):
                            La[a, b] = L_sh[si * BC + a, m * BC + b].astype(inv_dtype)
                            Lb[a, b] = Ai_sh[m * BC + a, sj * BC + b]
                        T.gemm(La, Lb, acc16, clear_accum=True)
                        for a, b in T.Parallel(BC, BC):
                            sm16[a, b] = (sm16[a, b].astype(acc) + acc16[a, b]).astype(inv_dtype)
                    for a, b in T.Parallel(BC, BC):
                        La[a, b] = Ai_sh[si * BC + a, si * BC + b]
                    T.gemm(La, sm16, acc16, clear_accum=True)
                    for a, b in T.Parallel(BC, BC):
                        Ai_sh[si * BC + a, sj * BC + b] = (-acc16[a, b]).astype(inv_dtype)
            for i, j in T.Parallel(BT, BT):
                Inv[i_g, i, bh, j] = T.if_then_else(i >= j, Ai_sh[i, j].astype(input_dtype),
                                                    T.cast(0, input_dtype))

    return kernel


def _prepare_varlen_index(cu_seqlens, device, chunk_size=CHUNK):
    """Returns (chunk_indices [NT_total,2] int32, chunk_offsets [N+1] int32,
    NT_total, full_ids [·] int32, ragged_ids [·] int32).

    full_ids/ragged_ids partition the global chunk ids (i_g in [0,NT_total)) into
    FULL chunks (all BT rows valid: (i_c+1)*BT <= seq_len) and RAGGED tail chunks
    (each seq's last chunk when seq_len % BT != 0). The base kernel's fast
    region-copy path processes full_ids without a bounds predicate; ragged_ids
    keep the element-wise masked path. #ragged <= N, so almost all chunks are full."""
    cs = cu_seqlens.tolist()
    N = len(cs) - 1
    chunk_idx = []
    offsets = [0]
    full_ids = []
    ragged_ids = []
    i_g = 0
    for n in range(N):
        seq_len = cs[n + 1] - cs[n]
        nc = (seq_len + chunk_size - 1) // chunk_size
        for c in range(nc):
            chunk_idx.append((n, c))
            if (c + 1) * chunk_size <= seq_len:
                full_ids.append(i_g)       # all BT rows valid -> no mask needed
            else:
                ragged_ids.append(i_g)     # partial tail chunk -> element-wise mask
            i_g += 1
        offsets.append(offsets[-1] + nc)
    NT_total = len(chunk_idx)
    assert len(full_ids) + len(ragged_ids) == NT_total  # disjoint + complete
    ci = torch.tensor(chunk_idx, dtype=torch.int32, device=device) if NT_total else \
        torch.zeros(0, 2, dtype=torch.int32, device=device)
    co = torch.tensor(offsets, dtype=torch.int32, device=device)
    fid = torch.tensor(full_ids, dtype=torch.int32, device=device) if full_ids else \
        torch.zeros(0, dtype=torch.int32, device=device)
    rid = torch.tensor(ragged_ids, dtype=torch.int32, device=device) if ragged_ids else \
        torch.zeros(0, dtype=torch.int32, device=device)
    return ci, co, NT_total, fid, rid


def flash_kda_fwd_varlen(
    q, k, v, g, beta, scale, A_log, dt_bias, lower_bound, cu_seqlens,
    initial_state=None, output_final_state=False, state_v_first=True,
    prep_cfg=None, rec_cfg=None, chunk_size=64, use_split64=True,
    use_wu=True, wu_cfg=None, out_cfg=None, base_cfg=None, amat_cfg=None,
    autotune=False,
):
    """Varlen FlashKDA forward. q,k,v,g: [1,T_total,H,D]; cu_seqlens: [N+1] int.

    Returns (out [1,T_total,H,D], final_state [N,H,D,D] or None).

    DEFAULT (chunk_size=64, use_wu=True): the distributed-inverse weight-update
    pipeline — a parallel K2w emits u0/w0, a thin 2-GEMM serial scan iterates each
    sequence's chunks, and a fully-parallel output kernel finishes. This is the
    varlen twin of the fixed-length fast path and the fastest option. rec_cfg tunes
    the scan (block_V/num_stages/threads/mfma32/scan_reg); wu_cfg the K2w; out_cfg
    the output. Pass autotune=True to pick the best config for the packed shape.

    Fallbacks: chunk_size=16 uses the monolithic prepare + fused recurrence;
    chunk_size=64 with use_wu=False uses the decoupled base->A-matrix->inverse->
    fused-recurrence pipeline. (use_wu is auto-disabled when chunk_size != 64.)
    """
    B, T_total, H, D = q.shape
    assert B == 1 and D == 128
    assert chunk_size in (16, 64)
    CS = chunk_size
    dtype = q.dtype
    dev = q.device
    idt = "bfloat16" if dtype == torch.bfloat16 else "float16"
    prep_cfg = prep_cfg or {}
    rec_cfg = rec_cfg or {}
    wu_cfg = wu_cfg or {}
    out_cfg = out_cfg or {}
    base_cfg = base_cfg or {}
    amat_cfg = amat_cfg or {}
    if autotune:
        # Pick the best WU config for this packed shape (cached per seqlens sig).
        seqs = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        best = _autotune_fwd_varlen(seqs, H, D, dtype, dev)
        rec_cfg = dict(best.get("rec_cfg", rec_cfg))
        wu_cfg = dict(best.get("wu_cfg", wu_cfg))
        out_cfg = dict(best.get("out_cfg", out_cfg))
        base_cfg = dict(best.get("base_cfg", base_cfg))
        amat_cfg = dict(best.get("amat_cfg", amat_cfg))
        use_wu = True
        CS = chunk_size = 64
    if use_wu and CS != 64:
        # WU requires the chunk=64 base decomposition (QN/KN/GC); a caller asking
        # for chunk=16 falls back to the monolithic path.
        use_wu = False
    if use_wu:
        # WU is the decoupled distributed-inverse path; it needs the base kernel's
        # QN/KN/GC (only produced by the split64 decomposition).
        use_split64 = True

    cu32 = cu_seqlens.to(torch.int32).to(dev)
    N = cu_seqlens.numel() - 1
    ci, co, NT_total, full_ids, ragged_ids = _prepare_varlen_index(cu_seqlens, dev, chunk_size=CS)

    q2 = q.reshape(T_total, H, D)
    k2 = k.reshape(T_total, H, D)
    g2 = g.reshape(T_total, H, D)
    v2 = v.reshape(T_total, H, D)
    beta2 = beta.reshape(T_total, H)

    ws = torch.empty(NT_total, CS, H, 3 * D, device=dev, dtype=dtype)
    glast = torch.empty(NT_total, H, D, device=dev, dtype=torch.float32)
    Aqk = torch.zeros(NT_total, CS, H, CS, device=dev, dtype=dtype)
    Inv = torch.zeros(NT_total, CS, H, CS, device=dev, dtype=dtype)

    # pad cu_seqlens for prepare's CuSeq indexing (needs N+1, allocate NT_total+1)
    cu_pad = torch.zeros(NT_total + 1, dtype=torch.int32, device=dev)
    cu_pad[:N + 1] = cu32

    if CS == 64 and use_split64:
        QN = torch.empty(NT_total, CS, H, D, device=dev, dtype=dtype)
        KN = torch.empty(NT_total, CS, H, D, device=dev, dtype=dtype)
        GC = torch.empty(NT_total, CS, H, D, device=dev, dtype=torch.float32)
        BetaS = torch.empty(NT_total, CS, H, device=dev, dtype=torch.float32)
        Lm = torch.zeros(NT_total, CS, H, CS, device=dev, dtype=dtype)
        base_cfg_eff = dict(base_cfg)
        if use_wu:
            # WU path: base emits ONLY kg into WS[0:D] and skips the 2xD kdec/qdec
            # writes (recomputed downstream) — relieves base's register pressure.
            base_cfg_eff.setdefault("pack_ws", False)
            base_cfg_eff.setdefault("pack_kg", True)
        amat = _compile_cached(
            ("amat64rowvl", NT_total, H, D, idt, scale, tuple(sorted(amat_cfg.items()))),
            _build_amatrix_c64_row_varlen, NT_total, H, D, idt, scale, **amat_cfg)
        invk = _compile_cached(
            ("inv64vl", NT_total, H, D, idt),
            _build_inverse_c64_varlen, NT_total, H, D, idt)
        n_full = int(full_ids.numel())
        n_ragged = int(ragged_ids.numel())
        if use_wu and n_full > 0:
            # Split base into a FULL fast path (region copy, no predicate ->
            # vectorized, ~17% faster) over full_ids, and a masked path over the
            # (few) ragged tail chunks. Two launches fill all NT_total chunks.
            base_full = _compile_cached(
                ("base64vl_full", NT_total, T_total, H, D, idt, scale, lower_bound,
                 n_full, tuple(sorted(base_cfg_eff.items()))),
                _build_base_c64_varlen, NT_total, T_total, H, D, idt, "float32", scale,
                lower_bound, gather=True, n_group=n_full, masked=False, **base_cfg_eff)
            base_full(q2, k2, g2, beta2, A_log, dt_bias, ci, cu_pad, full_ids,
                      QN, KN, GC, BetaS, ws, glast)
            if n_ragged > 0:
                base_rag = _compile_cached(
                    ("base64vl_rag", NT_total, T_total, H, D, idt, scale, lower_bound,
                     n_ragged, tuple(sorted(base_cfg_eff.items()))),
                    _build_base_c64_varlen, NT_total, T_total, H, D, idt, "float32", scale,
                    lower_bound, gather=True, n_group=n_ragged, masked=True, **base_cfg_eff)
                base_rag(q2, k2, g2, beta2, A_log, dt_bias, ci, cu_pad, ragged_ids,
                         QN, KN, GC, BetaS, ws, glast)
        else:
            # non-WU (or degenerate) path: single masked launch over all chunks.
            ident = torch.arange(NT_total, dtype=torch.int32, device=dev)
            base = _compile_cached(
                ("base64vl", NT_total, T_total, H, D, idt, scale, lower_bound,
                 tuple(sorted(base_cfg_eff.items()))),
                _build_base_c64_varlen, NT_total, T_total, H, D, idt, "float32", scale,
                lower_bound, **base_cfg_eff)
            base(q2, k2, g2, beta2, A_log, dt_bias, ci, cu_pad, ident, QN, KN, GC, BetaS, ws, glast)
        amat(QN, KN, GC, BetaS, Aqk, Lm)
        invk(Lm, Inv)
    else:
        prep = _compile_cached(
            ("prepvl", NT_total, T_total, H, D, idt, scale, lower_bound,
             tuple(sorted(prep_cfg.items()))),
            _build_prepare_varlen, NT_total, T_total, H, D, idt, scale, lower_bound, **prep_cfg)
        prep(q2, k2, g2, beta2, A_log, dt_bias, ci, cu_pad, ws, glast, Aqk, Inv)

    use_init = initial_state is not None
    store_final = output_final_state
    state_dtype = "float32"
    if use_init:
        state_dtype = "float32" if initial_state.dtype == torch.float32 else idt
    st_torch_dtype = torch.float32 if state_dtype == "float32" else dtype
    h0 = initial_state if use_init else torch.empty(N, H, D, D, device=dev, dtype=st_torch_dtype)
    ht = torch.empty(N, H, D, D, device=dev, dtype=st_torch_dtype)
    out = torch.empty(T_total, H, D, device=dev, dtype=dtype)

    if use_wu:
        # Distributed-inverse WU pipeline: K2w (u0/w0) -> thin serial scan -> output.
        scan_cfg = dict(rec_cfg)
        use_scan_reg = scan_cfg.pop("scan_reg", False)
        u0 = torch.empty(NT_total, CS, H, D, device=dev, dtype=dtype)
        w0 = torch.empty(NT_total, CS, H, D, device=dev, dtype=dtype)
        vmajor = use_scan_reg
        hb = torch.empty(NT_total, H, D, D, device=dev, dtype=dtype)
        vnew = (torch.empty(NT_total, H, D, CS, device=dev, dtype=dtype) if vmajor
                else torch.empty(NT_total, CS, H, D, device=dev, dtype=dtype))

        wuk = _compile_cached(
            ("wuvl", NT_total, T_total, H, D, idt, scale, tuple(sorted(wu_cfg.items()))),
            _build_wu_varlen, NT_total, T_total, H, D, idt, scale, **wu_cfg)
        wuk(KN, GC, Inv, v2, beta2, ci, cu_pad, u0, w0)

        scan_builder = _build_scan_wu_reg_varlen if use_scan_reg else _build_scan_wu_async_varlen
        scan_tag = "scanwuregvl" if use_scan_reg else "scanwuasyncvl"
        scan = _compile_cached(
            (scan_tag, N, T_total, NT_total, H, D, idt, state_dtype, scale, use_init,
             store_final, state_v_first, CS, tuple(sorted(scan_cfg.items()))),
            scan_builder, N, T_total, NT_total, H, D, idt, state_dtype, scale,
            use_init, store_final, state_v_first, chunk_size=CS, **scan_cfg)
        scan(ws, glast, u0, w0, cu32, co, h0, hb, vnew, ht)

        outk = _compile_cached(
            ("outkvl", N, T_total, NT_total, H, D, idt, scale, vmajor,
             tuple(sorted(out_cfg.items()))),
            _build_output_varlen, N, T_total, NT_total, H, D, idt, scale,
            chunk_size=CS, vmajor_hbv=vmajor, recompute_qdec=True, **out_cfg)
        outk(QN, GC, Aqk, hb, vnew, ci, cu_pad, out)   # QN in WS slot; qdec recomputed

        return out.reshape(1, T_total, H, D), (ht if store_final else None)

    rec = _compile_cached(
        ("recvl", N, T_total, NT_total, H, D, idt, state_dtype, scale, use_init,
         store_final, state_v_first, CS, tuple(sorted(rec_cfg.items()))),
        _build_recurrence_varlen, N, T_total, NT_total, H, D, idt, state_dtype, scale,
        use_init, store_final, state_v_first, chunk_size=CS, **rec_cfg)
    rec(ws, glast, Aqk, Inv, v2, beta2, cu32, co, h0, out, ht)

    return out.reshape(1, T_total, H, D), (ht if store_final else None)


# =============================================================================
# Autotuner: grid-search the c64 fwd pipeline knobs, cache the winner per shape.
#
# Triton autotunes tile/warp/stage counts per shape; TileLang used fixed configs.
# The residual ~1.1x gap to vLLM is per-step serial-chain latency, which is
# sensitive to the recurrence path (fused vs distributed-inverse WU), block_V
# (number of independent serial chains), num_stages, and the A-matrix thread
# count. This sweeps those and caches the best end-to-end config to JSON.
# =============================================================================
_AUTOTUNE_CACHE = {}
_AUTOTUNE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "autotune_cache.json")


def _autotune_space():
    """Candidate configs, ordered cheap-first. Each is kwargs for flash_kda_fwd's
    c64 path (use_split64 always True).

    The optimal block_V/threads/num_stages depends strongly on H (a wave-
    quantization effect: scan grid = (D/block_V, B*H) blocks, and wall-clock =
    waves x single-chain-time). Measured winners vs vLLM (T=8192, gfx950):
      non-WU: H96 bV64/th256/ns1=0.984x ; H64 bV16/th128/ns1=0.954x
      WU:     H96 bV32/th256/ns1=0.992x ; H64 bV32/th256/ns2=0.996x
    So the space MUST cover bV in {16,32,64} x threads {128,256} x ns {1,2} for
    BOTH paths — a single global default loses one H."""
    space = []
    for bV in (16, 32, 64):
        # distributed-inverse (WU) path: sweep block_V x threads x num_stages.
        # amat threads pinned to 256 (always best).
        for sth in (128, 256):
            # block_V=64 with only 128 threads (2 waves) overflows the scan's
            # per-wave register/LDS budget -> hipModuleLaunchKernel invalid
            # argument. This combo is never a winner; skip it so autotune (which
            # cannot recover from the async device error) can run cleanly.
            if bV >= 64 and sth == 128:
                continue
            for ns in (1, 2):
                # recompute_w_u threads: 512 is ~+15% on H64 but neutral/worse
                # on H96 (H-dependent), so sweep it rather than pin a default.
                for wu_th in (256, 512):
                    # scan mfma_shape=(32,32,16): v_mfma_f32_32x32x16_bf16 issues
                    # 4x fewer MFMA ops/tile. Measured bit-exact and ~+4% on the
                    # (latency-bound) serial scan. Only valid when N=block_V is a
                    # multiple of 32 AND threads=128 (M=64/N=32 gives 2 tiles, so
                    # 256 threads / 4 warps overflow the warp partition). Emit it
                    # as an extra candidate only for that eligible combo.
                    mfma_opts = (False, True) if (bV == 32 and sth == 128) else (False,)
                    for mfma32 in mfma_opts:
                        rec = {"block_V": bV, "num_stages": ns, "threads": sth}
                        if mfma32:
                            rec["mfma32"] = True
                        space.append({
                            "use_split64": True, "use_wu": True, "chunk_size": 64,
                            "rec_cfg": rec,
                            "amat_cfg": {"threads": 256},
                            # output kernel: bV32 measured ~+4-5% e2e over the bV64
                            # default (more parallel programs raise occupancy).
                            "out_cfg": {"block_V": 32},
                            "wu_cfg": {"threads": wu_th}})
                    # scan_reg (V-major warp-local scan): only at bV32/ns1 (its
                    # eligible/winning combo). Fewer cross-warp barriers; H-dependent
                    # win (H64 ~-2.6% e2e, H96 slight loss) so autotune picks per-H.
                    # Uses V-major Hb/Vnew + block_K=64 V-major output.
                    if bV == 32 and ns == 1 and sth == 256:
                        space.append({
                            "use_split64": True, "use_wu": True, "chunk_size": 64,
                            "rec_cfg": {"block_V": 32, "num_stages": 1,
                                        "threads": 256, "scan_reg": True},
                            "amat_cfg": {"threads": 256},
                            "out_cfg": {"block_V": 64, "block_K": 64},
                            "wu_cfg": {"threads": wu_th}})
        # fused K2 (non-WU) path: sweep block_V x threads x num_stages too —
        # H64's winner is bV16/th128/ns1, which a bV-only sweep would miss.
        for sth in (128, 256):
            for ns in (1, 2):
                # The fused recurrence at block_V=64 overflows its per-wave
                # register/LDS budget with either only 128 threads (2 waves) OR
                # num_stages=2 (double-buffered) -> hipModuleLaunchKernel invalid
                # argument, which poisons the device for the rest of autotune.
                # None of these are winners (fused H96 winner is bV64/ns1/th256);
                # skip them so autotune can run cleanly.
                if bV >= 64 and (sth == 128 or ns == 2):
                    continue
                space.append({
                    "use_split64": True, "use_wu": False, "chunk_size": 64,
                    "rec_cfg": {"block_V": bV, "num_stages": ns, "threads": sth},
                    "amat_cfg": {"threads": 256}})
    return space


def _autotune_fwd(B, T_len, H, D, dtype, dev, warmup=15, iters=60, verbose=False):
    key = f"B{B}_T{T_len}_H{H}_D{D}_{str(dtype).split('.')[-1]}"
    if key in _AUTOTUNE_CACHE:
        return _AUTOTUNE_CACHE[key]
    if not _AUTOTUNE_CACHE and os.path.exists(_AUTOTUNE_FILE):
        try:
            with open(_AUTOTUNE_FILE) as f:
                _AUTOTUNE_CACHE.update(json.load(f))
        except (json.JSONDecodeError, OSError):
            pass
    if key in _AUTOTUNE_CACHE:
        return _AUTOTUNE_CACHE[key]

    from reference import make_inputs
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T_len, H, D, seed=0)
    h0 = torch.zeros(B, H, D, D, device=dev, dtype=torch.float32)

    def timed(cfg):
        def call():
            flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                          initial_state=h0, output_final_state=True, **cfg)
        for _ in range(warmup):
            call()
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s[i].record(); call(); e[i].record()
        torch.cuda.synchronize()
        return sorted(a.elapsed_time(b) for a, b in zip(s, e))[0]

    # --- orthogonal-axis probes (base + output kernels) ---
    # base_cfg (threads x waves_per_eu) and out_cfg threads each affect only ONE
    # kernel and are independent of the rec/wu/amat knobs, so probe each ONCE
    # against a representative config instead of cross-multiplying into the whole
    # space (which would blow it up multiplicatively). All three optima drift
    # with machine load (base wpe: round7=3, later=0; base threads 256->128
    # ~+11%; output threads 256->512 ~+10%), so they must be tuned, not pinned.
    probe = {"use_split64": True, "use_wu": True, "chunk_size": 64,
             "rec_cfg": {"block_V": 32, "num_stages": 1, "threads": 256},
             "amat_cfg": {"threads": 256}, "out_cfg": {"block_V": 32}}
    # base: joint (threads, waves_per_eu) — they interact only weakly but the
    # joint sweep is cheap (2x3=6 points) and captures the real optimum.
    best_base, best_base_t = {"threads": 256, "waves_per_eu": 0}, float("inf")
    for bth in (128, 256):
        for wpe in (0, 2, 3):
            try:
                t = timed({**probe, "base_cfg": {"threads": bth, "waves_per_eu": wpe}})
            except Exception:
                continue
            if verbose:
                print(f"  [base probe] threads={bth} wpe={wpe} -> {t:.3f} ms")
            if t < best_base_t:
                best_base, best_base_t = {"threads": bth, "waves_per_eu": wpe}, t
    base_cfg_tuned = dict(best_base)
    # output kernel variant probe: single-block (bV32/threads) vs K-tiled
    # (bV64/block_K/T.Pipelined, mirroring Triton's chunk_gla i_k loop). The
    # K-tile shrinks per-program shared tiles so bV64 fits and loads overlap
    # MFMA — measured ~1.2-1.3x on the output kernel, bit-exact vs fp64 gold.
    out_candidates = [
        {"block_V": 32, "threads": 256},
        {"block_V": 32, "threads": 512},
        {"block_V": 64, "block_K": 64, "threads": 256, "num_stages": 1},
        {"block_V": 64, "block_K": 128, "threads": 256, "num_stages": 1},
    ]
    out_cfg_tuned, best_out_t = {"block_V": 32, "threads": 256}, float("inf")
    for oc in out_candidates:
        try:
            t = timed({**probe, "base_cfg": dict(base_cfg_tuned), "out_cfg": dict(oc)})
        except Exception:
            continue
        if verbose:
            print(f"  [out probe] {oc} -> {t:.3f} ms")
        if t < best_out_t:
            out_cfg_tuned, best_out_t = dict(oc), t

    best_cfg, best_t = None, float("inf")
    # Also track the best config WITHIN each path (WU vs non-WU) so callers that
    # want a specific path (e.g. the bench comparing both) still get that path's
    # optimum, not just the global winner.
    best_wu, best_wu_t = None, float("inf")
    best_nonwu, best_nonwu_t = None, float("inf")
    for cfg in _autotune_space():
        cfg = {**cfg, "base_cfg": dict(base_cfg_tuned)}
        if cfg.get("use_wu"):
            cfg["out_cfg"] = dict(out_cfg_tuned)
        try:
            t = timed(cfg)
        except Exception:
            continue
        if verbose:
            print(f"  {cfg}  -> {t:.3f} ms")
        if t < best_t:
            best_cfg, best_t = cfg, t
        if cfg.get("use_wu"):
            if t < best_wu_t:
                best_wu, best_wu_t = cfg, t
        else:
            if t < best_nonwu_t:
                best_nonwu, best_nonwu_t = cfg, t
    if best_cfg is None:
        best_cfg = {"use_split64": True, "use_wu": False, "chunk_size": 64}
    _AUTOTUNE_CACHE[key] = best_cfg
    if best_wu is not None:
        _AUTOTUNE_CACHE[key + "__wu"] = best_wu
    if best_nonwu is not None:
        _AUTOTUNE_CACHE[key + "__nonwu"] = best_nonwu
    try:
        with open(_AUTOTUNE_FILE, "w") as f:
            json.dump(_AUTOTUNE_CACHE, f, indent=2)
    except OSError:
        pass
    return best_cfg


def _autotune_fwd_varlen(seqs, H, D, dtype, dev, warmup=15, iters=60, verbose=False):
    """Autotune the varlen WU pipeline for a given seqlens signature. Mirrors
    _autotune_fwd: orthogonal probes for the base (threads x waves_per_eu) and
    A-matrix (threads) kernels — the two biggest varlen stages — then a scan
    sweep with the tuned base/amat/output injected. Caches the winner under a key
    keyed on (N, T_total, H, D, dtype) so repeat calls with the same packed shape
    hit the cache."""
    N = len(seqs)
    T_total = sum(seqs)
    key = f"VL_N{N}_T{T_total}_H{H}_D{D}_{str(dtype).split('.')[-1]}"
    if key in _AUTOTUNE_CACHE:
        return _AUTOTUNE_CACHE[key]
    if not _AUTOTUNE_CACHE and os.path.exists(_AUTOTUNE_FILE):
        try:
            with open(_AUTOTUNE_FILE) as f:
                _AUTOTUNE_CACHE.update(json.load(f))
        except (json.JSONDecodeError, OSError):
            pass
    if key in _AUTOTUNE_CACHE:
        return _AUTOTUNE_CACHE[key]

    from reference import make_inputs
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(1, T_total, H, D, seed=0)
    cu = torch.tensor([0] + torch.tensor(seqs).cumsum(0).tolist(),
                      dtype=torch.long, device=dev)
    h0 = torch.zeros(N, H, D, D, device=dev, dtype=torch.float32)

    def timed(rec_cfg, wu_cfg, out_cfg, base_cfg=None, amat_cfg=None):
        def call():
            flash_kda_fwd_varlen(q, k, v, g, beta, scale, A_log, dt_bias, lb, cu,
                                 initial_state=h0, output_final_state=True,
                                 chunk_size=64, use_split64=True, use_wu=True,
                                 rec_cfg=dict(rec_cfg), wu_cfg=dict(wu_cfg),
                                 out_cfg=dict(out_cfg),
                                 base_cfg=dict(base_cfg or {}),
                                 amat_cfg=dict(amat_cfg or {}))
        for _ in range(warmup):
            call()
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s[i].record(); call(); e[i].record()
        torch.cuda.synchronize()
        return sorted(a.elapsed_time(b) for a, b in zip(s, e))[0]

    # The base (preprocess) and A-matrix kernels are the two biggest varlen stages
    # (~25% + ~22% by rocprof) and each affects only ONE kernel, so probe them
    # orthogonally against a representative scan config, then inject the winners
    # into the full scan sweep — same trick as the fixed-length base/out probes.
    probe_rec = {"block_V": 32, "num_stages": 1, "threads": 256}
    probe_wu = {"threads": 512}

    # base_cfg: joint (threads, waves_per_eu) sweep (varlen base defaults 256/3).
    base_cfg_tuned, best_base_t = {}, float("inf")
    for bth in (128, 256):
        for wpe in (0, 2, 3):
            try:
                t = timed(probe_rec, probe_wu, {"block_V": 32, "threads": 256},
                          base_cfg={"threads": bth, "waves_per_eu": wpe})
            except Exception:
                continue
            if verbose:
                print(f"  [vl base probe] threads={bth} wpe={wpe} -> {t:.3f} ms")
            if t < best_base_t:
                base_cfg_tuned, best_base_t = {"threads": bth, "waves_per_eu": wpe}, t

    # amat_cfg: threads sweep (varlen A-matrix defaults 256).
    amat_cfg_tuned, best_amat_t = {}, float("inf")
    for ath in (128, 256):
        try:
            t = timed(probe_rec, probe_wu, {"block_V": 32, "threads": 256},
                      base_cfg=base_cfg_tuned, amat_cfg={"threads": ath})
        except Exception:
            continue
        if verbose:
            print(f"  [vl amat probe] threads={ath} -> {t:.3f} ms")
        if t < best_amat_t:
            amat_cfg_tuned, best_amat_t = {"threads": ath}, t

    # output kernel: orthogonal probe (with the tuned base/amat injected).
    out_candidates = [
        {"block_V": 32, "threads": 256},
        {"block_V": 32, "threads": 512},
        {"block_V": 64, "block_K": 64, "threads": 256, "num_stages": 1},
        {"block_V": 64, "block_K": 128, "threads": 256, "num_stages": 1},
    ]
    out_cfg_tuned, best_out_t = {"block_V": 32, "threads": 256}, float("inf")
    for oc in out_candidates:
        try:
            t = timed(probe_rec, probe_wu, oc, base_cfg_tuned, amat_cfg_tuned)
        except Exception:
            continue
        if t < best_out_t:
            out_cfg_tuned, best_out_t = dict(oc), t

    best_cfg, best_t = None, float("inf")
    for cfg in _autotune_space():
        if not cfg.get("use_wu"):
            continue   # varlen only runs the WU path
        rec_cfg = dict(cfg["rec_cfg"])
        wu_cfg = dict(cfg.get("wu_cfg", {}))
        # scan_reg emits V-major Hb/Vnew -> needs a V-major K-tiled output. Give it
        # the wider block_K=128 tile (same lever that won for the async path) rather
        # than the space's locked block_K=64, so scan_reg competes fairly.
        if rec_cfg.get("scan_reg"):
            out_cfg = {"block_V": 64, "block_K": 128, "threads": 256, "num_stages": 1}
        else:
            out_cfg = dict(out_cfg_tuned)
        try:
            t = timed(rec_cfg, wu_cfg, out_cfg, base_cfg_tuned, amat_cfg_tuned)
        except Exception:
            continue
        if verbose:
            print(f"  rec={rec_cfg} wu={wu_cfg} out={out_cfg} -> {t:.3f} ms")
        if t < best_t:
            best_cfg = {"rec_cfg": rec_cfg, "wu_cfg": wu_cfg, "out_cfg": out_cfg,
                        "base_cfg": dict(base_cfg_tuned), "amat_cfg": dict(amat_cfg_tuned)}
            best_t = t
    if best_cfg is None:
        best_cfg = {"rec_cfg": {"block_V": 32, "num_stages": 1, "threads": 256},
                    "wu_cfg": {"threads": 512}, "out_cfg": {"block_V": 32},
                    "base_cfg": {}, "amat_cfg": {}}
    _AUTOTUNE_CACHE[key] = best_cfg
    try:
        with open(_AUTOTUNE_FILE, "w") as f:
            json.dump(_AUTOTUNE_CACHE, f, indent=2)
    except OSError:
        pass
    return best_cfg


# =============================================================================
# Python driver
# =============================================================================
def flash_kda_fwd(
    q, k, v, g, beta, scale, A_log, dt_bias, lower_bound,
    initial_state=None, output_final_state=False, state_v_first=True,
    prep_cfg=None, rec_cfg=None, out_cfg=None, chunk_size=CHUNK,
    use_split64=False, use_wu=False, wu_cfg=None,
    base_cfg=None, amat_cfg=None, inv_cfg=None, autotune=False,
):
    """FlashKDA forward. q,k,v,g: [B,T,H,D] bf16; beta: [B,T,H]; A_log:[H]; dt_bias:[H,D].

    Returns (out [B,T,H,D], final_state [B,H,D,D] or None).
    Fixed-length only in this entry (varlen handled in flash_kda_fwd_varlen).

    chunk_size=16 (default, FlashKDA v1) or 64 (fewer serial recurrence steps;
    the K1 A-matrix is sub-chunked into 16-row blocks to avoid exp2 overflow).
    use_split64=True + use_wu=True runs the fast distributed-inverse c64
    pipeline (K2w parallel u0/w0 -> K2s thin 2-GEMM serial scan -> K2b parallel
    output), matching Triton's recompute_w_u structure. Otherwise a single fused
    K2 recurrence (_build_recurrence) is used.
    """
    B, T_len, H, D = q.shape
    assert D == 128, "FlashKDA requires D == 128"
    assert chunk_size in (16, 64), "chunk_size must be 16 or 64"
    dtype = q.dtype
    dev = q.device
    idt = "bfloat16" if dtype == torch.bfloat16 else "float16"

    if autotune:
        best = _autotune_fwd(B, T_len, H, D, dtype, dev)
        use_split64 = best.get("use_split64", use_split64)
        use_wu = best.get("use_wu", use_wu)
        chunk_size = best.get("chunk_size", chunk_size)
        rec_cfg = best.get("rec_cfg", rec_cfg)
        amat_cfg = best.get("amat_cfg", amat_cfg)
        out_cfg = best.get("out_cfg", out_cfg)
        wu_cfg = best.get("wu_cfg", wu_cfg)
        base_cfg = best.get("base_cfg", base_cfg)

    prep_cfg = prep_cfg or {}
    rec_cfg = rec_cfg or {}
    base_cfg = base_cfg or {}
    amat_cfg = amat_cfg or {}
    inv_cfg = inv_cfg or {}
    CS = chunk_size
    NT = (T_len + CS - 1) // CS

    ws = torch.empty(B, NT * CS, H, 3 * D, device=dev, dtype=dtype)
    glast = torch.empty(B, NT, H, D, device=dev, dtype=torch.float32)
    Aqk = torch.zeros(B, NT * CS, H, CS, device=dev, dtype=dtype)
    Inv = torch.zeros(B, NT * CS, H, CS, device=dev, dtype=dtype)

    if CS == 64 and use_split64:
        # Decoupled 4-kernel pipeline: base -> A-matrix -> inverse (-> K2 below).
        # The A-matrix uses the wide 16x64-row kernel (256 threads / 4 warps),
        # escaping the 64-thread pin of the 16x16 block-pair variant.
        QN = torch.empty(B, NT * CS, H, D, device=dev, dtype=dtype)
        KN = torch.empty(B, NT * CS, H, D, device=dev, dtype=dtype)
        GC = torch.empty(B, NT * CS, H, D, device=dev, dtype=torch.float32)
        BetaS = torch.empty(B, NT * CS, H, device=dev, dtype=torch.float32)
        Lm = torch.zeros(B, NT * CS, H, CS, device=dev, dtype=dtype)
        # WU path recomputes decayed tiles downstream, so base can skip packing WS.
        base_cfg_eff = dict(base_cfg)
        if use_wu:
            # WU path: base skips the full 3xD WS pack, but emits ONLY kg (kres)
            # into WS[0:D] so the serial scan reads it instead of recomputing on
            # the critical path (measured -36% on the scan).
            base_cfg_eff.setdefault("pack_ws", False)
            base_cfg_eff.setdefault("pack_kg", True)
        base = _compile_cached(("base64", B, T_len, H, D, idt, scale, lower_bound,
                                tuple(sorted(base_cfg_eff.items()))),
                               _build_base_c64, B, T_len, H, D, idt, "float32", scale,
                               lower_bound, **base_cfg_eff)
        amat = _compile_cached(("amat64row", B, T_len, H, D, idt, scale,
                                tuple(sorted(amat_cfg.items()))),
                               _build_amatrix_c64_row, B, T_len, H, D, idt, scale, **amat_cfg)
        invk = _compile_cached(("inv64", B, T_len, H, D, idt, tuple(sorted(inv_cfg.items()))),
                               _build_inverse_c64, B, T_len, H, D, idt, **inv_cfg)
        base(q, k, g, beta, A_log, dt_bias, QN, KN, GC, BetaS, ws, glast)
        amat(QN, KN, GC, BetaS, Aqk, Lm)
        invk(Lm, Inv)
    elif CS == 64:
        prep = _compile_cached(
            ("prep64", B, T_len, H, D, idt, scale, lower_bound, tuple(sorted(prep_cfg.items()))),
            _build_prepare_c64, B, T_len, H, D, idt, "float32", scale, lower_bound, **prep_cfg)
        prep(q, k, g, beta, A_log, dt_bias, ws, glast, Aqk, Inv)
    else:
        prep = _compile_cached(
            ("prep", B, T_len, H, D, idt, scale, lower_bound, tuple(sorted(prep_cfg.items()))),
            _build_prepare, B, T_len, H, D, idt, "float32", scale, lower_bound, **prep_cfg)
        prep(q, k, g, beta, A_log, dt_bias, ws, glast, Aqk, Inv)

    use_init = initial_state is not None
    store_final = output_final_state
    state_dtype = "float32"
    if use_init:
        state_dtype = "float32" if initial_state.dtype == torch.float32 else idt
    h0 = initial_state if use_init else torch.empty(B, H, D, D, device=dev, dtype=torch.float32)
    st_torch_dtype = torch.float32 if state_dtype == "float32" else dtype
    ht = torch.empty(B, H, D, D, device=dev, dtype=st_torch_dtype)
    if not use_init:
        h0 = torch.empty(B, H, D, D, device=dev, dtype=st_torch_dtype)

    out = torch.empty(B, T_len, H, D, device=dev, dtype=dtype)

    if use_wu:
        # Distributed-inverse: K2w (parallel u0/w0) -> K2s (thin 2-GEMM scan)
        # -> K2b (parallel output). Removes INV@vb from the serial critical path.
        out_cfg = dict(out_cfg or {})
        scan_cfg = dict(rec_cfg or {})
        wu_cfg = wu_cfg or {}
        # scan_reg=True: V-major warp-local scan (_build_scan_wu_reg). Its Hb/Vnew
        # are V-major (Hb [B,NT,H,Dv,Dk], Vnew [B,NT,H,Dv,BT]); output reads them
        # with transpose_B (vmajor_hbv=True). Determined here so the buffers below
        # are sized for the chosen layout.
        use_scan_reg = scan_cfg.pop("scan_reg", False)
        u0 = torch.empty(B, NT * CS, H, D, device=dev, dtype=dtype)
        w0 = torch.empty(B, NT * CS, H, D, device=dev, dtype=dtype)
        hb = torch.empty(B, NT, H, D, D, device=dev, dtype=dtype)
        vnew = (torch.empty(B, NT, H, D, CS, device=dev, dtype=dtype) if use_scan_reg
                else torch.empty(B, NT * CS, H, D, device=dev, dtype=dtype))
        # WU path recomputes the decayed tiles (kdec/qdec/kres) in the wu/scan/
        # output kernels from QN/KN/GC, so base skips the 3xD WS write.
        wuk = _compile_cached(
            ("wu", B, T_len, H, D, idt, scale, CS, tuple(sorted(wu_cfg.items()))),
            _build_wu, B, T_len, H, D, idt, scale, chunk_size=CS, **wu_cfg)
        wuk(KN, GC, Inv, v, beta, u0, w0)
        # V-major warp-local scan: both scan GEMMs keep Dv on the MFMA M-side so
        # the state's shared round-trip is warp-local (no cross-warp barrier),
        # ~426 vs ~462us scan (H64); output reads V-major Hb/Vnew via transpose_B
        # at zero extra cost, so the chain nets ~-5% e2e. Bit-exact vs async.
        scan_builder = _build_scan_wu_reg if use_scan_reg else _build_scan_wu_async
        scan_tag = "scanwu_reg" if use_scan_reg else "scanwu_async"
        scan = _compile_cached(
            (scan_tag, B, T_len, H, D, idt, state_dtype, scale, use_init,
             store_final, state_v_first, CS, tuple(sorted(scan_cfg.items()))),
            scan_builder, B, T_len, H, D, idt, state_dtype, scale,
            use_init, store_final, state_v_first, chunk_size=CS, **scan_cfg)
        scan(ws, glast, u0, w0, h0, hb, vnew, ht)
        outk = _compile_cached(
            ("outk", B, T_len, H, D, idt, scale, CS, True, use_scan_reg,
             tuple(sorted(out_cfg.items()))),
            _build_output, B, T_len, H, D, idt, scale, chunk_size=CS,
            recompute_qdec=True, vmajor_hbv=use_scan_reg, **out_cfg)
        outk(QN, GC, Aqk, hb, vnew, out)
    else:
        rec = _compile_cached(
            ("rec", B, T_len, H, D, idt, state_dtype, scale, use_init, store_final,
             state_v_first, CS, tuple(sorted(rec_cfg.items()))),
            _build_recurrence, B, T_len, H, D, idt, state_dtype, scale,
            use_init, store_final, state_v_first, chunk_size=CS, **rec_cfg)
        rec(ws, glast, Aqk, Inv, v, beta, h0, out, ht)

    return out, (ht if store_final else None)


if __name__ == "__main__":
    from reference import kda_chunk_ref, make_inputs

    torch.manual_seed(0)
    B, T_len, H, D = 1, 256, 2, 128
    q, k, v, g, beta, A_log, dt_bias, scale, lb = make_inputs(B, T_len, H, D)
    h0 = torch.randn(B, H, D, D, device="cuda", dtype=torch.float32) * 0.1

    out, ht = flash_kda_fwd(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                            initial_state=h0, output_final_state=True, state_v_first=True)
    ref_out, ref_ht = kda_chunk_ref(q, k, v, g, beta, scale, A_log, dt_bias, lb,
                                    initial_state=h0, output_final_state=True, state_v_first=True)

    def rel(a, b):
        a, b = a.double(), b.double()
        return (2 * (a * b).sum() / (a * a + b * b).sum()).item()

    print("out  sim :", rel(out, ref_out), "maxerr", (out.double() - ref_out).abs().max().item())
    print("state sim:", rel(ht, ref_ht), "maxerr", (ht.double() - ref_ht).abs().max().item())
