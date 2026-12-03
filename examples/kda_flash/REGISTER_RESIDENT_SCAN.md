# Register-Resident Scan via ds_bpermute Relayout — Design & Handoff

Goal: close the last KDA stage where TileLang trails vLLM Triton — the serial
**state-scan** (TileLang ~488 µs vs Triton ~362 µs at their respective optima).
Everything else (A-matrix, inverse, preprocess, output) TileLang already wins or
matches; end-to-end TileLang leads vLLM Triton at **0.86×**. This doc captures
the fully-validated mechanism and the remaining (multi-day) kernel-rewrite work
so it can be resumed directly from "rewrite scan with emitter low-level API".

## 1. Root cause (experimentally established, not assumed)

Instruction-level ISA + IR comparison of both scans on gfx950 proved the gap is
**per-step barriers on the 128-deep serial dependency chain**, NOT MFMA
throughput, register pressure, or LLVM-backend maturity. Falsified hypotheses
(each by ISA/microbench/experiment):

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Triton keeps state register-resident, no LDS | ❌ | fwd_h ISA has 51 s_barrier + heavy ds_read/write |
| Triton uses ds_permute cross-lane | ❌ | 0 ds_permute in fwd_h ISA |
| TileLang lacks the hw transpose-read | ❌ | it has ds_read_tr16_b64; measured neutral |
| 32×32 MFMA is the win | ❌ | added to core; scan net-LOSS (bV constraint) |
| K-split / warp-partition needed | ❌ | bV64 gives 4 tiles/4 warps already; slower |
| relayout permute cost cancels the saving | ❌ | see §3 go/no-go: 3.97× |

The TileLang scan's TIR loop body has **~9 tvm_storage_sync per step**; ~4 are
the two unavoidable `fragment→shared` round-trips (`S_f→S_s`, `u_f→u_s`) that
`T.gemm`'s LDS-operand requirement forces. Those 4 barriers × 128 steps are the
residual. `ds_bpermute` moves data cross-lane **without a barrier**, so replacing
the round-trips with register-resident state + ds_bpermute relayout removes them.

## 2. Landed core capability (done, bit-exact, reusable)

`T.ds_bpermute(value, src_lane)` — gfx950 cross-lane gather via the LDS crossbar
with NO `__syncthreads`. General primitive, useful for any cross-lane kernel.

Files (all committed to the working tree, rebuilt, verified):
- `src/op/builtin.cc` / `builtin.h` — `TIR_DEFINE_TL_BUILTIN(ds_bpermute)` (2 inputs)
- `src/rocm/codegen/codegen_hip.cc` — emits `tl::ds_bpermute_f32(value, src_lane)`
- `src/tl_templates/hip/common.h` — `ds_bpermute_f32()` = `__builtin_amdgcn_ds_bpermute(src<<2, bitcast)` + bitcast back
- `tilelang/language/builtin.py` — `T.ds_bpermute` wrapper; exported in `common.py`

Verification: lane `L` gathering from `(L+1)%64` returns exactly the neighbor's
value across all 256 threads (bit-exact).

(Also landed this round, orthogonal: bf16 **32×32×16 MFMA** core support in
`mfma_layout.py` / `mfma_macro_generator.py` / `utils.py` / `gemm_base.py` /
`gemm_op.py` via `T.gemm(..., mfma_shape=(32,32,16))`. Bit-exact, general for
MFMA-bound GEMM. Not a scan win, but a real core addition.)

## 3. go/no-go: the mechanism is worth it (measured)

Pure-HIP microbench, 128-step 2-GEMM serial chain (models one scan chain):

| variant | latency | note |
|---|---|---|
| shared + `__syncthreads` (TileLang model) | 28.7 ms/50 | NREG=32, 4 barriers/step |
| register-resident + real ds_bpermute relayout | **7.24 ms/50** | ~64 bpermute/step, 0 barriers |

**3.97× per-step.** Even with the realistic ~64 ds_bpermute/step, no-barrier
cross-lane beats 4 full-block syncs on the latency-bound chain. (An earlier
NREG=4 approximation gave 1.25×; the real-scale one is stronger.)

## 4. The relayout math (verified 8192/8192, for the LayoutInference-conflict config)

For the `_build_scan_wu_reg` V-major config (S=[64,128], 16×16 MFMA, threads=256,
replicate=1), the C-accumulator layout (gemm2 out) → B-operand layout (gemm1 in):

```
src_lane = ((lane & 63) | ((lane>>6 & 1) << 7)) + (reg_B >= 16 ? 64 : 0)
src_reg  = (reg_B % 16)                          + (lane >= 128 ? 16 : 0)
S_fb[reg_B] = ds_bpermute(S_f[src_reg], src_lane)
```

Each dst reg = 2 bpermute (src_reg lo/hi) + a lane-based select → 32 reg × 2 = 64
bpermute/step (matches the go/no-go scale). Verified: clean bijection, 0/8192
mismatch. **CAVEAT (see §5): this formula is derived from the fragment layouts in
the LayoutInference conflict message, which is a DIFFERENT coordinate system than
the low-level `MatrixCoreIntrinEmitter` reg organization the rewrite must use.**

Method to re-derive for any two layouts (validated in Python, ready to reuse):
for each dst (thread, local_reg): `dst.Inverse()` → logical (i,j) →
`src.ForwardThread((i,j))` = src_lane, `src.Forward((i,j))` = src_reg. Then emit
`ds_bpermute`. Fragment API: `FragmentNode::{ForwardThread, Forward, Inverse}`
(`src/layout/layout.h:162-180`).

## 5. Remaining work — rewrite scan with emitter low-level API (multi-day)

`T.gemm` is a black box; its C-output fragment regs aren't exposed to the DSL to
apply a per-reg relayout. The register-resident path must be built with the
**low-level emitter API** (pattern: `examples/gemm_fp8/example_tilelang_gemm_amd_fp8_preshuffle.py:108-145`):

- `A_local/B_local = T.alloc_local((warp_rows*local_size_a))`, `C_local = alloc_fragment(...)`
- `mfma_emitter.ldmatrix_a(A_local, A_shared, ki)` / `ldmatrix_b(...)` / `mfma(A_local, B_local, C_local, ki)`
- `make_mfma_store_layout(C_local)` / `make_mfma_load_layout(B, "B")`

Emitter config for the scan GEMMs (16×16 MFMA, threads=256, [64,64] warp tile):
`warp_rows=warp_cols=2, local_size_a/b/out=4, micro_size=16`, C_local = 16 reg/lane.

Steps to resume:
1. **Re-derive the relayout formula in the EMITTER's reg coordinates** — DONE
   (extraction + structure). Foundation also verified: emitter-API manual GEMM
   (`ldmatrix_a/b` + `mfma`) is bit-exact (err 1.7e-7). The two real
   emitter-coordinate layouts for the state tile S=[128,64] (extract via an
   `ir_builder` scope + `make_mfma_store_layout`/`make_mfma_load_layout`, see
   `/tmp/_relayout3.py` method):

   ```
   C-store (gemm2 out, [128,64], replicate 1):
     thread = j//32*128 + i//64*64 + j%16//4*16 + i%16
     index  = i%64//16*8 + j%32//16*4 + j%4
   B-load  (gemm1 in,  [128,64], replicate 2):   # NOTE replicate=2 → 1→2 broadcast
     thread = j//32*128 + rep*64 + i%16//4*16 + j%16
     index  = i//16*8 + j%32//16*4 + i%4
   ```

   Relayout properties (validated over all 16384 dst slots, 0 conflicts):
   - dst B_local is 64 reg/lane (replicate-2 doubles it); relayout is a 1→2
     broadcast, not a pure permutation.
   - Each dst (lane tb, reg xb) reads one src (lane tc, reg xc) — well-defined.
   - Partly regular but NOT cleanly separable: src_lane depends on (tb-high-bits,
     xb%4) e.g. tb0-3→lanes 64-67, tb4-7→80-83; src_idx depends on (tb, xb//4).
   - This is MORE complex than the §4 hand-config (which was a clean bijection).

   **CLOSED FORM — DONE, validated 16384/16384 (0 mismatch).** Instead of a
   hand-rolled bit formula, compose `B_inverse ∘ C_forward`: recover logical
   (i,j) from the dst (thread tb, reg xb, replicate rep), then apply C-forward.
   All integer arithmetic in tb (runtime threadIdx) and xb (compile-time reg),
   so directly TIR-expressible:

   ```
   # invB: dst (tb, xb, rep) -> logical (i,j)
   i = (xb//8)*16 + ((tb%64)//16)*4 + (xb%4)
   j = (tb//128)*32 + ((xb%8)//4)*16 + (tb%16)
   # src in C-store coords:
   src_lane = j//32*128 + i//64*64 + j%16//4*16 + i%16
   src_idx  = i%64//16*8 + j%32//16*4 + j%4
   # emit (per dst reg xb, for both rep halves of B_local):
   S_fb[xb] = ds_bpermute(S_f[src_idx], src_lane)
   ```
   (`rep` drops out of the src — both replicated dst lanes read the same src, i.e.
   the 1→2 broadcast is automatic.) Repro: `/tmp/_relayout3.py` extracts the
   layouts; the invB∘C composition validates 0/16384. The u relayout (gemm1
   C-out → gemm2 A-in) is derived the same way from those two emitters' layouts.
2. Write scan's two GEMMs manually — **DONE (both bit-exact standalone,
   `/tmp/_scan_gemms.py`)**:
   - gemm1 `u = w0 @ S`: w0[64,128] A, S[128,64] B → u[64,64]. Config
     `a_transposed=F,b_transposed=F, brw=bcw=2, wrt=wct=32, chunk=128`.
     err 1.8e-7.
   - gemm2 `S = kg^T @ u`: kg[64,128] `a_transposed=True` → A[128,64], u[64,64]
     B → S[128,64]. Config `a_transposed=T, brw=bcw=2, wrt=64,wct=32, chunk=64`.
     err 1.2e-7.
   Pattern per GEMM: `alloc_local(warp_rows*local_size_a)` for A/B, `alloc_fragment`
   + `make_mfma_store_layout` for C, then `ldmatrix_a/ldmatrix_b/mfma` over
   `ki in range(K//micro_size_k)`. In the real scan, state S is carried in gemm2's
   C_local regs across the `for i_t` loop — never staged to shared.
3. Insert two ds_bpermute relayouts per step — **both formulas derived +
   validated (0 mismatch)**:
   - S relayout (gemm2 C-out [128,64] → gemm1 B-in [128,64]): §5-step1 closed form,
     16384/16384.
   - u relayout (gemm1 C-out [64,64] → gemm2 B-in [64,64]): same invB∘C method,
     validated 0 mismatch. (gemm2 is `kg^T @ u` so u is gemm2's **B** operand, not
     A.) Layouts: u C-out `th=j//32*128+i//32*64+j%16//4*16+i%16, idx=i%32//16*8+j%32//16*4+j%4`;
     u B-in `th=j//32*128+rep*64+i%16//4*16+j%16, idx=i//16*8+j%32//16*4+i%4`.
   Confirmed: `emitter.mfma` accepts `alloc_local` (non-fragment) for A/B/C
   (`b_is_fragment=False → stride 0`), so relayout can write a plain `alloc_local`
   and feed it directly as the mfma B operand, skipping `ldmatrix_b`.

   **REMAINING ASSEMBLY (the actual multi-iteration kernel work):**
   - reg counts: S as gemm2-C = 32 reg/lane; gemm1-B tile = 8 reg/lane per ki.
   - gemm1 iterates K=128 as 8 `ki` slices (num_ki = chunk/micro_size_k = 128/16),
     each `ldmatrix_b` loads 8 reg. Register-resident must feed each ki's 8 B-regs
     from the 32-reg S via ds_bpermute — i.e. the full-[128,64] S→B closed form
     must be **decomposed per-ki** (which 16-row K-slice of S maps to ki's B regs).
     This per-ki decomposition of the validated full-tile formula is the last
     derivation needed.
   - state carry: S lives in gemm2's 32-reg C_local (`alloc_local`) across `for i_t`;
     gemm2 accumulates into it (decay `S*=2^g` applied in-reg first).
   - u relayout feeds gemm2's B operand each step.
   - boundaries: initial state load into S regs; final S store to HT.
   Thread-dependent `src` indices are fine — TIR dynamic local indexing verified.
4. bit-exact vs `_build_scan_wu_async` (fp64 gold, err ≤ 5e-3), then measure —
   target ~390 µs (488 × 1/1.25-ish e2e-diluted from the 3.97× per-step).
5. If it lands, generalize: move the relayout into `src/op/copy.cc` `LowerNormalCopy`
   frag→frag branch (auto layout-diff → ds_bpermute) so any non-isomorphic
   frag→frag copy benefits — the "direction B" general engine. Insertion point:
   `copy.cc:41-70` (both-local branch); `lower_args.layout_map` has both fragments.

## 5b. FALSIFIED at true scale — register-resident scan is NOT worth it ❌

The go/no-go in §3 (3.97× faster) assumed **~64 ds_bpermute/step**. That number was
an under-count. Deriving the relayout against the **real emitter reg coordinates**
(per-ki physical decomposition, validated 16384/0) exposed the true cost:

- `ds_bpermute` is a **gather**: in one pass every lane reads `S[fixed_reg_index]`
  and pulls from its chosen `src_lane`. But for a fixed dst-reg slot, the relayout
  needs **up to 4 distinct `src_idx`** across the 256 lanes (the C-accumulator vs
  B-operand MFMA layouts differ by a rep-2 broadcast + 32-wide-N tiling). One
  bpermute can't serve 4 different source registers together → each dst reg needs a
  **4-way candidate loop with lane-select**.
- Real passes/step: **S relayout 256 + u relayout 128 = 384 ds_bpermute/step**
  (not 64). This 4× is *structural* — a property of the MFMA operand layouts, not
  of block/warp/threads config, so it can't be tuned away.

True-scale microbench (`/tmp/_real_permute2.hip`, 384 bpermute, min of 5):

| variant | latency |
|---|---|
| shared + `__syncthreads` (baseline) | 27.8 ms/50 |
| register-resident + real 384-bpermute relayout | **289.7 ms/50** |

**10.4× SLOWER.** The permute cost eats the barrier saving many times over — exactly
the risk flagged up front. Cross-lane gather is the wrong primitive for a
scatter-shaped relayout at this fan-out; 4 full-block barriers are cheaper than 384
serialized crossbar gathers. **Direction abandoned.** The two barriers TileLang's
`T.gemm` forces on the scan chain are the architecture floor for the LDS-operand
GEMM formulation; beating them needs a *different* scan algorithm (segmented/
associative-scan, plan Stage 3), not a register relayout.

The concrete, general, already-landed wins from this whole line of work remain
valuable and shippable: the **`T.ds_bpermute` primitive** and **bf16 32×32×16
MFMA** core support (§2), plus all the autotune-axis gains that put TileLang ahead
end-to-end. Only the register-resident *scan* is dead.

## 6. Reality check

End-to-end TileLang already leads vLLM Triton 0.86× (H96) / 0.86× (H64). This
register-resident scan is a single-stage polish worth ~5–8% e2e if the 3.97×
per-step dilutes as expected. The `ds_bpermute` primitive and the 32×32 MFMA
support are the concrete, general, already-landed core gains from this line of work.
