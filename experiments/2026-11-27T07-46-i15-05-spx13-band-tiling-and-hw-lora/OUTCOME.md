# OUTCOME — `2026-11-27T07-46-i15-05-spx13-band-tiling-and-hw-lora`

- **Status:** `COMPLETED` 2026-11-28T06:55:19Z on Colab A100-40GB, 11,635 s (queue.json had a stale `RUNNING`; corrected to `COMPLETED`). HF: `evals/2026-11-27T07-46-i15-05-spx13-band-tiling-and-hw-lora.json`, `runs/...json`, `checkpoints/.../hw_lora_r16_final.pt`.
- **Verdict:** **DISCARD** (Arm A spx13 band tiling and Arm B HW-LoRA both `passes_gate=false`).

## Results (14 HW + beach-prayer + printed safety slice, 1408 px, Strict Note F1)

| slice | arm0 base | arm A spx13 tiling | Δ A−base |
|---|---:|---:|---:|
| printed clean (8) | 0.640 | 0.373 (dec_ok 0.50) | **−0.267** |
| printed photo (8) | 0.615 | 0.533 | −0.082 |
| beach_prayer (2) | 0.136 | 0.366 | +0.231 |
| hw_clean (14) | 0.147 | 0.131 (dec_ok 0.36) | −0.016 |
| hw_photo (14) | 0.124 | 0.098 | −0.026 |
| hw_landscape (10) | 0.073 | 0.068 | −0.005 |
| hw_all (28) | 0.135 | 0.114 | −0.021 |

Arm B (rank-16 HW-LoRA, EMA vs A): hw_clean +0.018, hw_photo −0.0001, landscape +0.005, printed −0.008 → absolute still below base on HW; fails gate.

## Scrutiny & Anomaly Check
1. **Wrong checkpoint (major confound):** logs show `iter14_v2a_best` / `iter13_v2_best` ckpts returned 404, so the run silently fell back to `checkpoints/iter12_v2_best` (step 20000). Base printed clean is 0.64 (vs ≥0.88 for Iter10+/Iter14), so the whole eval ran on a weak, outdated model, not the intended Iter 14/15 one. Absolute numbers are not comparable to anything on the ledger; only within-run arm deltas are usable.
2. Within-run deltas are nevertheless unambiguous in direction: band tiling collapses `dec_ok` (HW 0.75→0.46, printed clean 1.0→0.5) and costs −0.27 on printed clean. Only `beach-prayer` (n=2, tiny-staff page) gains (+0.23) — the one case it was designed for; N=2, not decision-grade.
3. Passthrough rule (s_px ≥ 10 → single pass) did not prevent the printed regression, so the tile/stitch path is hurting even typical pages, i.e. the stitcher/band boundaries lose measures.
4. Slice is 8+8 printed and 28 HW pages (not the 90-page suite31_hw); n small.

## Follow-Up Action / Successor Experiment
DISCARD as a general inference path. Falsified: "zero-train spx13 band tiling is safe for printed". Narrow retention: if band tiling is ever revisited, gate it to pages whose measured staff-space < ~7 px (beach-prayer class) only, using the *correct* Iter 14/15 ckpt (verify ckpt download before launch; fail-closed on 404 fallback). No successor queued: the beach-prayer problem is addressed in Iter 16 via the render fix (staff spacing 12 vs 7 px) per `docs/UNIOMR.md` §6.
