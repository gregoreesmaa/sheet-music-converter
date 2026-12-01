# OUTCOME — `2026-12-01T08-10-exp-inf03-multicontrast-mbr` (`EXP-INF-03`)

- **Experiment ID:** `2026-12-01T08-10-exp-inf03-multicontrast-mbr` (`EXP-INF-03`, Wave 21)
- **Date Closed:** `2026-12-01`
- **Verdict:** **`DISCARD`**
- **Checkpoint Evaluated:** `checkpoints/iter16b_s2/milestones/step_008000_ema.pt`
- **Platform:** Kaggle `2× T4` (`gregoreesmaa/omr-exp-inf03-mbr`, FP16)
- **Artifact:** `D:\tmp\hf_evals\evals\exp_inf03_mbr_step008000.json` (HF `evals/exp_inf03_mbr_step008000.json`, 14/28 HW pages completed — 7 clean + 7 photo — already decisively below the KILL gate)

---

## 1. Apples-to-Apples Results (`suite31_hw` Real-HW Subset, `n = 14` pages: 7 clean + 7 photo)

### Per-View Single-Pass Strict Note F1
| View | HW Clean (`n=7`) | HW Photo (`n=7`) | HW All (`n=14`) | Δ vs `v0_base_1536` | TokLCS (All) | Decode OK (All) |
|---|---:|---:|---:|---:|---:|---:|
| **`v0_base_1536` (Baseline)** | **0.2449** | **0.1897** | **0.2173** | `+0.00 pp` | **0.3617** | `78.6%` (`11/14`) |
| `v1_upscale_1792` | 0.2266 | 0.1774 | 0.2020 | `-1.53 pp` | 0.3311 | `85.7%` (`12/14`) |
| `v2_autocrop_1536` | 0.2260 | 0.1892 | 0.2076 | `-0.97 pp` | 0.3126 | `71.4%` (`10/14`) |
| `v3_sepia_clahe20_1536` | 0.2168 | 0.1772 | 0.1970 | `-2.03 pp` | 0.3225 | `78.6%` (`11/14`) |
| `v4_autocrop_clahe15_1536` | 0.2256 | 0.1769 | 0.2013 | `-1.61 pp` | 0.3089 | `78.6%` (`11/14`) |

### Multi-View Reranking Selectors
| Selector | HW Clean (`n=7`) | HW Photo (`n=7`) | HW All (`n=14`) | Δ vs `base_1536` | TokLCS (All) | Decode OK (All) | W / L / T vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`base_1536` (Reference)** | **0.2449** | **0.1897** | **0.2173** | `+0.00 pp` | 0.3617 | `78.6%` | `0 / 0 / 14` |
| `struct_mbr` | 0.2136 | 0.1812 | 0.1974 | **`-1.99 pp`** | 0.3297 | **`92.9%`** | `1 / 7 / 6` |
| `plan_struct_mbr` | 0.2102 | 0.1812 | 0.1957 | `-2.16 pp` | 0.3298 | `92.9%` | `1 / 7 / 6` |
| `struct_fsa_lp` | 0.2190 | 0.1855 | 0.2023 | `-1.51 pp` | 0.3197 | `92.9%` | `2 / 7 / 5` |
| `struct_mbr_gated` (`gate=71.4%`) | 0.2198 | 0.1812 | 0.2005 | `-1.68 pp` | 0.3381 | `92.9%` | `1 / 6 / 7` |
| `mbr_only` | 0.2342 | 0.1868 | 0.2105 | **`-0.68 pp`** | **0.3686** | `71.4%` | `0 / 3 / 11` |
| `fsa_only` | 0.2196 | 0.1753 | 0.1974 | `-1.99 pp` | 0.3071 | `78.6%` | `1 / 9 / 4` |
| `oracle_5view` (Upper Bound) | 0.2556 | 0.2073 | 0.2315 | **`+1.41 pp`** | 0.3202 | `78.6%` | `6 / 0 / 8` |

---

## 2. Root-Cause Diagnosis & Decision Rationale

1. **Both KILL Gates tripped decisively:**
   - Primary selector `struct_mbr` regressed **`-1.99 pp`** vs `base_1536` (`0.1974` vs `0.2173`; `1W / 7L / 6T`), failing the `>= +1.0 pp` KILL gate (`>= +1.5 pp` PROMOTE gate). Even `mbr_only` regressed **`-0.68 pp`** (`0.2105`, `0W / 3L / 11T`).
   - Even the **5-view Oracle ceiling** (`oracle_5view`) is only **`+1.41 pp`** (`0.2315`), well below the `< +3.0 pp` KILL threshold — proving the bottleneck is not selector tuning.
2. **All 4 eval-only contrast/crop/upscale views degrade single-view F1 (`-0.97 pp` to `-2.03 pp`) without train-time parity:**
   - Every perturbed view (`v1_upscale_1792` `-1.53 pp`, `v2_autocrop_1536` `-0.97 pp`, `v3_sepia_clahe20_1536` `-2.03 pp`, `v4_autocrop_clahe15_1536` `-1.61 pp`) shifts the input distribution away from the training distribution, hurting visual note accuracy.
   - Structural/FSA scoring (`struct_mbr`) successfully raises `DecOK` from `78.6% -> 92.9%` (`+14.3 pp`), confirming the structural terms reward syntactically cleaner outputs — **but** because the non-base views hallucinate simpler/cleaner-looking wrong notes, the reranker systematically prefers lower-F1 CLAHE/upscaled candidates (`v3`/`v4`/`v1` picked on `9/14` pages).
3. **Consistent across the full inference-time series (`EXP-INF-01`, `EXP-INF-02A`, `EXP-INF-03`):**
   - Eval-only preprocessing transforms (CLAHE, sepia blue-channel, autocrop, upscale) **cannot** substitute for train-time visual/data parity. Future contrast/border/scale invariance must be introduced **during training** (`EXP-D2` targeted `hw-score-sim` `v0.9.8` failure-cluster synthesis + `EXP-ARCH-03` sepia contrast parity).

---

## 3. Verdict & Next Action

- **Verdict:** **`DISCARD`** — do not promote multi-contrast 5-view structural-MBR reranking into default inference; keep single-pass `base_1536` inference.
- **Immediate Follow-Up:** Redirect Kaggle compute to **`EXP-D2`** (`+4,500` targeted `hw-score-sim` `v0.9.8` failure-cluster pages) to fix the faint-sepia, dense archival, and bordered string-quartet domain gaps at training time.
