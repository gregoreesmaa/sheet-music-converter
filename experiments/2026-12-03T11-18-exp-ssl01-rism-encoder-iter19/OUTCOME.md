# OUTCOME — EXP-SSL-01 Supervised-Init RISM Real-HW Encoder SSL (`iter19_s2 2k` Warm-Start)

**Final Status:** `COMPLETED`  
**Verdict:** **`DISCARD`** (for zero-shot deployment and direct `iter20` warm-start; warm-start `iter20` from `iter19_s2 2k EMA` instead).

---

## 1. Measured Results Table (Apples-to-Apples vs `iter19_s2 2k EMA`)

Evaluated on RTX 4080 SUPER by Agent 2 (`117p` NorthStar v0.2 with `--max-sys-overrun -1`, `6144/1536`; `90p` `suite31_hw` clean/photo):

| Metric | Baseline (`iter19_s2 2k EMA`) | `EXP-SSL-01 step2000` | Delta |
|---|---:|---:|---:|
| **NorthStar v0.2 `NS`** | **51.98** | 2.19 | -49.79 |
| **NorthStar `CDR / ALS / RWP`** | **91.29 / 86.07 / 90.88** | 4.16 / 4.11 / 5.07 | -87.1 / -82.0 / -85.8 |
| **NorthStar `HWM` (`CFR_HWM`)** | **34.01 (30.0%)** | 4.59 (100.0%) | -29.42 (+70.0 pp) |
| **NorthStar Negative Controls** | **4/4 PASS (`NMHR 0.0%`)** | 1/4 PASS (`NMHR 75.0%`) | FAIL |
| **`suite31_hw` PR (clean / photo)** | **0.9795 / 0.9526** | 0.0151 / 0.0159 | -0.9644 / -0.9367 |
| **`suite31_hw` HW14 (clean / photo)** | **0.3860 / 0.3331** | 0.0172 / 0.0089 | -0.3688 / -0.3242 |
| **`suite31_hw` HW11_valid (clean / photo)** | **0.4653 / 0.3999** | 0.0194 / 0.0104 | -0.4459 / -0.3895 |
| **`suite31_hw` DecOK (PR / HW)** | **100.0% / 100.0%** | 41.9% / 18.2% | -58.1 / -81.8 pp |

---

## 2. Training Health & Forensic Root Cause

- **Training trajectory (Colab Slot 1 A100, `27 min`, `1.26 it/s`, `9.84 GB` VRAM, `rc=0`):**
  - `ema_loss`: `3105.59 -> 3.9255`, `jepa_masked`: `1.6909 -> 0.4298`, `jepa_visible`: `1.7008 -> 0.4420`, `stroke_hog`: `0.1245 -> 0.0463`, `gram`: `0.015..0.033`.
  - Representation rank stayed completely healthy (`post_erank = 75.4..99.1`, `mem_erank = 51.6..64.6`, `std = 0.680`, `0` collapse breaches).
- **Exact Mathematical Root Cause (Orthogonal Basis Rotation under Gram-Only Anchoring):**
  - The DINOv3 Gram anchor preserves pairwise token inner products $G_{ij} = \langle h_i, h_j \rangle$. However, Gram matrices are **strictly invariant under any global orthogonal transformation** $h \mapsto Q h$ ($Q \in O(d)$), since $(Q h_i)^T (Q h_j) = h_i^T Q^T Q h_j = h_i^T h_j$.
  - Across `2,000` steps of encoder-only SSL without supervised replay, Muon + V-JEPA + VICReg rotated the encoder feature basis $h \mapsto Q h$ with near-zero Gram penalty (`0.015..0.033`), completely misaligning the encoder's output subspace from the frozen decoder's cross-attention `K/V` projections.
- **Takeaway for Future SSL:** Never rely on Gram-only anchoring to preserve alignment with a frozen decoder. Future supervised-init SSL MUST include either (a) direct per-token feature anchoring $\|h - h_{\text{ref}}\|_2^2$ / cosine similarity against the frozen step-0 encoder, or (b) joint supervised SFT replay alongside SSL.

---

## 3. Artifacts & Reproducibility

- **Commit SHA:** `9c6cbe6` (`pretrain_ijepa_rism_v2.py` @ `7527b60`)
- **HF Checkpoints (archived, candidates for pruning if HF approaches ceiling):** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_ssl01_rism_encoder_iter19/`
- **Local Artifacts:** `D:\tmp\exp-ssl01-milestones\vjepa21_train_log.json`

## 4. Next Action Taken

1. **DISCARD** `EXP-SSL-01` for zero-shot deployment and direct `iter20` warm-start.
2. Warm-start **`iter20`** (`6k` tight SFT cycle, `747`-vocab `bekern-full`, `text_mode_gate_pos_weight=32.0`, `--aug-curriculum-ramp`, `--max-image-repeats 4`, `--require-bekern-full-gt`) directly from **`checkpoints/iter19_s2/milestones/step_002000_ema.pt`** on Colab Slot 1 as soon as Agent 3 finishes syncing `datasets/iter20/`.
