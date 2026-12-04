# PLAN — EXP-SSL-02 Pre-SFT Asymmetric-View Anisotropic I-JEPA (Phase-0 Kill Gate)

> **Status:** `GATED / HARD HOLD` (per `Shift2-Scrutinizer` verdict `MODIFY`)
> **Hard Hold Rule:** ZERO `250–400 CU` large-scale SSL runs may launch until **Gate -1 (`EXP-Z0`)** locks the winning encoder architecture AND **Phase-0 (`<= 15 CU` total)** passes Gates **0a**, **0b**, and **0c**.

---

## 1. Objective & Design Rationale

Validate whether **from-scratch pre-SFT self-supervised pretraining** on commercial-clean real historical handwritten manuscripts (`25,000` real-HW + `5,000` clean digital pages) produces a strictly stronger visual encoder for downstream full-page OMR than training from random/ImageNet init — using a **`<= 15 CU` Phase-0 Kill Gate** before committing to `~190k` multi-wave scaling.

**Recipe (NO pure 75% pixel MAE):**
- **Target Encoder:** Full `78.9M` `pro200m` encoder (`UniOMRv2Net` `backbone` + `HybridAxialMergerEncoder`) — OR `SigLIP2-SO400M-NaFlex` ViT if **Arm C** wins `EXP-Z0`.
- **Objective:** Asymmetric-View Anisotropic I-JEPA (`40–50%` HTR-VT vertical/horizontal span mask, EMA teacher on clean page, student on `--asymmetric-photo-view` + local ink corruption) + **VICReg** (`--vicreg-var-weight 1.0 --vicreg-cov-weight 0.04`) + **`/4` Sobel-HOG** (`--stroke-hog-weight 0.25`) + **KL router consistency** (`--router-loss-mode kl --router-cons-weight 0.2`) + **`--disable-random-gram`** (prevents anchoring to random-init collapsed Gram matrices).
- **Hard Geometric Invariants:**
  - **ZERO horizontal or vertical flips** (`ZERO_HV_FLIP_POLICY = True` — music notation is non-mirror-invariant).
  - **Aspect-locked crops only** (`--aspect-locked-crop`, relative aspect clamped strictly to `[0.85, 1.15]`, scale `[0.85, 1.0]`).

---

## 2. Four-Stage Gate & Kill Protocol (`<= 15 CU` Total)

### Gate -1 — `EXP-Z0` Architecture Lock (0 CU)
- **Requirement:** Wait for `EXP-Z0` verdict before launching Gate 0a.
  - If `pro200m` (`78.9M` encoder) wins → run `tmp-train/mvd/pretrain_ijepa_rism_v2.py --preset pro200m`.
  - If **Arm C** (`SigLIP2-SO400M-NaFlex` ViT) wins → adapt Gate 0a to the Arm C NaFlex ViT backbone before spending Phase-0 CU.

### Gate 0a — Phase-0 Pre-SFT SSL Pretrain (`<= 10 CU`, `4,000` steps)
- **Data:** `25,000` commercial-clean real-HW + `5,000` clean digital pages (`30,000` total), packed to `1024px` long-edge JPEG `q=82` (`~158 KB/page`, `<= 4.8 GB` total in `2.0 GB` uncompressed WebDataset `.tar` shards).
- **Platform:** Google Colab `A100` 40 GB BF16 (`<= 10 CU`, `~45–60 min`).
- **Anti-Collapse & Health Gates (logged every 25 steps):**
  - `mem_erank >= 16.0` at step `4,000` (hard auto-stop guardrail: `--min-mem-erank 8.0 --erank-collapse-patience 2 --erank-collapse-action stop`).
  - `tok_std >= 0.20` and `within_cos <= 0.65` (zero representation collapse).
  - Monotonic EMA loss reduction across `4,000` steps with zero NaN/OOM cascades.

### Gate 0b — Frozen Representation Probes (CPU-only, `0 CU`)
Run `tmp-train/mvd/eval_ssl_probes.py` on the frozen Gate 0a EMA encoder **before** spending Gate 0c SFT compute. **ALL 3 probes must PASS:**

| Probe | Metric | PASS Threshold | Failure Mode Detected |
|---|---|---|---|
| **1. Layout Geometry Linear Probe** | K-fold Ridge CV on `system_count` / `staff_count` | **`R² >= 0.75`** OR **`MAE <= 0.80`** | Encoder failed to encode staff/system layout |
| **2. Content vs Archive-Style Disentanglement** | `cos(same-work, diff-page) - cos(same-archive, diff-work)` | **`margin >= +0.15`** | Parchment / library-scanner shortcut learning |
| **3. Photo / Bleed-Through Invariance** | Paired `(clean, photo)` vs off-diagonal random | **`cos(clean, photo) >= 0.85`** AND **`cos(random) <= 0.35`** | Brittle sim-to-real or trivial collapsed cosine |

- If **any** probe fails → **STOP** (do NOT launch Gate 0c); diagnose & iterate or discard.

### Gate 0c — SFT Transfer Kill Gate (`~4–5 CU`, `2,000` steps)
- Warm-start a `2,000`-step SFT run on the locked `iter24` full-page manifest from the Gate 0a EMA encoder vs a matched-budget control (same seed, batch, LR schedule, steps).
- Evaluate both checkpoints on **`suite31_hw`** (45 pieces, clean + photo = 90 pages) AND **NorthStar v0.3 `HWM`** + `4/4` NC controls:
  - **PROMOTE to Wave 1/2 Scaling:** `HW11_valid >= +4.0 pp` **AND** `HWM >= +3.0` vs matched control (with `PR` non-regressed and `4/4 NC PASS`).
  - **ITERATE (Diagnose Only, No Scaling):** `+2.0 pp <= ΔHW11_valid < +4.0 pp` → forensic probe & layer-wise LR diagnosis before any further CU spend.
  - **HARD KILL RULE:** If **`ΔHW11_valid < +2.0 pp`**, **KILL** the pre-SFT SSL track immediately and reallocate 100% of remaining CU to SFT + RLVR.

---

## 3. Data Hygiene, `VARIANCE.md` Quotas & HF `<= 75 GB` Rolling Wave Plan

### Phase-0 Packing (`<= 4.8 GB` on HF)
- **Sources (read-only):**
  - Real-HW: `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl` (commercial-clean `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0`).
  - Digital: `D:\tmp\uni_fullpage_iter24.jsonl` (clean printed subset).
- **Mandatory Hygiene Gates (enforced by `pack_ssl_phase0_shards.py`):**
  - Cover / blank / non-staff rejection (`n_staves >= 1`, luma std & ink fraction gates).
  - 64-bit `dhash` near-duplicate dedup (`Hamming <= 4`).
  - Eval blocklist exclusion against `suite31_hw` & NorthStar v0.3 `HWM` (`Hamming <= 6`).
  - `VARIANCE.md` real-HW era balance: `<=18c <= 45%`, `19c >= 20%`, `20c_21c >= 35%`, `era=unknown <= 5%`.
- **Encoding:** `1024px` long-edge RGB JPEG `q=82` (`~158 KB/page`) packed into `2.0 GB` uncompressed WebDataset `.tar` shards (`3` shards, `<= 4.8 GB` total).

### Full `~190k` 2-Wave Rolling Rotation (`<= 75 GB` Peak HF Budget)
Only unlocked if **Gate 0c PROMOTES**:
- **Wave 1 (`~95k` pages, `<= 20 GB` on HF):** `10` uncompressed `2.0 GB` `.tar` shards uploaded to `datasets/exp_ssl02/wave0/`. Train Wave 1, verify milestone checkpoint on HF, then **delete `datasets/exp_ssl02/wave0/` from HF**.
- **Wave 2 (`~95k` pages, `<= 20 GB` on HF):** Upload `datasets/exp_ssl02/wave1/` (`<= 20 GB`), resume SSL pretraining, verify final checkpoint on HF, then delete `wave1/`.
- **Peak HF Storage Footprint:** Existing repo artifacts + `<= 20 GB` active SSL wave = strictly **`<= 75 GB`** at all times.

---

## 4. Exact Reproducible Commands

### Step 1: Dry-Run & Pack Phase-0 Shards (CPU, local)
```powershell
# Dry-run verification (zero disk writes)
.\.venv\Scripts\python.exe tmp-train\mvd\pack_ssl_phase0_shards.py `
  --hw-manifests D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl `
  --digital-manifests D:\tmp\uni_fullpage_iter24.jsonl `
  --out-dir D:\tmp\mega_corpus_200gb\ssl_phase0_shards `
  --target-hw 25000 --target-digital 5000 `
  --long-edge 1024 --jpeg-quality 82 `
  --shard-max-bytes 2000000000 --max-total-bytes 4800000000 `
  --dedup-hamming 4 --eval-hamming 6 --strict-era --dry-run
```

### Step 2: Gate 0a Pre-SFT SSL Pretrain (Colab A100, `<= 10 CU`, after Gate -1)
```bash
python3 -u /content/repo/tmp-train/mvd/pretrain_ijepa_rism_v2.py \
  --preset pro200m \
  --image-dir /content/data/ssl_phase0_unpacked \
  --out-dir /content/runs/exp_ssl02_phase0 \
  --steps 4000 --batch-size 4 --grad-accum 2 --max-dim 1024 \
  --optimizer muon --lr 3e-4 --weight-decay 0.04 --warmup-steps 200 \
  --disable-random-gram --stroke-hog-weight 0.25 \
  --router-cons-weight 0.2 --router-loss-mode kl \
  --vicreg-var-weight 1.0 --vicreg-cov-weight 0.04 \
  --asymmetric-photo-view --aspect-locked-crop \
  --mask-ratio-min 0.40 --mask-ratio-max 0.50 \
  --min-mem-erank 8.0 --erank-collapse-patience 2 --erank-collapse-action stop \
  --bf16 --grad-checkpoint --save-every 1000 --save-every-minutes 5.0 --log-every 25 --seed 42
```

### Step 3: Gate 0b Frozen Probes (CPU, `0 CU`)
```powershell
.\.venv\Scripts\python.exe tmp-train\mvd\eval_ssl_probes.py `
  --embeddings-npz D:\tmp\exp_ssl02_phase0\probe_embeddings.npz `
  --out-json D:\tmp\exp_ssl02_phase0\gate0b_probe_report.json
```
