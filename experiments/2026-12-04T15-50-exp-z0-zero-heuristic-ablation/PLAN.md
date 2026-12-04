# PLAN — `EXP-Z0`: 3-Arm De-Confounded Pure-CE vs Kitchen-Sink vs `SigLIP2-SO400M-NaFlex` Vision Backbone Ablation (`2026-12-04T15-50-exp-z0-zero-heuristic-ablation`)

- **Experiment ID:** `EXP-Z0` (`2026-12-04T15-50-exp-z0-zero-heuristic-ablation`)
- **Tier:** Tier 0 — Foundational Architectural & Simplicity Fork (triggered by 10-agent Meta-Audit + `EXP-A01+A12` `DISCARD`; revised after `Shift1-Scrutinizer` `MODIFY` audit)
- **Status:** `READY TO LAUNCH ON COLAB SLOT 1/2 (AFTER iter24 DATA BUILD)`
- **Implementation:** `tmp-train/mvd/siglip2_naflex_omr.py` + `--vision-backbone siglip2_naflex` in `tmp-train/mvd/uni_omr_v2.py` & `tmp-train/mvd/train_uni_v2.py` (CPU unit-tested via `tmp-train/mvd/test_exp_z0_siglip2_naflex.py`)
- **Dependencies:** `datasets/iter24/` (`bekern-full` manifest + shards on HF), `iter23_s2_step_002000_ema.pt`

---

## 1. Hypothesis & Experimental Design

Our 10-agent Meta-Audit and the empirical `DISCARD` of `EXP-A01+A12` (`NS v0.3 47.85 < 49.03 / 52.47`, `HW11_valid 0.4757/0.4067 < 0.5023/0.4186`) surfaced two critical, untested structural questions:
1. **Stage-2 Pure-CE vs Kitchen-Sink (Arm B vs Arm A):** Controlling 1-to-1 for optimizer LRs, WSD schedule (`steps=6000`, evaluated at `2k`), `tok_dropout=0.12`, and `EXP-U02` real substrates (`prob=0.40`), do our auxiliary loss multipliers (`state/expr/struct`, `mtp`, `bd3`, `stroke_hog`, `saliency`, `sys_y/sys_count/staff_seg`, `rkl`, `label_smoothing`, `cass`, `mixstyle`, dynamic routing) help or hurt Stage-2 generalization on real HW? Evaluating BOTH under `--raw-decode` and guarded directly quantifies **heuristic debt (`NS_guarded - NS_raw`)**. Note: because both arms warm-start from `iter23_s2 2k` EMA, this is strictly a **Stage-2 Pure-CE ablation** (not from-scratch).
2. **Pretrained Dynamic-Aspect `SigLIP2-SO400M-NaFlex` Vision Backbone (Arm C / Option C2):** Why we pivoted Arm C from `Qwen2.5-VL-3B` to **Option C2 (`google/siglip2-so400m-patch16-naflex` + warm-started `pro200m` `bekern-full` decoder)**:
   - **`4×` cheaper (`~15–20 CU` vs `~60–80 CU`)** and **`15×` faster eval (`~15 min` vs `~4 h`)** on NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`).
   - **Preserves `16px` patch acuity** (vs `28px` coarse Qwen2.5-VL patches that smear 16th-note beams, accidentals, and dense archival staves).
   - **ZERO `InkTokenRouter` and ZERO custom conv stem:** native NaFlex aspect-ratio-preserving full patch grid (`max_num_patches=1536`, `1152 -> 768` via single `RMSNorm + Linear` projection + `FourierCoordMLP` 2D coords).
   - **Native `747`-vocab `bekern-full` + `--raw-decode` + direct `TopKTeacherCache` logit-KD** to `< 55 MB` `edge85m` WebGPU student (zero BPE mismatch, zero custom eval forks).

### 3 Controlled Arms (Identical `iter24` Data, Matched WSD Curve, Checkpoint & Eval at `2,000` Steps, `eff_bs=16`)

| Arm | Model & Training Recipe | Controlled vs Ablated Variables | Eval Protocol |
|---|---|---|---|
| **Arm A (Control)** | `iter24_s2` `pro200m` (`train_uni_v2.py`, warm-start from `iter23_s2 2k` EMA) | Full kitchen-sink (`struct/state/expr` loss weights, `mtp`, `stroke_hog`, `saliency`, `sys_y/sys_count/staff_seg`, `InkTokenRouter`, `mixstyle`, `EXP-U02` substrates, `EXP-U05` KL-Lock) | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) under BOTH **guarded** AND **`--raw-decode`** |
| **Arm B (De-Confounded Stage-2 Pure-CE `pro200m`)** | `pro200m` (`train_uni_v2.py`, same warm-start & `iter24` data) | **1-to-1 matched with Arm A:** `--muon-lr 1.5e-4 --lr 1.0e-4 --warmup-steps 300 --wsd-decay-frac 0.30 --steps 6000` (stop/eval at `2k`), `--tok-dropout 0.12`, `--real-substrate-dir ... --real-substrate-prob 0.40`. **Stripped to Pure-CE:** `state=expr=struct=1.0`, `mtp=0.0`, `bd3=0.0`, `stroke_hog=0.0`, `saliency=0.0`, `sys_y=sys_count=staff_seg=0.0`, `rkl=0.0`, `label_smoothing=0.0`, `cass=0.0`, `mixstyle=0.0`, `--no-dynamic-routing` | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) under BOTH **`--raw-decode`** AND **guarded** |
| **Arm C (Option C2: `SigLIP2-SO400M-NaFlex` + Warm-Started `pro200m` Decoder, Pure-CE)** | `UniOMRv2Net` with `--vision-backbone siglip2_naflex` (`google/siglip2-so400m-patch16-naflex`, Apache-2.0) + warm-started `iter23_s2 2k` `bekern-full` decoder (`strict=False`) | **ZERO `InkTokenRouter`, ZERO custom conv stem, Pure-CE ONLY:** same `iter24` data, same Pure-CE loss stack as Arm B, `--siglip2-max-patches 1536`, `--grad-checkpoint`, BF16 (`B=2..4` fits `18–24 GB` on A100 40GB), native `747`-vocab `bekern-full` | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) under BOTH **`--raw-decode`** AND **guarded** (native `eval_uni_northstar_infer.py`) |

---

## 2. Platform Chosen, Compute Budget & Pre-Launch Gate

- **Platform:** **Google Colab `H100 -> A100`** (strictly zero L4 fallback; BF16 native; `NO --torch-compile`, `NO --channels-last`).
- **Budget:** `~30–40 CU` total for Arms B + C (`~15–20 CU` each for `2k` steps on A100/H100; Arm A reuses `iter24_s2` Slot 1 control run — zero duplicate compute; extend winner(s) to `4k–6k` only if `2k` clears gate).
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` on Arm B and Arm C before committing to `2k` steps: verify `0` NaNs, `GPU util >= 85%`, `data-wait <= 15%`, peak VRAM `<= 36 GB` (A100 40GB; target `18–24 GB` with `--grad-checkpoint`) / `<= 72 GB` (H100), and finite monotonically decreasing CE loss.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Sessions:** `exp-z0-arm-b-purece`, `exp-z0-arm-c-siglip2` (Arm A reuses `iter24_s2` Slot 1 control run)
- **Local Eval Output Dirs:** `D:\tmp\exp-z0-zero-heuristic\` (`arm_a/`, `arm_b/`, `arm_c/`)
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledgers: `runs/2026-12-04T15-50-exp-z0-arm-{a,b,c}.json`
  - Checkpoints: `checkpoints/exp_z0_arm_b_purece/`, `checkpoints/exp_z0_arm_c_siglip2/`
  - Eval JSONs: `evals/2026-12-04T15-50-exp-z0-arm-{a,b,c}_{ns_v03,suite31_hw}.json`

---

## 4. Required Data & Exact Launch Commands

- **Training Data (Identical Across All 3 Arms):** `datasets/iter24/` (`bekern-full` pure manifest + shards, 100% commercial-allowlist, `0` OOV, `0` eval overlap, `v10_iter24` stratification) + `/content/data/real_substrates` (`--real-substrate-prob 0.40`).
- **Evaluation Benchmarks (STRICTLY NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**

```bash
# Arm B (De-Confounded Stage-2 Pure-CE pro200m — matched WSD curve with Arm A, stop & eval at 2k)
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset iter16_pro200m --bekern-full --aniso-patch-merger \
  --init-from /content/ckpts/iter23_s2_step_002000_ema.pt \
  --manifest /content/data/uni_fullpage_iter24_colab.jsonl \
  --stratified-preset v10_iter24 --max-image-repeats 7 \
  --require-bekern-full-gt --eff-bs 16 --bf16 \
  --muon-lr 1.5e-4 --lr 1.0e-4 --warmup-steps 300 --wsd-decay-frac 0.30 --steps 6000 \
  --tok-dropout 0.12 \
  --real-substrate-dir /content/data/real_substrates --real-substrate-prob 0.40 \
  --state-token-loss-weight 1.0 --expr-token-loss-weight 1.0 --struct-token-loss-weight 1.0 \
  --mtp-loss-weight 0.0 --bd3-repair-weight 0.0 --stroke-hog-weight 0.0 \
  --saliency-loss-weight 0.0 --sys-y-loss-weight 0.0 --sys-count-loss-weight 0.0 \
  --staff-seg-loss-weight 0.0 --pseudo-struct-rkl-weight 0.0 \
  --label-smoothing 0.0 --cass-prob 0.0 --mixstyle-prob 0.0 \
  --no-dynamic-routing \
  --gpu-ema-decay 0.99 --gpu-ema-every 1 --save-every-minutes 5.0 \
  --out-dir /content/out/exp_z0_arm_b

# Arm C (Option C2: SigLIP2-SO400M-NaFlex + Warm-Started pro200m bekern-full Decoder, Pure-CE)
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset iter16_pro200m --bekern-full \
  --vision-backbone siglip2_naflex \
  --siglip2-model-id google/siglip2-so400m-patch16-naflex \
  --siglip2-max-patches 1536 \
  --grad-checkpoint \
  --init-from /content/ckpts/iter23_s2_step_002000_ema.pt \
  --manifest /content/data/uni_fullpage_iter24_colab.jsonl \
  --stratified-preset v10_iter24 --max-image-repeats 7 \
  --require-bekern-full-gt --eff-bs 16 --bf16 \
  --muon-lr 1.5e-4 --lr 1.0e-4 --warmup-steps 300 --wsd-decay-frac 0.30 --steps 6000 \
  --tok-dropout 0.12 \
  --real-substrate-dir /content/data/real_substrates --real-substrate-prob 0.40 \
  --state-token-loss-weight 1.0 --expr-token-loss-weight 1.0 --struct-token-loss-weight 1.0 \
  --mtp-loss-weight 0.0 --bd3-repair-weight 0.0 --stroke-hog-weight 0.0 \
  --saliency-loss-weight 0.0 --sys-y-loss-weight 0.0 --sys-count-loss-weight 0.0 \
  --staff-seg-loss-weight 0.0 --pseudo-struct-rkl-weight 0.0 \
  --label-smoothing 0.0 --cass-prob 0.0 --mixstyle-prob 0.0 \
  --gpu-ema-decay 0.99 --gpu-ema-every 1 --save-every-minutes 5.0 \
  --out-dir /content/out/exp_z0_arm_c

# Zero-Heuristic vs Guarded Eval (Local RTX 4080S — IDENTICAL native runner for ALL 3 arms!)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt <CKPT> --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json --pred-dir <OUT>_raw --raw-decode
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt <CKPT> --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json --pred-dir <OUT>_guarded
```

*(Note: Both Arm B and Arm C use `--steps 6000` so the WSD LR schedule matches Arm A `iter24_s2` 1-to-1 at step `2,000`; stop/pause at `step_002000_ema.pt` for the 2k gate evaluation, and only continue past `2k` if the arm clears the gate.)*

---

## 5. 5-Minute Checkpointing & HF Auto-Resume

- All arms write atomic checkpoints every `5.0 min` (`--save-every-minutes 5.0`), sync to HF every `10 min` + on `SIGTERM`, and auto-resume from HF `latest/` on Colab VM restart.
- Arm C checkpoints embed `cfg.siglip2_vision_config` with `siglip2_pretrained=False`, so resuming or evaluating on Local RTX 4080S is 100% offline with zero Hugging Face Hub downloads.

---

## 6. Falsifiable Evaluation Gate & Decision Tree

Every arm reports: `NS v0.3 (raw)`, `NS v0.3 (guarded)`, **Heuristic Debt `Δ_heur = NS_guarded - NS_raw`**, `HWM`, `CFR_HWM`, `24/24 NC`, `suite31_hw` `HW11_valid (c/p)` & `PR (c/p)`, and ms/page latency.

- **PROMOTE ARM B (Strip Kitchen-Sink):** Arm B matches or beats Arm A within `±0.5 NS` (or beats Arm A on `NS_raw` / `HW11_valid`) → **permanently strip dead loss multipliers & aux heads** from `iter25` flagship for a cleaner, faster Stage-2 Pure-CE trainer!
- **PROMOTE ARM C (Pivot Vision Backbone to `SigLIP2-SO400M-NaFlex`):** Arm C beats Arm A/B on `HWM >= +3.0 Q` OR `HW11_valid >= +3.0 pp` at `2k` steps (with `24/24` NC PASS) → **promote `SigLIP2-SO400M-NaFlex + pro200m decoder` to primary flagship teacher**, and distill directly via `TopKTeacherCache` logit-KD into `< 55 MB` `edge85m` WebGPU student!
- **KEEP ARM A (Keep Selective Heuristics):** Arm A beats Arm B by `> +2.0 NS_raw` AND beats Arm C → isolate which specific loss term drove the gap via 1-factor leave-one-out rather than stacking new micro-heads.
- **DISCARD ARM C:** Arm C lags Arm A/B by `> 3.0 NS` with no HW lift → archive `SigLIP2-NaFlex` and focus compute on data scaling (`mega_corpus_200gb` + `EXP-U01` GOLD) + RLVR (`EXP-L3`/`L4`).
