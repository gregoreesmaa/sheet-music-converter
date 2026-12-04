# PLAN — `EXP-Z0`: 3-Arm Zero-Heuristic Pure-CE vs Kitchen-Sink vs Pretrained Dynamic-Res VLM (`Qwen2.5-VL-3B`) Ablation (`2026-12-04T15-50-exp-z0-zero-heuristic-ablation`)

- **Experiment ID:** `EXP-Z0` (`2026-12-04T15-50-exp-z0-zero-heuristic-ablation`)
- **Tier:** Tier 0 — Foundational Architectural & Simplicity Fork (triggered by 10-agent Meta-Audit + `EXP-A01+A12` `DISCARD`)
- **Status:** `PLANNED (READY AFTER iter24 DATA BUILD)`
- **Baseline Commit:** `f0247e4` (all 5 Meta-Audit P0 fixes + `--raw-decode` zero-heuristic eval landed)
- **Dependencies:** `datasets/iter24/` (`bekern-full` manifest + shards on HF), `tmp-train/mvd/trial_qwen_vl_omr.py` (extended for full-page `bekern-full` SFT)

---

## 1. Hypothesis & Experimental Design

Our 10-agent Meta-Audit and the empirical `DISCARD` of `EXP-A01+A12` (`NS v0.3 47.85 < 49.03 / 52.47`, `HW11_valid 0.4757/0.4067 < 0.5023/0.4186`) surfaced two critical, untested structural questions:
1. **Are our 10 auxiliary loss multipliers & `DecodeGuardConfig` heuristics helping or hurting generalization?** Removing heuristic complexity (`struct=state=expr=1.0`, `bd3=0`, `stroke_hog=0`, `rkl=0`, `label_smoothing=0`, `cass=0`, evaluated under BOTH `--raw-decode` and guarded) directly quantifies our **heuristic debt (`NS_guarded - NS_raw`)** and tests whether Pure-CE converges faster and generalizes better on real HW.
2. **Does a pretrained dynamic-resolution 2D-RoPE VLM (`Qwen2.5-VL-3B-Instruct`, Apache-2.0) beat our from-scratch `pro200m` encoder-decoder on real historical HW?** `Qwen2.5-VL-3B` brings massive visual pretraining (handwriting, archival text, dense layouts), native dynamic-resolution 2D-RoPE ViT with **zero `InkTokenRouter`** and **zero OMR-specific micro-heads**, and already has working Apache-2.0 scaffolding in `tmp-train/mvd/trial_qwen_vl_omr.py`.

### 3 Controlled Arms (Identical `iter24` Training Data, `2,000–4,000` Steps, `eff_bs=16`)

| Arm | Model & Training Recipe | Heuristic / Loss Stack | Eval Protocol |
|---|---|---|---|
| **Arm A (Control)** | `iter24_s2` `pro200m` (`train_uni_v2.py`, warm-start from `iter23_s2 2k` EMA) | Full kitchen-sink (`152` flags, `struct/state/expr` loss weights, `InkTokenRouter`, `stroke_hog`, `EXP-U02` substrates, `EXP-U05` KL-Lock) | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) under BOTH **guarded** AND **`--raw-decode`** |
| **Arm B (Zero-Heuristic Pure-CE `pro200m`)** | `pro200m` (`train_uni_v2.py`, same warm-start & `iter24` data) | **Pure CE ONLY:** `state=expr=struct=1.0`, `bd3_repair_weight=0.0`, `stroke_hog_weight=0.0`, `text_aux_loss_weight=0.0` (or pure-CE L3 only), `pseudo_struct_rkl_weight=0.0`, `label_smoothing=0.0`, `cass_prob=0.0`, `saliency_loss_weight=0.0`, `sys_y=sys_count=staff_seg=0.0` | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) under BOTH **`--raw-decode`** AND **guarded** |
| **Arm C (Pretrained Dynamic-Res VLM + Pure-CE)** | `Qwen/Qwen2.5-VL-3B-Instruct` (**Apache-2.0**, native dynamic-res 2D-RoPE ViT, zero `InkTokenRouter`, zero OMR heuristics), LoRA (`r=32, alpha=64`, vision+LLM projections, or full BF16 SFT on H100) fine-tuned with **Pure-CE** on `iter24` `bekern-full` (extending `tmp-train/mvd/trial_qwen_vl_omr.py`) | **Zero OMR heuristics:** pure next-token CE over `bekern-full` text strings, `max_pixels=1280*28*28` (~1280 vision tokens) | NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) with **`--raw-decode`** (pure model + `mscz-rs` export) |

---

## 2. Platform Chosen, Compute Budget & Pre-Launch Gate

- **Platform:** **Google Colab `H100 -> A100`** (strictly zero L4 fallback; BF16 native; `NO --torch-compile`, `NO --channels-last`).
- **Budget:** `~40–60 CU` total across all 3 arms (`~15–20 CU` per arm for `2k` steps on A100/H100; extend winner(s) to `4k` only if `2k` clears gate).
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` on each arm before committing to `2k` steps: verify `0` NaNs, `GPU util >= 85%`, `data-wait <= 15%`, peak VRAM `<= 36 GB` (A100) / `<= 72 GB` (H100), and finite monotonically decreasing CE loss.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Sessions:** `exp-z0-arm-b-purece`, `exp-z0-arm-c-qwen3b` (Arm A reuses `iter24_s2` Slot 1 control run — zero duplicate compute!)
- **Local Eval Output Dirs:** `D:\tmp\exp-z0-zero-heuristic\` (`arm_a/`, `arm_b/`, `arm_c/`)
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledgers: `runs/2026-12-04T15-50-exp-z0-arm-{a,b,c}.json`
  - Checkpoints: `checkpoints/exp_z0_arm_b_purece/`, `checkpoints/exp_z0_arm_c_qwen3b/`
  - Eval JSONs: `evals/2026-12-04T15-50-exp-z0-arm-{a,b,c}_{ns_v03,suite31_hw}.json`

---

## 4. Required Data & Exact Launch Commands

- **Training Data (Identical Across All 3 Arms):** `datasets/iter24/` (`bekern-full` pure manifest + shards, 100% commercial-allowlist, `0` OOV, `0` eval overlap, `v10_iter24` stratification).
- **Evaluation Benchmarks (STRICTLY NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**

```bash
# Arm B (Zero-Heuristic Pure-CE pro200m, 2k-4k steps on Colab A100/H100)
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset iter16_pro200m --bekern-full --aniso-patch-merger \
  --init-from /content/ckpts/iter23_s2_step_002000_ema.pt \
  --manifest /content/data/uni_fullpage_iter24_colab.jsonl \
  --stratified-preset v10_iter24 --max-image-repeats 7 \
  --require-bekern-full-gt --steps 2000 --eff-bs 16 --bf16 \
  --state-token-loss-weight 1.0 --expr-token-loss-weight 1.0 --struct-token-loss-weight 1.0 \
  --label-smoothing 0.0 --cass-prob 0.0 --bd3-repair-weight 0.0 \
  --stroke-hog-weight 0.0 --saliency-loss-weight 0.0 \
  --sys-y-loss-weight 0.0 --sys-count-loss-weight 0.0 --staff-seg-loss-weight 0.0 \
  --pseudo-struct-rkl-weight 0.0 \
  --gpu-ema-decay 0.99 --gpu-ema-every 1 --save-every-minutes 5.0 \
  --out-dir /content/out/exp_z0_arm_b

# Arm C (Qwen2.5-VL-3B-Instruct Apache-2.0, Pure-CE on iter24 full-page bekern-full)
python3 -u tmp-train/mvd/trial_qwen_vl_omr.py \
  --mode lora_sft --model-id Qwen/Qwen2.5-VL-3B-Instruct \
  --fullpage-manifest /content/data/uni_fullpage_iter24_colab.jsonl \
  --max-pixels 1003520 --lora-r 32 --lora-alpha 64 --steps 2000 --bf16 \
  --save-every-minutes 5.0 --out-dir /content/out/exp_z0_arm_c

# Zero-Heuristic vs Guarded Eval (Local RTX 4080S)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt <CKPT> --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json --pred-dir <OUT>_raw --raw-decode
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt <CKPT> --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json --pred-dir <OUT>_guarded
```

---

## 5. 5-Minute Checkpointing & HF Auto-Resume

- All arms write atomic checkpoints every `5.0 min` (`--save-every-minutes 5.0`), sync to HF every `10 min` + on `SIGTERM`, and auto-resume from HF `latest/` on Colab VM restart.

---

## 6. Falsifiable Evaluation Gate & Decision Tree

Every arm reports: `NS v0.3 (raw)`, `NS v0.3 (guarded)`, **Heuristic Debt `Δ_heur = NS_guarded - NS_raw`**, `HWM`, `CFR_HWM`, `24/24 NC`, `suite31_hw` `HW11_valid (c/p)` & `PR (c/p)`, and ms/page latency.

- **PROMOTE ARM B (Strip Kitchen-Sink):** Arm B matches or beats Arm A within `±0.5 NS` (or beats Arm A on `NS_raw` / `HW11_valid`) → **permanently strip dead loss multipliers & aux heads** from `iter25` flagship for a cleaner, faster Pure-CE trainer!
- **PROMOTE ARM C (Pivot Backbone to Pretrained Dynamic-Res VLM):** Arm C beats Arm A/B on `HWM >= +3.0 Q` OR `HW11_valid >= +3.0 pp` at `2k` steps (with `24/24` NC PASS) → **promote `Qwen2.5-VL-3B` (Apache-2.0) to primary flagship track** (full-page teacher + distillation to edge WebUI student)!
- **KEEP ARM A (Keep Selective Heuristics):** Arm A beats Arm B by `> +2.0 NS_raw` AND beats Arm C → isolate which specific loss term drove the gap via 1-factor leave-one-out rather than stacking new micro-heads.
- **DISCARD ARM C:** Arm C lags Arm A/B by `> 5.0 NS` or `> 4×` slower latency with no HW lift → archive `Qwen2.5-VL-3B` and focus compute on data scaling (`mega_corpus_200gb` + `EXP-U01` GOLD) + RLVR (`EXP-L3`/`L4`).
