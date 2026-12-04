# PLAN — `EXP-L4`: Clean 3-Term Smooth Multiplicative RLVR (`v24_clean`) Post-Training (`2026-12-04T16-20-exp-l4-clean-rlvr-v24`)

- **Experiment ID:** `EXP-L4` (`2026-12-04T16-20-exp-l4-clean-rlvr-v24`)
- **Tier:** Tier 1 — Post-Training Verifier Simplification & Anti-Reward-Hacking (Sub-Shift 3A)
- **Status:** `PLANNED (QUEUED AFTER iter24_s2 BEST EMA)`
- **Code Module:** `tmp-train/mvd/rlvr_clean_verifier.py` (`--verifier-version v24_clean` in `tmp-train/mvd/train_grpo_rlvr.py`)
- **Dependencies:** `iter24_s2` best EMA checkpoint + `datasets/iter24/` (`bekern-full` manifest + shards on HF)

---

## 1. Hypothesis & Reward Formulation

Prior RLVR runs (`EXP-L1`, `EXP-L2`, `EXP-L3`) used a 13-weight additive verifier (`v2` + `v23` penalties) where overlapping penalty terms (`rbe`, `staff_drop`, `dropped_sys`, `schema_staff_def`, `header_body_staff`, `voice_overflow`) could over-penalize near-perfect full-page rollouts with a single syntax slip below short truncated stubs, and unlabeled rollouts (`--unlabeled-frac > 0`) introduced structural reward hacking.

`EXP-L4` replaces the additive stack with the orthogonal, zero-cliff **3-term smooth multiplicative verifier (`v24_clean`)**:

- **Negative-Control branch (`is_neg_control=True`):**
  $$R = +1.0 \quad \text{iff } |\text{non\_schema}(\text{pred})| = 0 \land \text{terminated\_eos}, \quad \text{else } -1.0$$
- **Music branch (`is_neg_control=False`):**
  $$R = S_{\text{content}} \cdot G_{\text{struct}}$$
  - $S_{\text{content}} = 0.60 \cdot \text{DP\_Note\_F1} + 0.25 \cdot \text{tok\_lcs} + 0.15 \cdot \text{expr\_l3\_f1}$ (when `layer_mask == 15`; `0.70 / 0.30` otherwise), where `DP_Note_F1` uses banded Needleman-Wunsch (`band = max(16, |M_p - M_r| + 8)`, capped `<= 128` measures) over `(staff, voice, step, oct, alter, dur)` multisets.
  - $G_{\text{struct}} = 0.25 + 0.75 \cdot (\text{strict\_syntax\_ok} + \text{staff\_consist\_ok} + \text{eos\_no\_loop\_ok} + r_{\text{meter}}) / 4.0 \in [0.25, 1.0]$ (smooth floor — zero hard cliff; a 95%-accurate page with 1 syntax slip scores `~0.77 >> 0.08` for a 1-bar stub).
- **Pure Labeled Rollouts + Low-Variance Gradients:** `--unlabeled-frac 0.0` (zero unlabeled structural hacking) and `--grad-accum 8` (`eff_pages = 8`, `32` rollouts per optimizer step at `G = 4`).

---

## 2. Platform Chosen, Compute Budget & Pre-Launch Gate

- **Platform:** **Google Colab `H100 -> A100`** (BF16 native; `NO --torch-compile`, `NO --channels-last`).
- **Budget:** `~18–25 CU` for `400–800` Dr. GRPO optimizer steps (`--grad-accum 8`, `G = 4`, `--max-len 1536`, `--kl-beta 0.04`).
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--max-steps 20 --log-every 1 --save-every 999999`: verify `0` NaNs, reward monotonicity, `zero_var_frac < 0.35`, `< 3 ms/sample` CPU verifier overhead, and peak VRAM `<= 36 GB` (A100) / `<= 72 GB` (H100).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-l4-clean-rlvr-v24`
- **Local Eval Output Dir:** `D:\tmp\exp-l4-clean-rlvr-v24\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T16-20-exp-l4-clean-rlvr-v24.json`
  - Checkpoints: `checkpoints/exp_l4_clean_rlvr_v24/`
  - Eval JSONs: `evals/2026-12-04T16-20-exp-l4-clean-rlvr-v24_{ns_v03,suite31_hw}.json`

---

## 4. Exact Launch Command

```bash
python3 -u tmp-train/mvd/train_grpo_rlvr.py \
  --init-from /content/ckpts/iter24_s2_best_ema.pt \
  --preset iter16_pro200m --bekern-full --aniso-patch-merger \
  --max-mem-tokens 6144 \
  --manifest /content/data/uni_fullpage_iter24_colab.jsonl \
  --verifier-version v24_clean \
  --unlabeled-frac 0.0 \
  --group-size 4 --batch-size 1 --grad-accum 8 \
  --max-len 1536 --temperature 0.7 --top-p 0.95 \
  --kl-beta 0.04 --lr 1e-5 --dr-grpo --zero-var-skip \
  --bf16 --grad-checkpoint \
  --max-steps 800 --save-every 200 --log-every 10 \
  --out-dir /content/out/exp_l4_clean_rlvr_v24
```

---

## 5. Falsifiable Evaluation Gate & Decision Tree

Evaluate checkpoints at steps `200`, `400`, `600`, `800` on **NorthStar v0.3 (`261p`)** + **`suite31_hw` (`90p`)** under BOTH `--raw-decode` and guarded decode:

- **PROMOTE:** Beats `iter24_s2` base EMA on `NS v0.3 >= +1.5` AND `HWM >= +1.5 Q` (or `HW11_valid >= +1.5 pp`), preserves `S_expr_text` within `>= -0.01`, keeps `24/24` NC PASS (`NMHR == 0.0%`), and reduces `CFR_HWM` → promote `v24_clean` as the permanent default RLVR verifier and retire the 13-weight `v23` additive stack.
- **ITERATE:** Improves `HWM` / `HW11_valid` but drops `S_expr_text > 0.015` or stalls on `CDR/RWP` → sweep `kl_beta ∈ {0.02, 0.06}` or `expr_l3_f1` weight `0.15 -> 0.20`.
- **DISCARD:** Lags `iter24_s2` base EMA on both `NS v0.3` and `HW11_valid` at `400` and `800` steps → keep `iter24_s2` EMA and diagnose reward/advantage variance before further RLVR.
