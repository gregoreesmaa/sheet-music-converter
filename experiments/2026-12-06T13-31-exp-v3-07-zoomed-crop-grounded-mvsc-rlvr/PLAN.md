# PLAN: `EXP-V3-07` — Vision-Grounded RLVR (Asymmetric 2–3× Zoomed Per-System Crop MVSC + Fixed `BekernFull` DensePRM)

- **Experiment ID:** `2026-12-06T13-31-exp-v3-07-zoomed-crop-grounded-mvsc-rlvr`
- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: ["EXP-L6b"]`
- **Baseline Commit SHA:** `5607901` (`master`, prior to `EXP-V3-07` code PR)
- **Target Tag:** `exp_v3_07_zoomed_mvsc_rlvr`

---

## 1. Platform Chosen & Rationale

- **Platform:** **Google Colab Pro+ — `A100-SXM4-40GB` (or `H100` if available), native `BF16` ONLY** (`0` L4/T4 fallback).
- **Rationale:**
  - `EXP-L6-Unified` (`RLVR-Next` with `group_size=4`, `ppo_epochs=2`, `max_mem_tokens=6144`, `max_len=1536`) ran cleanly on Colab A100 at `~95 s/step` (`~10.5 h` for `400` steps, `0` OOMs).
  - Adding 2–3× zoomed per-system crop anchor views increases encoder/rollout compute by an estimated `10–25%` (`~105–120 s/step`, `~11.5–13.3 h` wall-clock for `400` steps, `~85–110` Colab CU).
  - Matching `EXP-L6b`'s exact A100 BF16 hardware + `400`-step budget guarantees a clean apples-to-apples comparison on `iter26b_s2 4k` EMA.
  - All evaluations (`NorthStar v0.3` `261p` + `suite31_hw` `90p` at `step 200` and `step 400` EMA) run locally on **RTX 4080 SUPER** (zero Colab CU burn for eval).

---

## 2. Identifiers for Follow-Up Queries (Zero-Prior-Context Handoff)

*(Update live session fields immediately upon launch and commit/push.)*

- **Colab Session:** `TBD (e.g. colab-exp-v3-07-a100)` — query via `.\.venv\Scripts\colab.exe` per `.agents/skills/cloud-colab/SKILL.md`.
- **Launcher Script (to add in this folder before launch):** `experiments/2026-12-06T13-31-exp-v3-07-zoomed-crop-grounded-mvsc-rlvr/launch_exp_v3_07.ps1` (derived from `experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/launch_exp_l6_unified.ps1`).
- **Hugging Face Repo:** `gregoreesmaa/sheet-music-converter-omr` (Private Dataset Hub)
  - Run ledger: `runs/exp_v3_07_zoomed_mvsc_rlvr.json`
  - Rolling latest ckpt: `checkpoints/exp_v3_07_zoomed_mvsc_rlvr/latest/`
  - Milestone ckpts: `checkpoints/exp_v3_07_zoomed_mvsc_rlvr/milestones/step_000200_ema.pt`, `step_000400_ema.pt`
  - Eval JSONs: `evals/exp_v3_07_zoomed_mvsc_rlvr_step{200,400}_{northstar_v03,suite31_hw}.json`
- **Local Staging & Eval Dirs (`D:\tmp\` — NEVER `C:`):**
  - Launch spec staging: `D:\tmp\colab-exp-v3-07\`
  - Pulled milestones: `D:\tmp\exp-v3-07-milestones\`
  - NorthStar v0.3 eval outputs: `D:\tmp\northstar-eval-runs-v0.3\exp_v3_07_{200,400}_ema\`
  - Suite31_hw eval outputs: `D:\tmp\uni-omr-suite31-ood\exp_v3_07_{200,400}_ema\`

---

## 3. Pre-Launch Code Changes & Unit-Test Gate (Single Variable Scope)

Before launching, implement and unit-test the following isolated changes in `tmp-train/mvd/train_grpo_rlvr.py` (gated behind explicit CLI flags so `EXP-L6b` defaults remain bit-compatible):

1. **Asymmetric 2–3× Zoomed Per-System Crop MVSC (`make_multiview_image_batch` `L1416–1456` & `compute_mvsc_group_rewards` `L1531–1635`):**
   - Add `--mvsc-zoom-anchor` (default off; enabled in `EXP-V3-07`), `--mvsc-zoom-scale-min 2.0`, `--mvsc-zoom-scale-max 3.0`, `--mvsc-anchor-weight 2.5`.
   - For unlabeled pages, extract per-system vertical bands using `SysYHead` predicted system Y-boundaries (with horizontal-projection ink-density fallback when `SysYHead` yields `< 2` systems), crop with safety margin, and upsample `2.0–3.0×` (capped at `max_mem_tokens=6144`) as **tier-2 high-res anchor view(s)** alongside standard full-page weak/strong views.
   - Roll out the policy on the zoomed per-system crop(s) and stitch/align per-system predicted bars into a system-aligned anchor sequence.
   - In `compute_mvsc_group_rewards`, weight edges to the zoomed anchor view by `mvsc_anchor_weight = 2.5` (and asymmetric direction: full-page rollouts are scored heavily against the zoomed anchor's pitch/accidental/clef bars via `DP_Note_F1` + `LCS`, while zoomed anchor rollouts are NOT pulled down toward coarse full-page hallucinations).
   - Keep anti-collapse floor (`>= 12` notes/sys, `rest_ratio <= 0.35`, `>= 6` unique tuples, `>= 2` passing rollouts) and Rust `assembly-serialize` compile gate (`4.0×` valid / `0.25×` uncompilable).
2. **Fixed `BekernFullGrammarState` `DensePRM` + `_LEGACY_FSA_VOCAB` Cleanup:**
   - Remove `_LEGACY_FSA_VOCAB` filtering in `compute_unlabeled_rlvr_reward` (`L846`) and `_compute_r_meter` (`L209`) when `--bekern-full` is active so tuplets, chords, and full-vocab tokens are never silently stripped before meter/grammar scoring; route through `BekernFullGrammarState(strict=False, allow_percussion_tab=True, max_tuplet_depth=2)` consistently with `_walk_parse_and_meter_per_bar` (`L1816`).
   - Verify `compute_dense_prm_token_rewards` (`L1960–2042`) aligns per-bar spans accurately with zoomed-anchor bar F1 when `is_unlabeled=True` (giving localized bar-level pitch/accidental credit on unlabeled pages instead of only `r_meter + r_staff + sys_ok` at `L2034`).
   - Verify `_EXPR_L23_TOKENS` preservation (`count_expr_text_tokens` `L2115–2136` + `--expr-preserve-weight 0.25`) remains active and unaffected by zoomed-crop stitching.
3. **Optional Lightweight Left-Margin Clef/Key Visual Consistency Check (`--mvsc-clef-key-check`):**
   - Crop the left `15%` of each zoomed system band (clef + key signature region) and verify clef/key-signature token consistency between the zoomed anchor header/system-start and full-page rollout header (`r_hdr` bonus/penalty in `DensePRM` `L2003–2010`), zero extra model parameters.
4. **CPU Unit-Test Gate (Mandatory before GPU launch):**
   - Add unit tests in `tmp-train/mvd/test_train_grpo_rlvr.py` covering: (a) zoomed crop geometry & `SysYHead`/projection fallback, (b) asymmetric anchor reward gives strictly negative advantage to full-page accidental/pitch errors vs zoomed anchor, (c) `BekernFull` tuplet/chord tokens preserved through `DensePRM` and `compute_unlabeled_rlvr_reward` (zero `_LEGACY_FSA_VOCAB` stripping), (d) `is_neg_control=True` bypasses zoomed MVSC & DensePRM (`r_tok == 0`), (e) `_EXPR_L23_TOKENS` preservation intact.
   - Run `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_train_grpo_rlvr.py -q` — must pass `100%`, then commit & push before launching.

---

## 4. Required Training & Eval Data (100% Matched to `EXP-L6b`)

- **Base Checkpoint (`--init-from`):**
  - `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (HF Private Hub; `-PureCEKeepSysStruct`, `fullpage_hw_val SER = 0.4983`, `fullpage_val SER = 0.2631`).
- **Training Shards (identical to `EXP-L6b`, permissive commercial-clean only, ZERO `CC-BY-NC`, ZERO quarantined pools):**
  1. `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` (labeled curriculum + negative controls)
  2. `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` + `manifest_shard_04.jsonl` (synthetic HW anchor)
  3. `datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar` + `rlvr_megacorp_unlabeled_10k.jsonl` (`10,000` unlabeled real pure-HW pages, `12/12` eyeball QA verified, music-only)
- **Eval Benchmarks (STRICT — v0.2 retired):**
  - **OMR-NorthStar v0.3** (`261` pages, `24/24` negative controls, `--no-strict-validate` on `dev-v1`, assert `rust_pages == n_pages`).
  - **`suite31_hw`** (`90` pages: `31` printed + `14` real HW × `clean`/`photo`, via `suite31_hw_manifest.json`).

---

## 5. Mandatory Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`)

Before committing to the full `400`-step A100 run, execute a 20-step perf + parity check on the target A100:
- **Throughput Gate:** `GPU util >= 85%`, `data-wait <= 15%`, step time `<= 120 s/step` (`<= 25%` overhead vs `EXP-L6b`'s `~95 s/step`), `0` OOMs, finite loss/grad norms.
- **Parity Gate:** Verify `compile_ok_rate`, `floor_pass_rate`, and `anchor_vs_full_dp_f1` are logged every 5 steps, `zero_var_skip` rate `< 25%`, and `neg_control` rows strictly bypass zoomed MVSC + DensePRM.
- **Record Measured Perf Here Before Full Launch:** `TBD (steps/s, s/step, peak VRAM GB, GPU util %, data-wait %)`.

---

## 6. Exact Launch Command & Hyperparameters

Identical to `EXP-L6b` (`launch_exp_l6_unified.ps1`) with **only** the `EXP-V3-07` vision-grounded MVSC + fixed `BekernFull` DensePRM flags added (and `--save-every-minutes 5.0` enforced):

```bash
python -u tmp-train/mvd/train_grpo_rlvr.py \
  --init-from /content/work/init_step_004000_ema.pt \
  --out-dir /content/work/out_exp_v3_07 \
  --preset iter15_pro200m \
  --bekern-full \
  --aniso-patch-merger \
  --max-mem-tokens 6144 \
  --max-len 1536 \
  --verifier-version v23 \
  --enable-v23-struct-rewards \
  --grad-accum 2 \
  --dr-grpo \
  --zero-var-skip \
  --zero-var-retries 1 \
  --ppo-epochs 2 \
  --loss-norm token \
  --kl-token-mean \
  --clip-low 0.20 \
  --clip-high 0.28 \
  --stratified-temps 0.6,0.8,1.0,1.2 \
  --dense-prm \
  --dense-prm-alpha 0.35 \
  --dense-prm-bekern-full \
  --unlabeled-multiview \
  --unlabeled-compile-gate \
  --mvsc-zoom-anchor \
  --mvsc-zoom-scale-min 2.0 \
  --mvsc-zoom-scale-max 3.0 \
  --mvsc-anchor-weight 2.5 \
  --mvsc-clef-key-check \
  --expr-preserve-weight 0.25 \
  --hw-curriculum \
  --photo-aug-prob 0.50 \
  --unlabeled-frac 0.30 \
  --group-size 4 \
  --temperature 0.85 \
  --top-p 0.95 \
  --kl-beta 0.05 \
  --lr 4e-6 \
  --warmup-steps 20 \
  --min-lr-ratio 0.1 \
  --ema-decay 0.995 \
  --max-steps 400 \
  --save-every 200 \
  --save-every-minutes 5.0 \
  --log-every 5 \
  --grad-checkpoint \
  --bf16 \
  --seed 42
```

---

## 7. 5-Minute Checkpointing, HF Auto-Resume & Eval Commands

- **Atomic Local Checkpointing:** `--save-every-minutes 5.0` writes `latest.pt` and `latest_ema.pt` via `.tmp` → `os.replace` every 5 minutes, plus permanent milestones at `step 200` and `step 400`.
- **Ephemeral Colab HF Sync & Auto-Resume (MANDATORY):**
  - On startup, the remote driver checks `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_v3_07_zoomed_mvsc_rlvr/latest/` and automatically passes `--resume <local_latest.pt>` if found.
  - Background uploader syncs `latest/` every `10 min`, uploads `milestones/step_000{200,400}_ema.pt` immediately on creation, and flushes on `SIGTERM`/exit so VM preemption loses `<= 10 min` of compute.
- **Resume Command (if preempted):** Re-run `.\experiments\2026-12-06T13-31-exp-v3-07-zoomed-crop-grounded-mvsc-rlvr\launch_exp_v3_07.ps1` (auto-detects HF `latest/` and resumes seamlessly).
- **Early Health Check-In (3–5 min post-launch):** Verify `BF16` active, `GPU util >= 85%`, finite loss, non-zero `mvsc_anchor_sim` / `compile_ok_rate`, and first 5-min checkpoint written.
- **Post-Milestone Local Eval Commands (RTX 4080 SUPER, run for `step 200` and `step 400` EMA):**
  ```powershell
  # 1. NorthStar v0.3 (261p, 24/24 NC, --no-strict-validate on dev-v1)
  .\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
    --ckpt D:\tmp\exp-v3-07-milestones\step_000400_ema.pt `
    --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_07_400_ema `
    --no-strict-validate

  # 2. suite31_hw (90p: 31 printed + 14 real HW x clean/photo)
  .\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
    --ckpt D:\tmp\exp-v3-07-milestones\step_000400_ema.pt `
    --manifest suite31_hw_manifest.json `
    --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_07_400_ema
  ```

---

## 8. Evaluation Gate & Hard Decision Tree

All comparisons are **apples-to-apples** against `EXP-L6b` (`exp_l6b_unified_10k_iter26b_4k`) at matched steps (`200` and `400` EMA) on `NorthStar v0.3` (`261p`, asserting `rust_pages == n_pages`) + `suite31_hw` (`90p`):

| Verdict | Exact Condition (Matched `200`/`400` Steps vs `EXP-L6b`) | Mandatory Next Action |
|---|---|---|
| **`PROMOTE`** | Raw **`HWM >= EXP-L6b + 2.0`** **AND** **`HW11_valid >= EXP-L6b + 1.5 pp`** **AND** **`24/24 NC PASS`** (`0.0% NMHR`) **AND** **`S_expr_text >= 0.31`** (with `0/0` trunc/no_eos regressions) | Promote zoomed-crop MVSC + fixed `BekernFull` DensePRM as the default RLVR engine into **`iter27+` Joint SFT+RLVR** and **`EXP-L8-Engraving-RLVR-100k`**. Update WebUI default if overall `NS v0.3` sets a new `24/24`-NC-passing record. |
| **`ITERATE`** | Raw **`HWM >= EXP-L6b + 1.5`** (clear visual pitch/accidental gain), **BUT** training throughput drops **`> 25%`** vs `EXP-L6b` (or isolated CFR/EOS edge case prevents clean promote) | Immediately formulate & queue successor `EXP-V3-07b` (`depends_on: ["EXP-V3-07"]`) that **caches zoomed per-system crop encoder features once per page** (reusing cached anchor rollouts across `ppo_epochs=2` / `grad_accum=2`) to recover `>= 90%` of baseline throughput. |
| **`DISCARD`** | Raw **`HWM < EXP-L6b + 0.5`** **AND** **`HW11_valid < EXP-L6b + 0.5 pp`** (or fails `24/24 NC` / collapses `S_expr_text < 0.31`) | Drop zoomed-crop MVSC cleanly, keep the `_LEGACY_FSA_VOCAB` / `BekernFull` DensePRM bugfix if unit-tested beneficial, prune HF `latest/` checkpoints to reclaim storage, and proceed with standard `EXP-L6b` engine. |
