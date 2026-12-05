# PLAN — `EXP-L6b`: 4-Bug-Fixed Zero-Magic Clean Verifier (`v24b_clean`) Controlled Dr. GRPO (`2026-12-05T10-45-exp-l6b-v24b-clean-controlled`)

- **Experiment ID:** `EXP-L6b` (`2026-12-05T10-45-exp-l6b-v24b-clean-controlled`)
- **Status:** `CONDITIONAL / STAGED` *(Run ONLY after `EXP-L5b` finishes AND ONLY if `v23` plateaus or shows late-step `CFR_HWM` drift; NEVER launch before the mandatory 20-page CPU anti-hack pytest pre-gate passes.)*
- **Baseline Commit SHA:** `24561e2`
- **Depends On:** `2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k` (`EXP-L5b` verdict) + implementation of `--verifier-version v24b_clean` in `tmp-train/mvd/rlvr_clean_verifier.py` + `tmp-train/mvd/test_exp_l6b_v24b_antihack.py`
- **Control Baseline:** `EXP-L5` / `EXP-L5b` (exact same hyperparameters, warm-start, shards, and step cap; ONLY `--verifier-version` changes from `v23` to `v24b_clean`).

---

## 1. Hypothesis & 4-Bug Forensic Fix (Zero Config Drift vs `EXP-L5`)

In `EXP-L4` (`2026-12-04T16-20-exp-l4-clean-rlvr-v24`), `v24_clean` regressed `-5.91 NS` (`51.26 -> 45.35`) and spiked `CFR_HWM` (`30.0% -> 45.0%`) by step 50 due to **4 concrete verifier bugs** compounded by massive config drift vs `EXP-L5` (`lr=1e-5` vs `4e-6`, `ga=8` vs `2`, `T=0.7` vs `0.85`, `kl=0.04` vs `0.05`, `unlabeled=0.0` vs `0.30`).

`EXP-L6b` isolates the **single variable** (`v23` → `v24b_clean`) with **0 config drift vs `EXP-L5`** and fixes all 4 proven `EXP-L4` reward-hacking loopholes:

1. **No rest-only bar dropping in `compute_dp_note_f1`:** Keep rest-only bars in measure alignment instead of filtering them out, blocking `380`-bar phantom rest explosions that previously received free `DP_Note_F1` credit.
2. **Full-page length & reference-anchored meter scaling:** Multiply content score by full-page `sys_ratio * bar_ratio` and anchor `r_meter` to `max(B_checked, B_ref)`, blocking half-page truncation and short-stub exploitation.
3. **Reference-anchored staff-count invariant:** Enforce `n_pred_staves == ref_staves` (not mere self-consistency of `pred`), blocking self-consistent `4 -> 1` staff-count collapse.
4. **Hard structural veto (`R = 0.0` or `-0.5`) on `compile_ok * eos_ok * no_loop`:** Replace the exploitable `0.8125` smooth floor (`0.25 + 0.75 * 3/4`) with a hard veto whenever Rust/bekern compilation fails, `<eos>` is missing, or a repetition loop triggers.

**Default RLVR Step Cap:** Locked at **`400` steps** (4/4 prior RLVR runs — `L1`, `L2`, `L2b`, `L3` — peaked at step `400` and regressed by step `800`).

---

## 2. Mandatory CPU Anti-Hack Pre-Gate (`0 CU` — Hard Launch Blocker)

Before provisioning any GPU VM, `launch_exp_l6b.ps1` **must** execute and pass the 20-page CPU anti-hack pytest (`tmp-train/mvd/test_exp_l6b_v24b_antihack.py`):

- **Dataset:** 20 real `HWM` + `ALS` pages from local eval cache.
- **Required Assertions (100% must PASS):**
  1. Full-page noisy decode (`~70–85%` note F1) **strictly beats** half-page truncation (`R_full > R_half`).
  2. Full-page noisy decode **strictly beats** self-consistent dropped-staff collapse (`4 -> 1` staves, `R_full > R_drop_staff`).
  3. Full-page noisy decode **strictly beats** `380`-bar phantom rest explosion (`R_full > R_rest_explode`).
  4. Any non-compiling, non-EOS, or looping rollout receives hard veto (`R <= 0.0`).
  5. **Latency Gate:** Mean CPU verifier latency **`< 3.0 ms/sample`**.

If any assertion fails, **ABORT** — spend `0 CU` on GPU.

---

## 3. Platform, Compute Budget & Identifiers

- **Platform:** Google Colab **`H100 -> A100` ONLY** (BF16 native; **ZERO L4 fallback**, NO `--torch-compile`, NO `--channels-last`).
- **Compute Budget:** **`~18 CU`** (`400` Dr. GRPO optimizer steps at `--grad-accum 2`, `G = 4`, `--max-len 1536`, `~3.5–4.0h` on A100 / `~2.0h` on H100).
- **Colab Session:** `exp-l6b-v24b-clean-controlled`
- **Local Staging / Eval Dir:** `D:\tmp\colab-exp-l6b\` and `D:\tmp\exp-l6b-milestones\`
- **Hugging Face (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-05T10-45-exp-l6b-v24b-clean-controlled.json`
  - Checkpoints: `checkpoints/exp_l6b_v24b_clean_controlled/` (`step_000200.pt`, `step_000400.pt`)
  - Eval JSONs: `evals/2026-12-05T10-45-exp-l6b-v24b-clean-controlled_{ns_v03,suite31_hw}.json`

---

## 4. Required Training & Eval Data (Exact `EXP-L5` Parity)

All shards are permissive / commercial-clean (ZERO `CC-BY-NC`, ZERO eval overlap):
- `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar`
- `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` + `manifest_shard_04.jsonl`
- `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
- **Warm-Start Checkpoint:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` *(override with `-InitHfPath` if matching `EXP-L5`'s `iter24_s2 6k` directly)*.

---

## 5. Exact Launch Command & Hyperparameters (0 Config Drift vs `EXP-L5`)

```powershell
# 1. Dry-run (runs 20-page CPU anti-hack pytest + verifies HF shards, zero GPU cost)
.\experiments\2026-12-05T10-45-exp-l6b-v24b-clean-controlled\launch_exp_l6b.ps1 -DryRun

# 2. Live launch (ONLY after EXP-L5b verdict confirms v23 plateau & CPU pre-gate passes)
.\experiments\2026-12-05T10-45-exp-l6b-v24b-clean-controlled\launch_exp_l6b.ps1 -ConfirmConditionalTrigger
```

Exact `train_grpo_rlvr.py` flags (identical to `EXP-L5` except `--verifier-version v24b_clean` and `--max-steps 400`):
```text
--preset iter15_pro200m --bekern-full --aniso-patch-merger --max-mem-tokens 6144 --max-len 1536
--verifier-version v24b_clean --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum
--photo-aug-prob 0.50 --unlabeled-frac 0.30 --group-size 4 --temperature 0.85 --top-p 0.95
--clip-eps 0.2 --kl-beta 0.05 --lr 4e-6 --max-steps 400 --save-every 200 --log-every 5
--grad-checkpoint --bf16
```

---

## 6. Checkpointing, HF Auto-Resume & Early Health Check

- **5-Minute Rolling Checkpointing & HF Sync:** `colab_remote_grpo_l2b.py` checks `checkpoints/exp_l6b_v24b_clean_controlled/` on HF at startup to auto-resume from the latest step, writes atomic `.tmp -> os.replace` checkpoints, and pushes `step_000200.pt` + `step_000400.pt` + `SIGTERM`/final flush to HF.
- **Resume Command:** Re-run `launch_exp_l6b.ps1 -ConfirmConditionalTrigger` (auto-resumes from HF latest milestone).
- **Mandatory 3–5 Min Health Check:** Verify BF16 active, `zero_var_frac < 0.35`, mean reward finite and non-collapsing, `mean_NTSR >= 0.70`, and CPU verifier `< 3 ms/sample`.

---

## 7. Evaluation Gate & Decision Tree

Evaluate `step_000200.pt` and `step_000400.pt` on **NorthStar v0.3 (`261p`)** + **`suite31_hw` (`90p`)** ONLY:

- **PROMOTE:** Beats `EXP-L5b 400` on `NS v0.3` (`>= +0.5 NS`) AND `CFR_HWM <= EXP-L5b 400`, with `HW11_valid` non-regressed (`>= -0.2 pp`) and **`24/24` NC PASS (`0.0% NMHR`)** → promote `v24b_clean` as the default RLVR verifier and retire the 13-weight `v23` stack.
- **ITERATE:** Matches `EXP-L5b 400` within `±0.5 NS` with lower `CFR_HWM` or cleaner `S_expr_text` → combine `v24b_clean` with `EXP-L6a` (Cosine LR + EMA + ref-refresh).
- **DISCARD (Hard Kill):** Regresses `> 1.0 NS` vs `EXP-L5b 400`, increases `CFR_HWM > +2.0 pp`, or drops `mean_NTSR > 0.05` at step `200` or `400` → stop immediately, permanently retire `v24*` clean verifiers, and stay on `v23`.
