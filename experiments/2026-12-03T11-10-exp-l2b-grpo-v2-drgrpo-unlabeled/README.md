# `2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled` (`EXP-L2b`: Verifier v2 + Dr. GRPO + Hard-HW/T4 Curriculum + 30% Unlabeled Real-HW Structural GRPO)

- **Status:** `PLANNED` → `RUNNING` (Colab Slot 2 `exp-l2b-slot2`, `A100`)
- **Quick Links:** [`PLAN.md`](PLAN.md) | [`colab_remote_grpo_l2b.py`](colab_remote_grpo_l2b.py) | [`launch_exp_l2b_slot2.ps1`](launch_exp_l2b_slot2.ps1) | `OUTCOME.md` (pending)
- **HF Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Warm-start & frozen KL ref: `checkpoints/iter19_s2/milestones/step_002000_ema.pt`
  - Synced checkpoints: `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/` (`step_{000200,000400,000600,000800}.pt` + `latest.pt`)
  - Compact data shards:
    - `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` (1,604 labeled HW + printed `layer_mask=15` + NC pages)
    - `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` (750 native `bekern --full` T4 & 20c–21c HW pages)
    - `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (1,500 stratified unlabeled real-HW pages: 60% 20c–21c archival + 40% 18c–19c RISM)

---

## 1. Hypothesis & Motivation

`EXP-L2` (`step_000800`, old GRPO v1 with `max_len=768`, no `dropped_system`/`no_eos`/`loop` penalties, and standard per-length GRPO normalization) collapsed on NorthStar v0.2 to **`NS = 32.61`, `CFR_HWM = 80.00%`** (`dropped_system = 16.8%`, `structural_collapse = 26.6%`) due to **length-shortening reward hacking** (terminating early or truncating at 768 tokens to avoid per-token errors).

We shipped three targeted fixes in `tmp-train/mvd/train_grpo_rlvr.py`:
1. **NorthStar-Aligned Verifier v2 (`896cf55`):** Adds explicit `dropped_system` (`-0.35`), `no_eos` (`-0.30`), `loop` (`-0.35`), steepened `rest_bar_excess` (`-0.30`, sat=5), `staff_drop` (`-0.25`), `r_meter` (`+0.10`), and `expr_l3_f1` (`+0.15` on `layer_mask == 15` rows), with rollout ceiling doubled to **`--max-len 1536`**.
2. **Dr. GRPO + Hard-HW/T4 Curriculum (`896cf55`):** Fixed-length (`max_gen_len`) normalization + mean-centered advantages (`--dr-grpo`) removes the length-shortening bias mathematically, while `--hw-curriculum` samples **70% HW (2× T4/4-staff boost + 50% online photo aug) / 20% hard printed (`layer_mask=15`) / 10% `neg_control`**, anchored to the frozen SFT reference with **`--kl-beta 0.05`**.
3. **30% Unlabeled Real-HW Structural GRPO (`f207365`):** Mixes **`--unlabeled-frac 0.30`** real historical handwritten pages (`1,500` stratified 18c–21c pages) scored purely by structural integrity (`r_meter`, syntax/FSA validity, visual system-count consistency, density, anti-loop, clean `<eos>`), directly attacking real-HW `CFR_HWM` without requiring ground-truth transcriptions.

**Apples-to-Apples Control:** Warm-starting `EXP-L2b` from the **exact same `iter19_s2/step_002000_ema.pt`** checkpoint (`746`-vocab `bekern-full`, `NS = NS_nc = 51.98`, `HWM = 34.01`, `CDR = 91.29`, `RWP = 90.88`, `S_expr_text = 0.2566`, `HW11_valid = 0.4653/0.3999`, `4/4` NC PASS) provides a 100% controlled test against `EXP-L2` (`NS = 32.61`, `CFR_HWM = 80.00%`) and `EXP-L1 400` (`NS = 54.86`, `HWM = 37.24`, `CFR_HWM = 25.00%`).

---

## 2. Success Criteria

| Gate | Metrics (`NorthStar v0.2` + `suite31_hw`) | Action |
| :--- | :--- | :--- |
| **Anti-Collapse Guardrail (`step_000200` / `000400`)** | `CFR_HWM <= 35%`, `CDR >= 90.0`, `RWP >= 90.0`, `S_expr_text >= 0.25`, `4/4` NC PASS (`NMHR = 0.0%`) | Stop early if length/system collapse or NC regression appears |
| **PROMOTE (`step_000400` / `000600` / `000800`)** | **`NS = NS_nc >= 56.0`**, **`HWM >= 38.0`**, **`CFR_HWM <= 22%`**, **`S_expr_text >= 0.25`**, **`4/4` NC PASS** | Promote as new all-time flagship checkpoint & WebUI default |
| **ITERATE** | Beats `iter19_s2 2k` (`NS > 51.98`) & eliminates `EXP-L2` collapse (`CFR_HWM < 35%`) but `< 56.0` | Diagnose via `learn-from-northstar` & stage `EXP-L3` on final `iter19_s2` milestone |
| **DISCARD** | `NS <= 51.98` or `CFR_HWM > 40%` at all milestones | Discard & inspect reward/KL dynamics |
