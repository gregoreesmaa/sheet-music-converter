# PLAN — `2026-12-07T08-45-joint-sft-rlvr-a100-gate` (`Joint SFT+RLVR A100 20-Step Perf & Stability Gate`)

- **Status:** `PRE-STAGED (HOT-SWAP ON WARM SLOT 2 A100 RIGHT AFTER EXP-V3-03 3k)`
- **Purpose:** Battle-test **`tmp-train/mvd/train_joint_sft_rlvr.py --execute`** (`d69e8c5`) end-to-end on a real **Google Colab A100-40G** GPU before launching `iter28_s2` with interleaved SFT+RLVR enabled.
- **Platform:** Google Colab Slot 2 A100-40G (`exp-v3-04-slot2`, zero-idle hot-swap via `-ReuseExistingSession`, reusing pre-hydrated `/content/data/iter25` + `/content/data/iter26_delta` SSD + downloading `rlvr_megacorp_unlabeled_10k.tar` once).
- **Base Checkpoint:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt`.

---

## 1. Exact 20-Step Gate Coverage

To exercise **every single code path** of `train_joint_sft_rlvr.py --execute` within 20 steps (~10–15 min on A100-40G):
- **20 SFT steps** (`--max-steps 20 --batch-size 2 --bf16 --warmup-steps 4`) on `uni_fullpage_iter26_colab.jsonl` (`43,722` rows) with `--struct-token-loss-weight 3.0 --state-token-loss-weight 2.5 --sys-y-loss-weight 0.25`.
- **4 interleaved RLVR-Next steps** (`--rlvr-warmup-steps 4 --rlvr-every 5` -> steps `5, 10, 15, 20`) with `--rlvr-batch-size 1 --rlvr-group-size 4 --rlvr-max-gen-len 1536 --rlvr-unlabeled-frac 0.50 --ppo-epochs 2 --clip-low 0.20 --clip-high 0.28 --dense-prm-alpha 0.35 --mvsc-zoomed-anchor --expr-preserve-weight 0.25` over `rlvr_megacorp_unlabeled_10k.tar`.
- **1 EMA -> Frozen-Reference sync** (`--rlvr-ref-sync-every 15` -> step `15`).
- **1 Atomic milestone + latest checkpoint save** (`--milestones 20`).

---

## 2. Pass Criteria

1. `rc == 0` with **`0` CUDA OOMs** and Peak VRAM `< 36.0 GB` on A100-40G.
2. `n_sft_steps == 20`, `n_rlvr_steps >= 1` (target `4`), `n_ref_syncs == 1`.
3. All logged SFT and RLVR losses & grad norms finite (`0` NaN/Inf).
4. Measured `s/step` (SFT-only vs interleaved SFT+RLVR) recorded for `iter28_s2` CU budgeting.
5. Warm `exp-v3-04-slot2` A100 kept alive (`-KeepSession`) so `iter28_s2` (or the next authorized run) can hot-swap immediately with zero 503 wait!
