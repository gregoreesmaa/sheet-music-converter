# PLAN — `2026-12-06T23-20-iter27-s2` (`iter27_s2`)

- **Created:** `2026-12-06 21:42` local
- **Owner:** Agent 1 (Colab Slot 1 — warm A100 hot-swap from `exp-v3-01-slot1`, zero 503 wait, only `307.81 MB` delta shard download!)
- **Base Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (proven SFT base that shattered 5 barriers and produced both `EXP-L5c 400` `NS 58.29` and `EXP-L6b 200` `HWM 45.10 / HW11v_photo 0.5015`).

## Hypothesis
Scaling from `iter26` (`43,722` rows) to **`iter27` (`44,592` strict `VARIANCE.md` rows)** — adding **`Wave 13` (`+434`) + `Wave 14a` (`+68`)** (`63%` photo-degraded real HW -> `real_hw_total = 1,204`, `real_hw_photo = 62.13%`, `real_hw_era_gates_pass = True`) + **`EXP-D18` `modern_tablet_stylus` (`+411` `v0.10.20+` `hw_sim`, `synth_hw 20c_21c = 63.80%`)** + `230` sanitized `nh-slash` rows (`0` validator errors, `0` leaks) — while raising **`--state-token-loss-weight 1.0 -> 2.5`** (fixing key/clef/time-signature state drifts) on top of our proven `-PureCEKeepSysStruct` recipe (`SysYHead 0.25`, `struct 3.0`, `InkTokenRouterV2`, `KL-Lock 0.25`, `text-aux 0.75`, `expr 1.5`, `97a5d0f` real-HW photo/pencil augs) will push pure-SFT `NS v0.3` from `55.17 -> 56.5–58+` and `HW11v` to `>= 0.57 / 0.51+`, creating an even stronger base for `EXP-L6c` (`RLVR-Next` with `5f5ba4d` + `56ba7da` `--mvsc-zoomed-anchor`).

## Key Configuration
- **Trainer:** Battle-tested `tmp-train/mvd/train_uni_v2.py` via `colab_remote_iter26.py` (mandatory 20-step perf gate, `--save-every-minutes 5.0`, rolling HF auto-resume).
- **Data:** `datasets/iter25_shards/` (13 tars) + `datasets/iter26_delta_shards/` (10 tars) + `datasets/iter27_delta_shards/shards/iter27_delta_shard_00.tar` (`307.81 MB`) + `datasets/iter27_delta_shards/uni_fullpage_iter27_colab.jsonl` (`44,592` rows) + `EXP-U02` substrates + `RISM 1500`.
- **Steps & Milestones:** `6,000` steps (`WSD` `warmup=300`, `decay_frac=0.30`, `min_lr_ratio=0.05`, `muon-lr=1.5e-4`, `lr=1.0e-4`), milestones `[2000, 4000, 6000]`.
- **Eval Protocol (STRICT):** **OMR-NorthStar v0.3 (`261p`, `24/24` NC) + `suite31_hw` (`90p`) ONLY**.

## Success / Kill Criteria
- **PROMOTE:** Beats `iter26b_s2 6k` (`NS 55.17`, `HWM 43.13`) OR `iter26b_s2 4k` (`M_geom 70.58`, `HW11v_photo 0.4917`) with `24/24 NC PASS` and `0` trunc/no_eos -> immediately stack `EXP-L6c` (`RLVR-Next` + `--mvsc-zoomed-anchor`).
- **ITERATE:** Mixed slice gains -> diagnose via `learn-from-suite31` + `learn-from-northstar`.
- **DISCARD:** Regresses both `NS v0.3` and `HW11v` relative to `iter26b_s2`, or breaks `24/24` NC.
