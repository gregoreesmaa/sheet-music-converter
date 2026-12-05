# Experiment: `iter26_s2` — Full-Page UniOMR v2 SFT on `iter26` (`43,722` Strict v4 Rows + `Learn25` Fixes)

- **Slug:** `2026-12-05T16-00-iter26-s2`
- **Status:** `LAUNCHING (Colab Slot 2 A100, -PureCE LOCKED per EXP-Z1 PROMOTE)`
- **Target Compute:** Colab **H100 / A100 ONLY** (zero L4 fallback), `6,000` steps, milestones `[2000, 4000, 6000]`
- **Warm-Start Init:** `checkpoints/iter25_s2/milestones/step_004000_ema.pt` (SFT NS `54.18`, `ALS 0.00% CFR`, `HW11v 0.5425/0.4570`).

## Architecture & Recipe Slots (ALL LOCKED)
- **`EXP-Z1` (De-Confounded Pure-CE Keeping `InkTokenRouterV2` + `EXP-U05` KL-Lock):** **`PROMOTE`** (`experiments/2026-12-05T10-00-exp-z1-purece-keep-router/OUTCOME.md`) — beat `iter25_s2 2k` on EVERY `suite31_hw` slice (`PR 0.9428/0.9350 [+0.73/+0.28 pp]`, **`HW11_valid 0.5184/0.4711 [+0.61/+4.41 pp]`**, `All42_valid 0.8317/0.8135`, **`90/90 = 100.0% DecOK`**). **LOCKED: launch with `-PureCE`** (keeping `InkTokenRouterV2` `dynamic_routing=True` + `saliency_loss` + `EXP-U05 KL-Lock 0.25`, stripping `bd3/stroke_hog/sys_y/sys_count/staff_seg/mtp/cass/ls=0`).
- **`EXP-A13` (`1.5×` Horizontal Acuity):** **`DISCARD` (`KILL_TRUE_DEAD_END`, `b0aecbe`)** — `dS_expr_text = +0.0123`, `dHWM = +1.66`, `CFR_HWM +5.0 pp`. **LOCKED: standard `(16, 8)` anisotropic patch merger** for `iter26_s2`.

## Dataset (`D:\tmp\uni_fullpage_iter26.jsonl` — `43,722` Rows, `VARIANCE.md v4` Strict `EXIT 0`)
- **Audit Gate:** `audit_hw_variance.py --strict --joint-coverage-mode strict --require-v3-schema --require-bekern-full` = **`EXIT 0` (`0` P0 blockers)**
- **HF Hydration (Compact Delta Architecture — ZERO re-pack of `iter25`):**
  - Existing `datasets/iter25_shards/shards/*.tar` (`13` shards, `25,453` rows) -> `/content/data/iter25/`
  - New `datasets/iter26_delta_shards/shards/*.tar` (`10` shards, `5.00 GB`, `18,269` rows) -> `/content/data/iter26_delta/`
  - Unified Colab manifest: `datasets/iter26_delta_shards/uni_fullpage_iter26_colab.jsonl` (`43,722` rows)
- **Domain Breakdown:**
  - `printed`: `23,164` (`62` unique SMuFL music fonts [`42.0%` distinctive] × `115` unique text fonts via `FontWave-Overnight-7k`)
  - `hw_sim`: `18,637` (repaired `EXP-D14/D15/D16` `v0.10.19+`, balanced to `63.0%` `20c_21c`, `0` copyright leaks, `0` photo suffix misses)
  - `real_hw_gold`: `195` (`+32` new verified Near-GOLD under 3950-tok budget, `62.1%` photo)
  - `real_hw_pseudo`: `549` (`+335` new `19c-21c` multi-staff `Wave 10` + `Wave 11b`, `62.8%` photo)
  - `pre_engraved`: `71` (`2.5×` over `iter25`'s `28` via Near-GOLD + `Wave 12` vetted PD, `63.4%` photo)
  - `neg_control`: `1,106` (`2.53%`, `+313` from `neg-controls-v3`, `24/24` NC lock)
- **Era & Capture:** `20c_21c: 64.8%`, `19c: 22.3%`, `<=18c: 11.8%`, `unknown: 1.1%` | Real-HW `20c_21c: 36.0% >= 35%` | `photo: 64.5% / clean: 35.5%` (ALL 6 domains in `[0.55, 0.68]`).

## `Learn25` Fixes Wired
1. **`stratified-preset=v11_iter26`:** `+2 pp` `real_hw_archival` (`6.5%`), `+3 pp` `real_hw_pseudo` (`9.5%`), `orchestral_8plus` tightened to `5.0%`, `29%` `synth_hw_3plus`, `24%` `legacy_printed`, `7%` `neg_control`.
2. **`text-aux-loss-weight=0.75` + `expr-token-loss-weight=1.5`:** Directly targets `Learn25` `S_expr_text_nonempty = 0.0565` starvation.
3. **Export/Decode Fixes Live on `master` (`mscz-rs@9f307b8` + `bdac136`):** `U+26A0`/`U+FFFD` stripped, damper `pedal-*` decode+XML export wired, `safe_sys_ceil_overrun` available.
4. **RLVR Anti-Erasure Ready (`--expr-preserve-weight`):** Follow-up `EXP-L6` RLVR on `iter26_s2` can enable `--expr-preserve-weight 0.15` to prevent expressive/text erasure (`0.0565 -> 0.006`) without hallucinating on NC.

## Mandatory Pre-Launch Gate
- `colab_remote_iter26.py` enforces the mandatory **20-step perf gate** (`GPU util >= 85%`, `data-wait <= 15%`, steady-state steps 6–20 logged) automatically on fresh start before committing to the 6,000-step run.
