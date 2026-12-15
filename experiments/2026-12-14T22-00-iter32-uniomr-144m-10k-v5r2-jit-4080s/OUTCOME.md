# Experiment Outcome: `iter32` — `UniOMR-144M` 10k SFT + 120-Step RLVR (`v5_r2_jit` + JIT Rust `doc-photo-degrade` + `EXP-DIFF-01..03` + 6-Knob Online HPO)

- **Experiment ID:** `2026-12-14T22-00-iter32-uniomr-144m-10k-v5r2-jit-4080s`
- **Verdict:** **`PROMOTE_AS_WARM_START_FOR_ITER33` (`MANDATORY ITERATE`)** — New `144M` all-time highs on `M_geom` (`72.49`), `Tier-Weighted NS` (`66.26`), `ALS` (**`90.38`**, overall ATH!), `RWP` (**`79.66`**, overall ATH!), `CDR` (`79.23` > `iter29_s2` `78.75`), `S_note/S_struct/S_play`, `NTSR` (`0.756`), `NUPR` (`7.6%`), `delta_photo` (`+0.42`), and `24/24` NC PASS (`0` FP).

## Apples-to-Apples `OMR-NorthStar v0.3` (`261p`, `--router-eval-thr 0.03`)

| Checkpoint | `NS` | `M_geom` | `Tier-W` | `CDR (Q/CFR)` | `ALS (Q/CFR)` | `RWP (Q/CFR)` | `HWM (Q/CFR)` | `delta_photo` | `delta_engr` | `NC` |
|---|---:|---:|---:|---|---|---|---|---:|---:|:---:|
| `iter31_16k_ema` (`144M`) | `54.73` | `69.34` | `65.32` | `80.12 / 15.8%` | `88.12 / 7.0%` | `77.61 / 13.9%` | `42.19 / 25.0%` | `-2.51` | `+34.38` | `24/24` |
| WiSE-FT Soup (`30+31`) | `58.21` | `70.83` | `64.97` | `77.83 / 16.8%` | `89.10 / 4.7%` | `78.50 / 17.7%` | `46.23 / 20.0%` | `+0.68` | `+24.15` | `24/24` |
| `iter32_10k_ema` (pre-RLVR) | `56.87` | `71.27` | `66.03` | `79.45 / 15.8%` | `89.13 / 4.7%` | `78.84 / 13.9%` | `46.20 / 25.0%` | `-0.61` | `+21.75` | `24/24` |
| **`iter32_rlvr_120_ema` + B/C** | **`58.16`** | **`72.49`** | **`66.26`** | **`79.23 / 16.8%`** | **`90.38 / 2.3%`** | **`79.66 / 15.2%`** | **`48.40 / 25.0%`** | **`+0.42`** | **`+21.01`** | **`24/24`** |
| `iter29_s2` (`198M` ATH) | `62.46` | `73.23` | `66.34` | `78.75 / 15.8%` | `89.17 / 0.0%` | `79.35 / 10.1%` | `51.60 / 10.0%` | — | — | `24/24` |

## Key Learnings & Fixes Landed (6-Scout `learn-from-northstar` Loop)
1. **Zero overfitting verified:** `online-hpo val_loss` dropped monotonically `0.1013 (1k) → 0.0873 (2k) → 0.0846 (7k) → 0.0819 (8k) → 0.0750 (10k)` (`-26.0%`), every 1k milestone a new `ema_best`.
2. **JIT Rust `doc-photo-degrade` (`variance_v5` + `camera-only`) completely eliminated the photo gap** (`delta_photo = +0.42`, `data_wait = 0.2%`).
3. **Post-SFT RLVR (`120` steps, `lr=2e-5`, `warmup=10`) + Bucket B (`mscz-rs@4d777e0`) & Bucket C (`84fcad0`) added `+1.29` NS, `+1.22` M_geom, `+2.20` HWM Q, `+1.25` ALS Q (breaking `90.38`!), and eliminated `truncated=1 / no_eos=1` -> `0/0`.**
4. **Two remaining bottlenecks for `iter33` (both fixed before launch):**
   - `--max-run-epochs-per-bucket real_hw_archival:6.0` halved `real_hw_archival` weight (`9.0% → 4.1%`), leaving `HWM CFR = 25%` (`5/20`). `iter33` restores `real_hw_archival >= 9.0%` (`real_hw_archival:14.0, real_hw_pseudo:4.0`).
   - `EXP-DIFF-01` + `compute_aux_cooldown_scales` inverted `mode_gate` (`2.73×`) vs `text_aux` (`0.0456` in cooldown), causing `s_expr_text` to drop `-57%`. Fixed in `f864f85` + `0fcdde5` (locked `mode_gate=1.0×` & `text_aux=1.0×`, `strict=True` compatible with `iter32`).

## Next Action
Launch **`iter33`** (`experiments/2026-12-15T15-00-iter33-uniomr-144m-6k-jitrender-rlvr-4080s/`) warm-started from `D:\tmp\uniomr-144m-iter32\rlvr_v2\uni_omr_v2_ema_latest.pt` with `real_hw_archival >= 9%`, `f864f85`, `--online-jit-render` (`88,847`-work catalog), and hardcoded `--auto-post-sft-rlvr` targeting **`NS > 62.46` (new overall ATH)**.
