# PLAN — `2026-12-17T11-35-iter37-unpoisoned-s2`

## 1. Platform & Compute Budget
- **Platform:** Local Windows 11 RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, NCHW).
- **Cost:** `$0 / 0.00 CU` (preserving all `301.79` Colab CU for Jan 2027 H100 clean-room flagship burst).
- **Target Milestones:** `4k` (~3.5–4.5h), `8k`, `12k`, `16k`, up to `32k` + hardcoded `600`-step post-SFT RLVR (`--auto-post-sft-rlvr`).

## 2. Live Identifiers
- **Output dir:** `D:\tmp\uniomr-144m-iter37`
- **Log file:** `D:\tmp\uniomr-144m-iter37\train_log.jsonl` + background task log (updated immediately after launch).
- **5-min checkpointing:** `--save-every-minutes 5` (atomic `.tmp` -> `os.replace`), `--ema-milestone-steps 4000,8000,12000,16000,20000,24000,28000,32000`.

## 3. Verified Data (100% Unpoisoned & 0-Overlap Across All 5 Layers)
All 3 datasets passed `tmp-train/mvd/clean_eval_overlap.py` against `C:\Users\grego\projects\omr-northstar\eval_contamination_manifest.json` (`580` entries, `192` works) with **`0` overlaps remaining**:
1. **Static SFT Manifest:** `D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl` — **`65,338` rows** (`printed`: `27,544`, `hw_sim`: `23,873`, `pre_engraved`: `2,882`, `real_hw_gold`: `2,781` [incl. `893` rescued `<sys>`-aligned 20c `Meertens MTC` GOLD pages at `0.9231` mean F1], `synth_hw`: `2,701`, `non_musescore_engraved`: `2,639`, `neg_control`: `1,733` [incl. `+24` recycled staffless covers/versos], `real_hw_pseudo`: `1,185`). Real HW era balance: `19c`: `54.7% >= 20%`, `20c_21c`: `43.0% >= 35%`, `<=18c`: `2.3% <= 45%`, combined `19c–21c`: `97.7% >= 55%` (PASS).
2. **Online JIT Symbolic Catalog:** `D:\tmp\symbolic_score_catalog_iter36.jsonl` — **`53,115` works** (`1,355` corrupt/crasher/NC/modern-copyright works scrubbed by Poison Auditor 15/20; `0` eval overlaps).
3. **Unlabeled Real-HW JEPA Pool:** `D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl` — **`16,922` Tier-1 CC0/PDM/CC-BY pages** (`1,892` non-music/sideways/leak + `8` Layer-2 eval overlaps scrubbed; `0` overlaps).

## 4. Mandatory 20-Step Perf Gate (PASSED 2026-12-17)
- **Command:** `recipe_iter37()` (`s2_full`, `local`, `--steps 20 --init-from D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt`)
- **Result:** `EXIT 0` in `2m09s` (incl. startup + 65k manifest load + 20 steps + checkpoint save); `ce` `1.2153 -> 0.8418`, `ti` `20.18 -> 14.76`, `jepa` `0.3219 -> 0.7443`, `hog` `0.2623 -> 0.2904`, `gn_m` `4.47 -> 3.25`, `gn_a` `8.03 -> 5.42`, `0` NaN/Inf, `jit_fallback_rate=0.0000` (`produced=82`, `verovio=18, lilypond=34, musescore=10, hw_sim=20`, `0` timeouts), `g10=PASS`, `repeat_cap_violations=0`, `dead_knobs=none`.
- **Hyperparameter Discipline:** `--learnable-task-weights`, `--learnable-router-blend`, `--online-hpo-every 1000 --online-hpo-eta 0.35 --online-hpo-arms buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob`, plus `DeficitJitController` (`--online-jit-deficit-json D:\tmp\iter35_16k_northstar_deficits.json`).

## 5. Exact Launch & Resume Commands
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
$cmd = .\.venv\Scripts\python.exe tmp-train/mvd/iter_recipe.py --recipe iter37 --stage s2_full --platform local --out-dir D:\tmp\uniomr-144m-iter37 --init-from D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt --print-cmd
$cmd = $cmd -replace '^python ', '.\.venv\Scripts\python.exe '
Invoke-Expression $cmd
```
- **Resume:** Replace `--init-from ...` with `--resume D:\tmp\uniomr-144m-iter37\uni_omr_v2_latest.pt`.

## 6. Anti-Whack-a-Mole & Band-Aid Sunset Gate
- **Upstream Root-Cause Fixes Baked In:**
  1. Permanent `<transpose>` & empty/`\u26a0`/HTML text-span guards in `bekern_canon.py` + `bekern_full.py` (`8c07b11`).
  2. Lyrics-Free OMR (`Always-OCR`) enforced in both SFT and RLVR (`2bfb490`).
  3. 5-layer programmatic eval-overlap scrub (`clean_eval_overlap.py` + `eval_contamination_manifest.json`) guaranteeing `0` train/test contamination.
  4. `iter37` architecture fixes (`UpgearHead`, `SystemRibbonHead`, `QueryBoundedSpatialBias`, `JointSFTJEPAHead`, `StrokeHogHead`, `TagInsertEditorHead`, `ScoreStroke` MIT + `jazz_leadsheet` OFL).
- **Band-Aid Sunset:** No new Bucket B/C inference heuristics added.

## 7. Evaluation Gate & Decision Tree
- **Canonical Eval:** `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1) at `4k`, `8k`, `16k`, `32k` EMA milestones (reporting both full NS and untouched-works slice).
- **PROMOTE:** Beats `iter35_16k` on `NS Score`, `M_geom`, and `HWM` with `NC Pass = 24/24` and `CFR_max` improved.
- **ITERATE:** Activate `learn-from-northstar` immediately on `4k` / `8k` results to feed into `iter38` / Jan 2027 H100 clean-room run.
- **DISCARD:** Regression > 2 pts on `M_geom` or NaN/collapse after 4k steps.
