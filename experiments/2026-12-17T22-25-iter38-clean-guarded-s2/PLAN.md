# PLAN — `2026-12-17T22-25-iter38-clean-guarded-s2`

## 1. Platform & Compute Budget
- **Platform:** Local Windows 11 RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, NCHW, `--cpu` Rust `photo-degrade`).
- **Cost:** `$0 / 0.00 CU` (preserving remaining `293.74` Colab CU for Jan 2027 H100 clean-room flagship burst).
- **Target Milestones:** In-process leak-free 12-page internal canary at `steps 500, 1000, 5000, 32000` + post-RLVR; full `OMR-NorthStar v0.3` (`261p`, `24/24` NC) at `4k`, `8k`, `16k`, `32k` + `600`-step auto post-SFT RLVR.

## 2. Live Identifiers
- **Output dir:** `D:\tmp\uniomr-144m-iter38`
- **Log file:** `D:\tmp\uniomr-144m-iter38\train_log.jsonl`
- **5-min checkpointing:** `--save-every-minutes 5` (atomic `.tmp` → `os.replace` with NaN/Inf refusal), `--ema-milestone-steps 4000,8000,12000,16000,20000,24000,28000,32000`.

## 3. Verified Data (100% Unpoisoned & 0-Overlap vs BOTH NorthStar v0.3 AND `internal_canary12`)
1. **Static SFT Manifest:** `D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl` — **`62,718` rows** (`0` overlaps against BOTH `eval_contamination_manifest.json` AND `internal_canary12_blocklist.json`, incl. `893` rescued `<sys>`-aligned 20c `Meertens MTC` GOLD pages; `v15_iter38` splits `real_hw_3plus` strictly `>= 3` staves vs `real_hw_1_2`).
2. **Online JIT Symbolic Catalog:** `D:\tmp\symbolic_score_catalog_iter36.jsonl` — **`53,115` works** (`0` poison, `0` eval overlaps, `hwsim_max_parts=24` + `hw-score-sim@1818325` `xstaff` beaming & `2–3 sp` inter-staff piercing).
3. **Unlabeled Real-HW JEPA Pool:** `D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl` — **`16,922` Tier-1 pages** (`0` poison, `0` eval overlaps, `--jepa-loss-weight 0.15`).
4. **Leak-Free Internal-Val Canary:** `tmp-train/mvd/internal_canary12.jsonl` (`LF SHA-256: 37309ca39fa849c426ba93b60d2490b07a3aba17fb573f161a48d15c5f5e763d`, `12` Tier-1 pages under `D:\tmp\internal_canary12_images\`, `0` overlap vs NorthStar v0.3 and `v8_unpoisoned.jsonl`).

## 4. Mandatory v17 Meta-Guardrails (PASSED)
- **Tier A (`test_prelaunch_gates.py` + `test_iter38_upgrades.py`):** **`17 passed in 3.46s` on CPU** (`--recipe iter38 --stage s2_full --platform local`).
- **Tier B (Live Unbypassable Startup Gate + In-Loop Circuit Breaker):** Runs automatically inside `train_uni_v2.py` before step 1 on the live `144M` model (`Isolated Stop-Grad`, `Loss/Grad-Norm Budget`, `Warm-Start CE <= 2.5`, `Vocab/Key Integrity`, `Peak-Res VRAM + lazy_opt_bytes <= 13.8 GB`, `BF16 KV-Cache Parity`, `Canary Startup Check`, `Rust --cpu Check`).
- **Hyperparameter Discipline:** `--online-hpo-every 1000 --online-hpo-eta 0.35` (now fixed to pure CE vs CE!), `DeficitJitController` (`iter35_16k_northstar_deficits.json`), `--learnable-router-blend` (`--learnable-task-weights` disabled after Deep Audit 3 proved all 5 aux weights mathematically saturated to `1.65×`).

## 5. Exact Launch & Resume Commands
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
$cmd = .\.venv\Scripts\python.exe tmp-train/mvd/iter_recipe.py --recipe iter38 --stage s2_full --platform local --out-dir D:\tmp\uniomr-144m-iter38 --init-from D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt --print-cmd
$cmd = $cmd -replace '^python ', '.\.venv\Scripts\python.exe '
Invoke-Expression $cmd
```
- **Resume:** Replace `--init-from ...` with `--resume D:\tmp\uniomr-144m-iter38\uni_omr_v2_latest.pt`.

## 6. Anti-Whack-a-Mole & Band-Aid Sunset Gate
- **All 10 `iter37` Root Causes Fixed Upstream:**
  1. Detached `TagInsertEditorHead` + normalized 4-loss sum + `orig_tgt_out_raw` `win_gt` + weight `0.05` (`1b8c441`).
  2. `QueryBoundedSpatialBias` wired into `_init_decode_out_extra` + all 9 `bar_kv_rewind.py` calls (`7dac459`).
  3. `--jepa-loss-weight 0.15`, disabled dead `Upgear`/`SystemRibbon` & saturating `LearnableTaskWeights`, `OnlineHPO` CE-only, `lr_coupled_ema` warmup-only, zero-sync `DirectedRealHWStyleTransfer`, strict `v15_iter38` `real_hw_3plus` (`73067d6`).
  4. `<transpose>` orchestral abbreviation/chromatic retention, 1-voice percussion Guard `0b`, `bar_kv_rewind` `text_span_loop` + `zero_bar_eos` guards, JIT `min_sp_floor` + 65% portrait orchestral geometry, `ocr_bridge` `sys_y_norms` + selected-frame alignment (`f27bfde`).

## 7. Evaluation Gate & Decision Tree
- **In-Process Canary (`steps 500, 1000, 5000, 32000` + post-RLVR):** Auto-aborts on deterministic structural regressions (`ΔCFR >= +2`, `NC < min(2, step0_nc)`, `raw_text_spans > max(1.8*base, base+40)`, `latency > max(45s, 2.5*base)`).
- **Canonical Eval (`OMR-NorthStar v0.3`, `261p`, `24/24` NC):** At `4k`, `8k`, `16k`, `32k` EMA milestones.
- **PROMOTE:** Beats `iter35_16k` (`NS 64.03`, `M_geom 73.86`, `HWM 48.77`, `CFR_max 10.53%`, `NC 24/24`).
