# Experiment Plan: `iter30_s2` (`2026-12-13T12-58-uniomr-144m-v3-sft-kd-4080s`)

- **Iteration ID:** **`iter30_s2`** (first flagship `UniOMR-144M` / `v3_rebalanced_140m` Two-Gear SFT+KD iteration, succeeding `iter29_s2`)
- **Date:** `2026-12-13`
- **Hardware:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` Dec Colab CU)**
- **Architecture:** `UniOMR-144M` (`v3_rebalanced_140m`, `144.41M` total -> `141.47M` deployed after `strip_aux_heads(strip_bd3=True)`, `750+259=1009` fused vocab, `stage_expand=(1.0, 1.25, 2.0, 2.0)`, `max_mem_tokens=4096`, `yoco_cross_banks=(0,1,3,4,6,7)`, `deepstack_bank_map=(0,0,1,-1,-1,-1)`, 11-class + `orientation_deg` `ProseLayoutHead`)
- **Warm-Start:** `D:\tmp\v3_140m_step0.pt` (surgical structured-neuron + Orthogonal Procrustes projection from `D:\tmp\iter29-milestones\step_004000_ema.pt` + 21 trained `ProseLayoutHead` tensors; `strict=True` `550/550`, backbone `cos_sim = 0.9801`, `ca_procrustes_cos = 0.8664`, `swiglu_topk_cos = 0.8605`)
- **Frozen KD Teacher:** `D:\tmp\iter29-milestones\step_004000_ema.pt` (BF16, `--kd-prob 0.35`, `--teacher-drop-step 6000` -> `del teacher_v1` at step `6,000`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `21,332` works, `277` composers — certified **`audit_hw_variance.py --strict --v5-10d` `EXIT 0`**, `0` P0 blockers, `0` eval leakage)
- **Schedule:** `12,000` optimizer steps (`bs=1, ga=8`, `eff_bs=8`), Muon+AdamW `lr=3e-4`, WSD schedule, `--no-cudnn --grad-checkpoint --max-mem-tokens 4096 --mixstyle-prob 0.0 --max-image-repeats 4 --fullpage-max-dim 1280`
- **Output Dir:** `D:\tmp\uniomr-144m-v3-run1` (milestones at `2k, 4k, 6k, 8k, 10k, 12k`)

## Mandatory 20-Step Pre-Launch Perf Gate (PASSED)
- **Mean step time:** `2.323 s/step` (`0.430 steps/s`, ETA `~7.7h` for `12,000` steps)
- **Data-load wait:** `0.2%` (`<= 15%` PASS)
- **Peak VRAM:** `5,566.7 MiB` (`5.44 GiB <= 13.8 GiB` Windows WDDM cap PASS)
- **Numerical stability:** `max_grad_norm = 10.240`, `nonfinite_skips = 0` PASS

## Evaluation & Promotion Gate (Sole Canonical Benchmark: `OMR-NorthStar v0.3`, `261p`, `24/24` NC)
- Baseline to beat: `iter29_s2_4k_reval_v2` (`NS = 62.46`, `M_geom = 73.23`, `Tier-W = 66.34`, `HWM = 51.60 / 10.00% CFR`, `ALS = 89.17 / 0.00% CFR`, `24/24` NC PASS)
- Target: Beat `NS >= 65+` at `6k–12k` with `<= 90 MB` WebGPU INT4 & `<= 155 MB` static INT8 NPU footprint, progressing toward Phase 4 (`NS >= 75–80+`, `HWM Q >= 80`, `CFR_max <= 5%`, `24/24` NC).
