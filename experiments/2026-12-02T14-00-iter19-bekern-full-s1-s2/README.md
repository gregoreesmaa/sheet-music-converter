# Experiment: Iter 19 — `bekern-full` (`746`-vocab + Layer-3 UTF-8 Text) Stage 1 (`2k`) & Stage 2 (`16k`)

- **Date:** 2026-12-02
- **Slug:** `2026-12-02T14-00-iter19-bekern-full-s1-s2`
- **Tags:** `iter19_s1` (Stage 1, 2k frozen-core warmup), `iter19_s2` (Stage 2, 16k unfrozen joint fine-tune)
- **Compute:** Google Colab Slot 1 (`iter19-slot1`, A100/H100/L4)
- **Recipe:** `iter_recipe.recipe_iter19()` (`--bekern-full`, `--stratified-preset v7_hw85_full`)

## Hypothesis

1. **Zero-shock `265 -> 746` vocab + Layer-3 text expansion (Stage 1, 2,000 steps):** Warm-starting from `EXP-HW-01` `step_008000_ema.pt` (proven `no-KD` + `tok-dropout 0.12` + `aniso-patch-merger 6144` + `sys-y aux 0.25` + `struct-token-loss-weight 3.0` + `4096` All-Centuries RISM style pool) and freezing the core music backbone + legacy `0..264` slices while warming up new `265..745` embeddings/LM head, `ModeGate`, `text_mode_gate`, and the Layer-3 UTF-8 text head will learn all 6 Layer-3 tags (`lyrics`, `dir`, `tempo`, `harmony`, `reh`, `fb`) with **zero regression** on legacy `0..264` music OMR and **zero Layer-3 poisoning** (exact `0.0` Layer-3 gradient on all `layer_mask: 14` rows).
2. **Full joint fine-tune (Stage 2, 16,000 steps):** Unfreezing the full network from `iter19_s1` `step_002000_ema.pt` on anti-drift hardened `v7_hw85_full` (83.5% HW incl. 6.0% `real_hw_pseudo` / 14.5% Printed / 2.0% Neg Control) + `EXP-D4` (`4,500` HW pages) + `EXP-D5` (`3,887` expressive HW pages) + Gold real-HW pseudo-labels (`146` local Gold + `5+` Kaggle T4 chunks) will simultaneously advance `suite31_hw` HW Strict Note F1 and OMR-NorthStar v0.2 (`ALL` + `HWM` + expressive/text axes) while keeping `NMHR = 0.0%` through `16k`.

## Configuration

| Parameter | Stage 1 (`iter19_s1`) | Stage 2 (`iter19_s2`) |
|---|---|---|
| Init checkpoint | `checkpoints/exp_hw01_nokd_wsd8k/milestones/step_008000_ema.pt` | `checkpoints/iter19_s1/milestones/step_002000_ema.pt` |
| Steps / Milestones | `2,000` (`1k`, `2k`) | `16,000` (`2k`, `4k`, `8k`, `12k`, `16k`) |
| `--bekern-full` / stage | `true` / `1` (frozen core + `0..264`) | `true` / `2` (full unfrozen) |
| `--stratified-preset` | `v7_hw85_full` | `v7_hw85_full` |
| `--aniso-patch-merger` / `--max-mem-tokens` | `true` / `6144` | `true` / `6144` |
| `--use-sys-y-aux` / weight | `true` / `0.25` | `true` / `0.25` |
| `--struct-token-loss-weight` | `3.0` | `3.0` |
| `--tok-dropout` | `0.12` | `0.12` |
| `--kd-prob` / `--kd-hw-scale` | `0.0` / `0.0` (no-KD) | `0.0` / `0.0` (no-KD) |
| RISM FDA / AdaIN / pool | `0.35` / `0.30` / `4096` | `0.35` / `0.30` / `4096` |
| `--max-seq-len` | `4096` | `4096` |

## Unified Manifest (`datasets/iter19/iter19_manifest.tar.gz`)

Built by `tmp-train/mvd/build_iter19_manifest.py` (**49,647 rows**, **0 eval overlap**, **0 OOV**, **0 Layer-3 poisoning**):

| Bucket (`v7_hw85_full`) | Active Weight | Rows | `layer_mask` | Composition |
|---|---:|---:|---:|---|
| `real_hw_archival` | `14.0%` | `204` | `14` | `8` upgraded `bekern --full` + `196` iter18 archival |
| `real_hw_stitched` | `16.0%` | `548` | `14` | Clean stitched real-HW pages |
| `synth_hw` | `47.5%` | `32,770` | `14` | `3,039` upgraded `bekern --full` + `21,344` iter18 + `4,500` EXP-D4 + `3,887` EXP-D5 |
| `multi_renderer_printed` | `12.0%` | `14,566` | `15` | **100% pure PD-verified `bekern --full`** (MuseScore, Verovio, OSMD) |
| `rare_printed` | `2.5%` | `1,163` | `14` | Legacy rare-printed pool |
| `neg_control` | `2.0%` | `250` | `15` | Empty-target (`bekerns: []`) negative controls (`4×` anti-drift anchor) |
| `real_hw_pseudo` | `6.0%` | `146+` | `14` | `real_hw_gold_v32_v4` (`59` v4 + `87` v3.1/v3.2) + Kaggle T4 real-HW chunks |

**Active Layer-3 span totals (`layer_mask: 15`):**
`lyrics: 38,042`, `dir: 44,744`, `tempo: 8,090`, `harmony: 3,878`, `reh: 1,347`, `fb: 85`.

## Launch Command

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\tmp\launch_iter19_slot1.ps1 -Stage stage1
```
