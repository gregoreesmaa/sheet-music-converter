# `2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k` (`iter18_s2`)

Mainline HW-dominant 16k-step Colab run focused on driving Handwritten OMR toward `/goal` (`HW >= 0.85`, `NS >= 80`):
- **Stratification (`v6_hw85`):** `85% HW` (`14%` `real_hw_archival` + `16%` `real_hw_stitched` + `55%` `synth_hw`) / `14.5%` Printed (`6%` legacy + `6%` multi-renderer + `2.5%` rare) / `0.5%` Neg-Control.
- **Data (`63,190` rows, `0` OOV, `0` eval overlap):** `iter16b` (`59,715`) + `EXP-D2` `v0.10.0` (`3,475` pages, `5,007,638` tokens verified `0` OOV) → HF `datasets/iter18/iter18_manifest.tar.gz` (re-runnable `build_iter18_manifest.py` auto-appends `EXP-D3` once finalized).
- **Style Pool (`4,096` All-Centuries 18c–21c Real-HW):** `2,560` 18c–19c (SLUB/Polona/e-manuscripta/RISM/NIFC/OpenScore-HW) + `1,536` 20c–21c (all 4 buckets), `0` Gallica/NC/eval overlap → HF `datasets/iter18/rism_all_centuries_style_4096.tar` (`331.3 MB`, `--rism-style-max-cached 4096`, `FDA 0.35 / AdaIN 0.30`).
- **Architecture & Loss:** `--aniso-patch-merger` + `--use-sys-y-aux --sys-y-loss-weight 0.25` + `--struct-token-loss-weight 3.0` + `--kd-prob 0.2 --kd-hw-scale 0.0`.
- **Milestones:** `2000, 4000, 8000, 12000, 16000` → HF `checkpoints/iter18_s2/milestones/`.
- **Launcher (staged, not yet launched):** `D:\tmp\launch_iter18_s2.ps1` + `%TEMP%\colab-iter-iter18_s2\{mvd_bundle.tar.gz,run_spec.json}`.

See [PLAN.md](PLAN.md) for full configuration and STOP/GO gates.
