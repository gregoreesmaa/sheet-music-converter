# `2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling` — EXP-V3-02: Staff-Space Normalization & Overlapping Native-DPI Band Tiling (`Arch-V3-1/2`)

- **Experiment ID:** `2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling`
- **Short Code:** `EXP-V3-02` (`UniOMRv3` Any-Size Input & Foveation Architecture — `Arch-V3-1/2`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(Phase A diagnostic runs immediately on CPU / Local RTX 4080 SUPER at `0 CU`; Phase B queues for Colab A100)*
- **Baseline Commit SHA:** `5607901` (`master`)
- **Baseline Checkpoint:** `iter26b_s2 step_006000_ema.pt` — Local `D:\tmp\iter26b-milestones\step_006000_ema.pt` | HF `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/iter26b_s2/step_006000_ema.pt` (`NS v0.3 = 55.17`, `24/24 NC PASS`, `HWM = 43.13 / 25.0% CFR`, `delta_hwm_photo = +1.14`, `0/0` trunc)

---

## One-Paragraph Summary & Hypothesis

**Single Variable Tested:** Replace fixed `max_dim=1536` single-pass page downscaling with **Staff-Space Normalization (`sp ≈ 14–16 px`) + Global Thumbnail (`~384` visual tokens) & Overlapping 4–6-Staff Native-DPI Band Tiling**, guided by the existing lightweight `StaffUNet2D` (`tmp-train/mvd/staff_unet2d.py`, `~1.35M` params, `ch3 = sp_normal_px / H` + `ch1/ch2` curved staff/system geometry). Pages with `<= 6` staves remain in fast single-pass mode (normalized to `sp ≈ 14–16 px`), while dense 10–30-staff conductor, quartet, and landscape handwritten pages are decoded at native DPI across soft overlapping 4–6-staff bands (`>= 1`-staff overlap margin) conditioned on `[global_thumb || native_band]` with a learned `scale_id` embedding and `<prev_state>` band carryover (clef, key signature, time signature, instrument/staff count, and seam bar alignment). **Hypothesis:** Fixed `max_dim=1536` crushes staff-space height on dense 10–30-staff pages (`Partituur`, `beethoven-op135`, `lindaraja`, `enigma-variations`, `tableaux`) below `4–6 px` and hits the `max_dec_len=4096` token ceiling; normalizing to a canonical `sp ≈ 14–16 px` and foveating across overlapping native-DPI bands with global thumbnail context eliminates both spatial aliasing and `4096`-token truncation without regressing `<= 4`-staff pages or exceeding the `<= 145 MB` INT4/INT8 deployment budget.

---

## Quick Links

- **Execution Plan & Decision Tree:** [PLAN.md](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Key Code Modules Inspected (`5607901`):**
  - `tmp-train/mvd/staff_unet2d.py` (`StaffUNet2D`, `load_staff_unet2d`, `extract_curved_systems`, `CurvedStaff`/`CurvedSystem`, `ch3` `sp_normal_px / H`)
  - `tmp-train/mvd/twopass_system_crop.py` (`segment_system_boxes`, `decode_twopass_crops`, `stitch_system_token_streams` — legacy non-overlapping crop baseline)
  - `tmp-train/mvd/uni_omr_v2.py` (`UniOMRv2Config`, `HybridAxialMergerEncoder`, `UniOMRv2Net`, `max_dec_len=4096`)
  - `tmp-train/mvd/train_uni_v2.py` (training entrypoint, `--save-every-minutes 5.0`)
  - `tmp-train/mvd/eval_uni_northstar_infer.py` & `tmp-train/mvd/eval_northstar_runner.py` (NorthStar v0.3 261p eval)
  - `tmp-train/mvd/eval_uni_suite31.py` (`suite31_hw` 90p eval)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling.json`
  - Rolling checkpoints: `checkpoints/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling/`
  - Phase A diagnostic JSON: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_phase_a_diag.json`
  - Phase B NorthStar v0.3 eval: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_northstar_v03.json`
  - Phase B `suite31_hw` eval: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_suite31_hw.json`
