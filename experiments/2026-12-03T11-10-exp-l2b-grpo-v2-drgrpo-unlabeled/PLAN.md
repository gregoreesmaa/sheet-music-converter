# PLAN — `2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled` (`EXP-L2b`)

## 1. Platform & Budget
- **Platform:** Google Colab Slot 2 (`exp-l2b-slot2`), `A100` (40 GB BF16 native; fallback `H100 -> L4`).
- **Estimated Wall-Clock & Cost:** `800` steps at `max_len=1536`, `G=4` on A100 ≈ `2.5–3.5 hrs` (~30–42 CU out of `2,014.29` CU balance).
- **Storage Hygiene:** Zero bytes on `C:`; all local staging under `D:\tmp\colab-exp-l2b\`. Compact HF shards (~1.1 GB total) extract on Colab in `< 30 s`.

## 2. Live Query Identifiers
- **Colab Session:** `exp-l2b-slot2` (`.\.venv\Scripts\colab.exe ls`)
- **Local Launcher Log:** `D:\tmp\exp_l2b_slot2.log`
- **HF Repo:** `gregoreesmaa/sheet-music-converter-omr`
  - Warm-start & frozen KL ref: `checkpoints/iter19_s2/milestones/step_002000_ema.pt`
  - Output checkpoints: `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/` (`step_{000200,000400,000600,000800}.pt` + `latest.pt`)

## 3. Training & Unlabeled Data (Commercial-Clean, Zero Eval Overlap)
1. **Labeled Curriculum (`2,354` pages total, zero `mozart-k458`/`debussy`/`muscima`/`openewld`/`suite31`/`northstar`):**
   - `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` (`1,604` pages):
     - `204` `real_hw_archival`
     - `300` `real_hw_stitched`
     - `500` `synth_hw` (`bekern-full`)
     - `400` `printed`/`legacy_printed` (`bekern-full`, `layer_mask=15` with Layer-3 text)
     - `200` `neg_control` (blank-staff & non-music NC anchor)
   - `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` (`750` native `bekern --full` `v0.10.14` HW pages: `253` 20c–21c modern presets, `358` archival cont-clef, `139` dense polyphony; `openscore_sq` & dense polyphony tagged `synth_hw_t4_quartet` for 2.0× T4 curriculum boost).
   - `CurriculumSampler` (`--hw-curriculum`) stratifies labeled prompts to **70% HW (2× T4 boost, 1.25× photo boost, 50% online photo aug) / 20% hard printed / 10% NC**.
2. **Unlabeled Real-HW Structural GRPO (`1,500` pages, `--unlabeled-frac 0.30`):**
   - `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`:
     - `900` (60%) 20c–21c archival real-HW pages (`unlabeled_wave3_5000.tar`: Internet Archive, Polona, etc.)
     - `600` (40%) 18c–19c historical real-HW pages (`iter18_rism_all_centuries_style_4096.tar`)
   - Satisfies `VARIANCE.md` 19c–21c era balance (`>= 55%` 19c–21c).

## 4. Exact Launch Command (Executed on Colab VM)
```bash
python3 -u /content/repo/tmp-train/mvd/train_grpo_rlvr.py \
  --init-from /content/init_grpo_l2b.pt \
  --manifest /content/data/exp_l2b_merged_labeled.jsonl \
  --unlabeled-hw-manifest /content/data/exp_l2b_unlabeled/manifest_unlabeled_real_hw.jsonl \
  --unlabeled-frac 0.30 \
  --out-dir /content/runs/exp_l2b_grpo_v2_drgrpo_unlabeled \
  --preset iter15_pro200m \
  --bekern-full \
  --aniso-patch-merger \
  --max-mem-tokens 6144 \
  --max-len 1536 \
  --dr-grpo \
  --zero-var-skip \
  --hw-curriculum \
  --photo-aug-prob 0.50 \
  --group-size 4 \
  --temperature 0.85 \
  --top-p 0.95 \
  --clip-eps 0.2 \
  --kl-beta 0.05 \
  --lr 4e-6 \
  --max-steps 800 \
  --save-every 200 \
  --log-every 5 \
  --grad-checkpoint \
  --bf16
```

## 5. Checkpointing & Auto-Resume
- `train_grpo_rlvr.py` saves `step_000200.pt`, `step_000400.pt`, `step_000600.pt`, `step_000800.pt` + atomic `latest.pt`.
- `GrpoHfSyncer` polls every 30s and uploads new milestones + `latest.pt` to `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/`.
- On preemption/restart, `colab_remote_grpo_l2b.py` detects `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/latest.pt` on HF and automatically resumes via `--resume-from` while keeping `--ref-ckpt` pinned to `iter19_s2/milestones/step_002000_ema.pt`.
- Resume command from Windows:
  ```powershell
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled\launch_exp_l2b_slot2.ps1
  ```

## 6. Evaluation Gate & Decision Tree
- Evaluate `step_000200.pt`, `step_000400.pt`, `step_000600.pt`, `step_000800.pt` on **OMR-NorthStar v0.2** (`rust_pages == n_pages`) + **45-piece `suite31_hw`**.
- **PROMOTE:** `NS = NS_nc >= 56.0`, `HWM >= 38.0`, `CFR_HWM <= 22%`, `S_expr_text >= 0.25`, `4/4` NC PASS -> promote to WebUI default & champion.
- **ITERATE:** `51.98 < NS < 56.0` and `CFR_HWM <= 35%` -> run `learn-from-northstar` scouts and launch `EXP-L3` on final `iter19_s2` EMA.
- **DISCARD:** `NS <= 51.98` or `CFR_HWM > 40%` -> discard & log root cause in `OUTCOME.md`.
