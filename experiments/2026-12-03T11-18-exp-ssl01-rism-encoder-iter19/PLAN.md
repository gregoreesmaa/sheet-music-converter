# PLAN — EXP-SSL-01 Supervised-Init RISM Real-HW Encoder SSL

## 1. Platform & Budget

- **Platform:** Google Colab Slot 1 (`exp-ssl01-slot1`, `A100` 40 GB BF16 preferred, `H100`/`L4` fallback).
- **Budget:** `2,000` steps (`batch_size=2`, `grad_accum=2` → `8,000` real-HW views ≈ `5.3` epochs over `1,500` pages), estimated `~1.5–2.5 h` (`~18–30 CU` on A100 out of `2,014 CU` balance).
- **Preemption / Slot-1 Yield Rule:** If Agent 3 finishes staging `D:\tmp\uni_fullpage_iter20.jsonl` to HF before `step 2000`, yield Slot 1 after the next `500`-step milestone (`step500` or `step1000`) is verified on HF so `iter20` starts with zero delay.

## 2. Live Identifiers & HF Paths

- **Colab Session:** `exp-ssl01-slot1` (`.\.venv\Scripts\colab.exe ls`)
- **HF Repo:** `gregoreesmaa/sheet-music-converter-omr` (Private Dataset Hub)
- **HF Warm-Start:** `checkpoints/iter19_s2/milestones/step_002000_ema.pt`
- **HF Data Shard:** `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`, `1,500` commercial-safe RISM real-HW pages, `0` eval overlap, already on HF)
- **HF Output Prefix:** `checkpoints/exp_ssl01_rism_encoder_iter19/`
  - Milestones: `milestones/uni_omr_v2_ijepa_step500.pt`, `step1000.pt`, `step1500.pt`, `step2000.pt`
  - Best / Last / Log: `latest/uni_omr_v2_ijepa_best.pt`, `latest/uni_omr_v2_ijepa_last.pt`, `latest/vjepa21_train_log.json`
- **Local Staging Dir:** `D:\tmp\colab-exp-ssl01` (zero bytes on `C:`)

## 3. Exact Launch Command & Hyperparameters

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T11-18-exp-ssl01-rism-encoder-iter19\launch_exp_ssl01_slot1.ps1
```

Remote training command inside `colab_remote_ssl01.py`:
```bash
python3 -u /content/repo/tmp-train/mvd/pretrain_ijepa_rism_v2.py \
  --init-from /content/init/step_002000_ema.pt \
  --preset iter15_pro200m \
  --image-dir /content/data/exp_l2b_unlabeled \
  --out-dir /content/runs/exp_ssl01_rism_encoder_iter19 \
  --steps 2000 --batch-size 2 --grad-accum 2 --max-dim 1280 \
  --optimizer muon --lr 1e-4 --weight-decay 0.04 --warmup-steps 100 \
  --gram-weight 0.5 --gram-max-tokens 512 --stroke-hog-weight 0.25 \
  --router-cons-weight 0.2 --router-loss-mode kl \
  --vicreg-var-weight 1.0 --vicreg-cov-weight 0.04 \
  --min-mem-erank 8.0 --erank-collapse-patience 2 --erank-collapse-action stop \
  --bf16 --grad-checkpoint --save-every 500 --save-every-minutes 5.0 --log-every 25 --seed 42
```

## 4. Checkpointing & Sync

- Local rolling autosave every `5.0 min` (`uni_omr_v2_ijepa_autosave.pt`) + periodic milestones every `500` steps.
- Background HF sync thread uploads every new `step*.pt` milestone to `checkpoints/exp_ssl01_rism_encoder_iter19/milestones/` plus `best.pt`, `last.pt`, and `vjepa21_train_log.json` on completion/`finally`.

## 5. Evaluation Gate & Decision Tree

Hand off `step1000` and `step2000` (pulled to `D:\tmp\exp-ssl01-milestones\`) to **Agent 2** for zero-shot `suite31_hw` + `NorthStar v0.2` evaluation (apples-to-apples vs `iter19_s2 2k EMA` `NS 51.98`, `HWM 34.01`, `HW11_valid 0.4653/0.3999`, `4/4 NC PASS`):
- **PROMOTE:** Zero-shot `HWM >= 35.5` OR `HW11_valid` `+>= 1.5 pp` with `PR >= 0.96` & `4/4 NC PASS` → use as warm-start encoder for `iter20`/`iter21` (or `EXP-L3`).
- **ITERATE:** `mem_erank` stays healthy (`>= 12`) and loss drops cleanly, but zero-shot decoder drift hurts `PR` → warm-start SFT (`iter20`/`iter21`) from SSL encoder with 1k decoder realignment.
- **DISCARD:** `mem_erank` collapse guardrail triggers OR `HW11_valid` & `HWM` both regress without recovery → discard cleanly and stick to `iter19_s2 2k` / `EXP-L2b` warm-start.
