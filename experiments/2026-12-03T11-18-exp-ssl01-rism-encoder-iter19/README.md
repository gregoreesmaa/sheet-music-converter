# EXP-SSL-01 — Supervised-Init RISM Real-HW Encoder SSL (`iter19_s2 2k` Warm-Start)

**Experiment ID:** `2026-12-03T11-18-exp-ssl01-rism-encoder-iter19`  
**Status:** `PLANNED` → `RUNNING` (Colab Slot 1 `exp-ssl01-slot1`)  
**Baseline SHA:** `b923581` (SSL code `7527b60`)  
**Baseline Checkpoint:** `checkpoints/iter19_s2/milestones/step_002000_ema.pt` (`746`-vocab `bekern-full` `iter15_pro200m` + `PatchMerger1x2`: `suite31_hw` `PR 0.9795/0.9526`, `HW11_valid 0.4653/0.3999`, NorthStar v0.2 `NS = NS_nc = 51.98`, `HWM 34.01`, `CFR_HWM 30.0%`, `4/4` NC PASS).

## Summary & Hypothesis

Tests **Supervised-Init Encoder-Only V-JEPA 2.1 + DINOv3 Frozen Gram Anchoring + Stroke-HOG SSL** (`tmp-train/mvd/pretrain_ijepa_rism_v2.py` @ `7527b60`) warm-started from `iter19_s2 2k EMA` on `1,500` real unlabeled RISM historical handwritten manuscript pages (`datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`, `142.3 MB`, already staged on HF — zero extra HF upload).

- **Single variable tested:** Encoder-only real-HW domain adaptation (`backbone` + `encoder` trainable; all decoder, `lm_head`, `mtp_heads`, `tok_emb`, `deepstack_fusions`, and layout aux heads frozen) with gentle LR (`1e-4`), frozen step-0 `gram_teacher` (`--gram-weight 0.5`), VICReg anti-collapse (`1.0 / 0.04`), KL router consistency (`0.2`), zero archival double-aging (`do_archival=False`), and `mem_erank >= 8.0` collapse guardrail.
- **Hypothesis:** Adapting `iter19_s2`'s `PatchMerger1x2` encoder directly on real iron-gall historical manuscripts while anchoring pairwise token geometry to the supervised step-0 Gram matrix will close the synthetic-to-real HW visual gap (`HWM 34.01 -> >= 36+` and `HW11_valid 0.4653/0.3999 -> >= 0.48/0.42`) either zero-shot or as a warm-start encoder for `iter20`/`iter21`, with zero degradation on printed scores or negative controls.

## Quick Links

- **Plan & Live Runbook:** [PLAN.md](PLAN.md)
- **Colab Remote Runner:** [colab_remote_ssl01.py](colab_remote_ssl01.py)
- **Windows Launcher:** [launch_exp_ssl01_slot1.ps1](launch_exp_ssl01_slot1.ps1)
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_ssl01_rism_encoder_iter19/`
- **Outcome:** `OUTCOME.md` (written immediately after completion & Agent 2 eval)
