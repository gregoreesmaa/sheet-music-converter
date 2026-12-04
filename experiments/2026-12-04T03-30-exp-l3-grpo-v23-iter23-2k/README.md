# EXP-L3 — Verifier-v23 Dr. GRPO + Staff-Def & NC Abstention (`iter23_s2 2k` Warm-Start, `H100 -> A100` ONLY)

**Experiment ID:** `2026-12-04T03-30-exp-l3-grpo-v23-iter23-2k`  
**Status:** `PLANNED` (auto-launches on Colab Slot 2 the instant `iter23_s2 step_002000_ema.pt` lands on HF!)  
**Warm-Start Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (`747`-vocab clean true-`bekern-full`, `0` poisoned `real_hw`, `v9_iter23`, un-detached L3 text + `text_aux=0.25`)  
**Codebase SHA:** `23312cd`+ (`--enable-v23-struct-rewards` default `True`, `55/55` pytest green)

## Summary & Hypothesis

Runs Verifier-v23 Dr. GRPO + 70% HW/`T4` + 30% unlabeled real-HW (`800` steps, milestones `200/400/600/800`) on top of `iter23_s2 2k` EMA with Agent 5's new structural & NC rewards (`23312cd`):
- `-0.50` if non-empty `<schema:full>` omits `<staff-def>` or emits legacy `<schema:v1|v2|v2a>`
- `-0.40` if `n_header_staves != modal_body_staves` or multi-staff header has zero `<staff>` delimiters
- `-0.15` if `voice-3`/`voice-4` overflow occurs on collapsed `<3`-staff header on `>=3`-staff page
- Strict `neg_control`: `+1.0` clean step-0 `<eos>` abstention, `-1.0` any non-empty hallucination

## Quick Links

- **Plan:** [PLAN.md](PLAN.md)
- **Windows Launcher (`H100 -> A100` ONLY):** [launch_exp_l3_slot2.ps1](launch_exp_l3_slot2.ps1)
- **HF Output:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_l3_grpo_v23_iter23/`
