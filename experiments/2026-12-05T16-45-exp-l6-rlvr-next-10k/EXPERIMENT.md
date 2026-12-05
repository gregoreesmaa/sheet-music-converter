# Experiment: `EXP-L6-Unified` — Full `RLVR-Next` Stack on `10k` Pure-HW Mega-Corpus (`400`-Step Cap)

- **Slug:** `2026-12-05T16-45-exp-l6-rlvr-next-10k`
- **Status:** `STAGED / READY TO FIRE` (Slot 1 warm A100 hot-swap after `EXP-Z1`, reusable for `iter26_s2 4k` EMA!)
- **Default Warm-Start (`-BaseCkptHfPath`):** `checkpoints/iter25_s2/milestones/step_004000_ema.pt` (`NS 54.18`, `ALS 0.00% CFR`, `HW11v 0.5425/0.4570`); overridable for `checkpoints/iter26_s2/milestones/step_004000_ema.pt`.
- **Hard Step Cap:** **`400` steps** (empirically locked across 4/4 RLVR runs), milestones at **`200`** and **`400`** synced to HF (`checkpoints/<Tag>/`).

## Full `RLVR-Next` Stack Enabled (`train_grpo_rlvr.py`)
1. **DAPO (`0f8519f`):** `--ppo-epochs 2`, `--loss-norm token`, `--kl-token-mean`, asymmetric clipping `--clip-low 0.20 --clip-high 0.28`, stratified rollout temperatures `--stratified-temps 0.6,0.8,1.0,1.2`, `--zero-var-retries 1` (strict NC bypass), Cosine LR (`--warmup-steps 20 --min-lr-ratio 0.1`), `PolicyEMA` (`--ema-decay 0.995`), `--save-every-minutes 10`.
2. **DensePRM (`5370d45`):** `--dense-prm --dense-prm-alpha 0.35` (bar/system-level NW DP backpointer span credit assignment, 0 extra fwd passes, strict `alpha=0.0` NC bypass).
3. **MVSC (`aa5a7d1`):** `--unlabeled-multiview --unlabeled-compile-gate` (4-view `2` weak + `2` strong photo/±1.5° rot with view-matched logprobs, Rust `assembly-serialize` compile gate `4×` edge weight, anti-collapse floor) over **`datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar`** (`10,000` music-only pure-HW pages, `47% 20c_21c / 33% 19c / 20% <=18c`, `88.6% 3+ staves`, `12/12` Eyeball QA).
4. **Learn25 Layer-3 Anti-Erasure (`cd62547`):** `--expr-preserve-weight 0.25` (penalizes dropping expressive/text tokens below reference density, strictly `0.0` on `neg_control`, zero hallucination bonus).
5. **Hard-Confounder `neg_control` Lock (`>= 10%`):** `--hw-curriculum` on `exp_l2b_labeled_curriculum.tar` + `exp_d8_shard04` guarantees `>= 10%` `neg_control` batches to lock **`24/24` NC PASS**.
6. **Mandatory Pre-Launch Gate:** `colab_remote_exp_l6_unified.py` runs a **20-step perf gate** automatically on fresh start before launching the 400-step run.

## Quick Launch
```powershell
# Hot-swap onto Slot 1 warm A100 (iter25_s2 4k EMA):
.\experiments\2026-12-05T16-45-exp-l6-rlvr-next-10k\launch_exp_l6_unified.ps1 -SessionName exp-z1-slot1 -ReuseExistingSession

# Reuse for iter26_s2 4k EMA:
.\experiments\2026-12-05T16-45-exp-l6-rlvr-next-10k\launch_exp_l6_unified.ps1 -BaseCkptHfPath checkpoints/iter26_s2/milestones/step_004000_ema.pt -Tag exp_l6_unified_iter26_4k
```
