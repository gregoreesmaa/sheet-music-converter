# Iter 20 — 100% Pure `bekern-full` (`747`-Vocab, `pos_weight=32.0`, `VARIANCE.md` v3 Exit-0) Tight 6k SFT

**Experiment ID:** `2026-12-03T14-03-iter20-pure-bekern-full-6k`  
**Status:** `PLANNED` → `RUNNING` (Colab Slot 1 `iter20-slot1`)  
**Warm-Start Checkpoint:** `checkpoints/iter19_s2/milestones/step_002000_ema.pt` (`746 -> 747` vocab auto-expanded, `NS=51.98`, `CDR=91.29`, `RWP=90.88`, `HWM=34.01`, `CFR_HWM=30.0%`, `S_expr_text=0.2566`, `PR 0.9795/0.9526`, `HW11_valid 0.4653/0.3999`, `4/4 NC PASS`).

## Summary & Hypothesis

First 100% pure `bekern-full` (`layer_mask=15`, zero legacy pre-`bekern-full` poison) SFT flagship run built on Agent 3's `VARIANCE.md` v3 Exit-0 manifest (`13,787` rows, `4.50 GB` on HF `datasets/iter20/`), combining:
1. **`text_mode_gate_pos_weight=32.0` (`6512a56`):** Fixes the 1:32 Layer-3 text-gate class imbalance that capped `iter19_s2` at `S_expr_text = 0.2655` (confirmed by Agent 2 Probe B).
2. **`747`-vocab NFC-normalized `bekern-full` (`b923581`) + `--require-bekern-full-gt`:** Zero tofu, zero non-NFC drift, zero pre-`bekern-full` rows.
3. **`--aug-curriculum-ramp` + `--max-image-repeats 4` + `EXP-D8` `T4` omitted-clef + `v0.10.17` 20c–21c modern HW + `instruments_5k` + `jazz_slash_600` + `multilingual_l3_500` + `nonlatin_unicode` + `Wave 5` GOLD.**
4. **Tight `6,000`-step WSD SFT cycle** (`milestones: 2k, 4k, 6k`, `wsd_decay_frac=0.15`) to feed immediately into **`EXP-L3`** (Verifier-v2 Dr. GRPO).

## Quick Links

- **Plan & Perf Gate:** [PLAN.md](PLAN.md)
- **Colab Remote Runner:** [colab_remote_iter20.py](colab_remote_iter20.py)
- **Windows Launcher:** [launch_iter20_slot1.ps1](launch_iter20_slot1.ps1)
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/iter20_s2/`
- **HF Dataset:** `datasets/iter20/uni_fullpage_iter20_colab.jsonl` + `datasets/iter20/shards/iter20_shard_0{0..6}.tar` (`4.50 GB`)
