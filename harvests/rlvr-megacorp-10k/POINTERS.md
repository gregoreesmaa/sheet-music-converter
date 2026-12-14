# Pointers — `rlvr-megacorp-10k`

## Local Disk Artifacts (`D:\tmp\mega_corpus_200gb\`)
- **Packed Tarball (`2.702 GB`, `10,000` pages):** `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar`
- **Manifest (`10,000` rows):** `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.jsonl`
- **Summary JSON:** `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k_summary.json`
- **Blind Eyeball Contact Sheet:** `D:\tmp\mega_corpus_200gb\rlvr_megacorp_10k_eyeball.jpg`
- **Upstream Pruned Music-Only Manifest (`210,222` rows):** `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl`
- **Packing & Pruning Scripts:**
  - `D:\tmp\mega_corpus_200gb\prune_megacorp_music_only.py`
  - `D:\tmp\mega_corpus_200gb\repack_rlvr_10k.py`

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- Staged RLVR unlabeled archive: `rlvr_megacorp_unlabeled_10k.tar` (consumed by Colab A100 `EXP-L6-Unified`, `EXP-L6b`, `EXP-L6c` and Kaggle `2×T4` `omr-exp-d21-preeng-s0`)
- Public HF release (`10,000` pages companion release): `Open Sheet Music Archive` → `archival-handwritten-music-10k`

## Repo Scripts & Experiment Docs
- RLVR trainers & verifiers: `tmp-train/mvd/train_grpo_rlvr.py`, `tmp-train/mvd/train_joint_sft_rlvr.py`, `tmp-train/mvd/rlvr_grpo.py`, `tmp-train/mvd/rlvr_verifier.py`
- Key experiment records:
  - `experiments/2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr/PLAN.md`
  - `experiments/2026-12-06T06-50-exp-l6b-unified-iter26b-4k/OUTCOME.md`
  - `experiments/2026-12-07T04-45-exp-l6c-rlvr-next-iter27-6k/OUTCOME.md`
  - `experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md`
