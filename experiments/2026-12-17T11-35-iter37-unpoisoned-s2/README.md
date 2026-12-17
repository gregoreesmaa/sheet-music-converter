# 2026-12-17T11-35-iter37-unpoisoned-s2 — UniOMR-144M `iter37` Clean Unpoisoned S2 + JEPA + Upgear/Ribbon + TagInsert

- **Status:** `RUNNING` (Local RTX 4080 SUPER, `0.00` Dec 2026 Colab CU)
- **Baseline Commit SHA:** `feb3d0e` (`origin/master`)
- **Warm-Start Checkpoint:** `D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt` (`750 -> 760` vocab, `524` tensors loaded, `0` shape-skipped; `146,888,289` trainable params)
- **Hypothesis:** Training `UniOMR-144M` (`v3_rebalanced_140m`) on 100% unpoisoned, 5-layer eval-overlap-free data (`65,338` static SFT pages incl. `893` rescued `<sys>`-aligned 20c `Meertens MTC` GOLD pages + `53,115` clean JIT symbolic works + `16,922` clean Tier-1 unlabeled real-HW JEPA pages) combined with the rescued `iter37` architecture suite (`UpgearHead` + `SystemRibbonHead` + `QueryBoundedSpatialBias` + `JointSFTJEPAHead` + `StrokeHogHead` + `TagInsertEditorHead` + `ScoreStroke` MIT / `jazz_leadsheet` OFL JIT presets + permanent `<transpose>`/text-span poison guards) will cleanly beat `iter35_16k` on `OMR-NorthStar v0.3` (`261p`, `24/24` NC) with zero train/test contamination.

## Quick Links
- Execution plan, exact command, perf gate, and decision tree: [`PLAN.md`](PLAN.md)
- Outcome (filled after `4k` / `8k` / `16k` NorthStar v0.3 evals): `OUTCOME.md` *(pending)*
- Local checkpoints: `D:\tmp\uniomr-144m-iter37\` *(contains `EU_LOCAL_ONLY` Tier-2 training data — NEVER upload checkpoints trained on Tier-2 data? Note: model weights follow repo policy; Tier-2 raw datasets stay strictly local)*
