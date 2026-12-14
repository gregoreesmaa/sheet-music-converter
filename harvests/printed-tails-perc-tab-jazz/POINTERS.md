# Pointers — `printed-tails-perc-tab-jazz`

## Local Disk Artifacts (`D:\tmp\`)
- **Certified `v5` Training Manifest (`2,057` core + `3,610` companion tail rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`
- **`V4Wave-01..03` Printed Tail Waves (`D:\tmp\iter25_v4_waves\`):**
  - `D:\tmp\iter25_v4_waves\bigband_jazz\manifest.jsonl` (`343` rows)
  - `D:\tmp\iter25_v4_waves\pvg_tab\manifest.jsonl` (`287` rows)
  - `D:\tmp\iter25_v4_waves\cutaway_parts_perc\manifest.jsonl` (`251` rows)
  - `D:\tmp\iter25_v4_waves\audit_strict_combined.json`
- **`rerender_full` Printed Tail Pools (`D:\tmp\rerender_full\`):**
  - `D:\tmp\rerender_full\jazz_slash_600\manifest.jsonl` (`596` rows)
  - `D:\tmp\rerender_full\perc_tab_rare_500\manifest.jsonl` (`490` rows)
  - `D:\tmp\rerender_full\pd_landscape_600\manifest.jsonl` (`598` rows)
  - `D:\tmp\rerender_full\nonlatin_unicode_boost\manifest.jsonl` (`271` rows) & `nonlatin_unicode_boost_v2\manifest.jsonl` (`415` rows)
  - `D:\tmp\rerender_full\instruments_5k\manifest.jsonl` (`1,738` rows)
- **Additional / Legacy Local Pools:**
  - `D:\tmp\iter24_printed_tails\manifest.jsonl` (`219` rows, `audit_v3.json`, `rerender_scorecard.json`)
  - `D:\tmp\iter15-variance-tail-2k\manifest.jsonl` (`2,000` legacy `bekern-v2a` rows, `stats.json`)

## Repo Scripts, Audits & Planned Experiments
- **Planned `VARIANCE v5 (10D)` Wave (`EXP-D23`):** `experiments/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits/PLAN.md`
- **Variance Standard & Strict Auditor:** `VARIANCE.md`, `tmp-train/mvd/audit_hw_variance.py`, `tmp-train/mvd/variance_v5_10d.py`
- **Rendering & Degradation Crates:** `data-gen/score-render`, `data-gen/photo-degrade` (`doc-photo-degrade`), `converter/assembly-serialize` (`mscz-rs`)
- **Inference Grammar Fix (`allow_percussion_tab=True`):** `tmp-train/mvd/eval_uni_suite31.py`, `tmp-train/mvd/bar_kv_rewind.py` (commit `f40ffea`)
