# Progress — `omr-northstar-eval-pack`

> **STRICTLY EVAL-ONLY (`0` training rows, zero-leakage quarantined).**

## Timeline & Completed Milestones
1. **`OMR-NorthStar v0.2` Baseline (`2026-11-26`):** Initial `117`-page evaluation pack (`D:\tmp\northstar-eval-pack-v0.2\`, `northstar_eval_pack_v0.2.tar.gz`) used to benchmark early UniOMR iterations (`iter10_5`–`iter15`) and external OMR baselines (`Audiveris`, `homr`, `oemer`, `SMT++`, `Clarity-OMR`, `Legato`, `OmniOMR-Zeus`, `Score-Reader`, `Qwen2.5-VL`).
2. **`OMR-NorthStar v0.3` Merged Staging Pack (`2026-12-03`):** Frozen **`261`-page** pack (`D:\tmp\northstar-eval-pack-v0.3\manifest.json`, `created_at="2026-12-03T08:18:54Z"`, `eval_only=true`) merging:
   - `v0.2` base (`117` pages)
   - `staging_capture_nc` (`72` pages — expanded live multi-engraver `Verovio`/`MuseScore4`/`LilyPond`/`OSMD`, capture variants, and `20` additional clean/photo negative controls)
   - `staging_hwm_rep` (`72` pages — expanded repertoire, conductor/rare parts, and `20` double-blind human-adjudicated `HWM` pages)
3. **Vault-60 Holdout Isolation (`2026-12-05..06`):** Companion `D:\tmp\northstar-vault-60\manifest.json` quarantined alongside `v0.3` in the `Global EvalBlocklist`; `1,421` Vault-60 overlaps and `1` eval-blocklist overlap were purged during `pre-engraved-archival-prints` hygiene.
4. **Sole Canonical Benchmark Decision (`2026-12-13`):** Per explicit user decision, `suite31_hw` was formally deprecated in favor of **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY**.
5. **Zero-Leakage Audit & Latest ATH Result (`2026-12-13..14`):**
   - Verified **`0` training rows** from `OMR-NorthStar` in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows).
   - Current all-time headline champion (`iter29_s2_4k_reval_v2`, `mscz-rs@e1d171e` + `sheet-music-converter@dae7f25`): **`NS = 62.46 / 100.00`**, **`M_geom = 73.23`**, `Tier-Weighted NS = 66.34`, **`HWM = 51.60 / 10.00% CFR`**, **`24/24` NC PASS** (`0` trunc / `0` no_eos / `0` py-fallback).
