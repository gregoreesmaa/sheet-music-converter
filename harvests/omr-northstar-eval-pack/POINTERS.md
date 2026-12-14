# Pointers — `omr-northstar-eval-pack`

> **STRICTLY EVAL-ONLY (`0` training rows, zero-leakage quarantined).**

## Local Disk Artifacts (`D:\tmp\`)
- **Canonical `v0.3` Eval Pack (`261` pages, `101` works, `24` NC):**
  - `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`manifest_merged_staging.json`)
  - `D:\tmp\northstar-eval-pack-v0.3\oracle_merged_v03.json` & `oracle_merged_v03_per_page.json`
  - `D:\tmp\northstar-eval-pack-v0.3\staging_capture_nc\` (`72` pages) & `staging_hwm_rep\` (`72` pages)
- **Latest ATH Eval Report (`NS = 62.46`, `M_geom = 73.23`, `HWM = 51.60 / 10.00% CFR`, `24/24` NC PASS):**
  - `D:\tmp\northstar-eval-runs-v0.3\iter29_s2_4k_reval_v2\report.json`
- **Historical / Companion Eval Packs (Also Strictly Eval-Only & Blocklisted):**
  - `D:\tmp\northstar-eval-pack-v0.2\` (`northstar_eval_pack_v0.2.tar.gz`, `117` pages — retired)
  - `D:\tmp\northstar-vault-60\manifest.json` (`Vault-60` holdout)
  - `D:\tmp\northstar-eval-runs-v0.3\` (all `v0.3` evaluation runs)

## Companion Repo, Evaluation Harness & Isolation Guards
- **Upstream Benchmark Repo:** `C:\Users\grego\projects\omr-northstar` (`omr-northstar@02a944c`)
- **UniOMR Evaluation Runners:** `tmp-train/mvd/eval_uni_northstar_infer.py`, `tmp-train/mvd/eval_northstar_runner.py`
- **Mandatory Post-Eval Forensic Loop:** `.agents/skills/learn-from-northstar/SKILL.md`
- **Zero-Leakage `[P0]` Blocklist Enforcer:** `tmp-train/mvd/audit_hw_variance.py` (`Global EvalBlocklist`) & `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.3)
