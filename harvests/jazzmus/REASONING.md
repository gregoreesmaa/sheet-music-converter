# Legal & TDM Reasoning — `jazzmus` (`PRAIG/JAZZMUS`)

- **Decision:** `QUARANTINED_LICENSE / PRUNED — DO NOT TRAIN` *(permanently blocked in Tier-3 `_QUARANTINE_HARD_SUBSTRINGS` of `audit_hw_variance.py` per 20/20 Defense Army audit; excluded from all training manifests)*
- **Review Date:** `2026-12-17`
- **Prior Local Staging Path:** `D:\tmp\hw-nc-cleared\jazzmus\` *(pruned; zero rows in any active training manifest)*

---

## 1. 20/20 Defense Army Audit Findings (Why Permanently Pruned)

1. **268/293 Rows `All Rights Reserved` (Only `8/293` = `2.73%` Verified EU-PD):**
   - Full composition-level audit of `PRAIG/JAZZMUS` (`293` handwritten jazz lead sheets) confirmed that **268/293 rows** are contemporary in-copyright jazz standards carrying explicit `All Rights Reserved` rights, and only **`8/293` rows (`2.73%`)** are verified EU Public Domain.
2. **Wikifonia `Musi©opy` License Expired December 25, 2013 (Fatal Lawful-Access Failure):**
   - Underlying lead sheets trace to **Wikifonia.org**, whose Dutch `Musi©opy` sheet-music license **expired on December 25, 2013** (resulting in Wikifonia's shutdown).
   - Because **EU CDSM Directive Art. 4(1)** and **Estonian AutÕS § 19²** strictly require **lawful access** to the source works, unauthorized post-2013 redistribution of Wikifonia lead sheets fails the upstream lawful-access prerequisite.
3. **Spanish TRLPI Art. 32.5 Excludes Musical Scores:**
   - The University of Alicante (Spain) academic upload cannot cure upstream lawful access via Spanish quotation/educational exceptions, as **Spanish TRLPI Art. 32.5** expressly excludes musical scores (*partituras musicales*).
4. **All Legal Workarounds Exhausted and Rejected (20/20 Unanimous):**
   - Every proposed workaround — **Art. 3 -> Art. 4** research-to-commercial handoff, **InfoSoc Art. 5(1)** transient copies, ***Pelham*** sampling/transformative doctrine, ***GS Media*** hyperlinking/knowledge defenses, direct PRAIG bilateral license, and **`JAZZMUS_Synthetic`** — failed on the upstream Wikifonia/in-copyright lawful-access defect.
5. **Clean-Room Replacement (`22×` Larger, Zero Legal Risk):**
   - Fully replaced **`22×` over** by clean-room synthetic jazz lead sheets generated via `hw-score-sim` + permissive jazz engraving fonts (`Petaluma`, `MuseJazz`, `GoldenAge`, `ScoreStroke`) over verified PD/clean-room harmonic progressions.

---

## 2. Enforcement

- **Hard-Blocked in `audit_hw_variance.py`:** Removed `"jazzmus"` from `ART4_PRIVATE_TRAIN_SLUGS` and added `"jazzmus"` to Tier-3 `_QUARANTINE_HARD_SUBSTRINGS` (permanent `[P0]` rejection regardless of `private_train_art4=True` or license tag).
- **Zero Active Rows:** `0` rows from `jazzmus` are permitted in any `iter36+` manifest or training run.
