# Progress — `hw-score-sim-synth`

## Wave History & Verified Milestones
1. **Legacy & Early `v0.8–v0.10.17` Waves (`2026-11-30..12-03`):**
   - `hwsim-v08-train` (`1,600`), `hwsim-v09-train` (`2,803`), `hwsim-v091-*` (`1,802`), `hwsim-v092-*` (`1,004`), `EXP-D2..D7` (expressive/all-centuries waves, e.g., `EXP-D5` `3,887` rows), `EXP-D8` (`1,500` unpacked), `EXP-D9` (`4,500` unpacked). Legacy `data-gen/hand-ink` dropped in favor of procedural `hw-score-sim`.
2. **`v0.10.19+` / `VARIANCE.md v4` Full-Page `bekern --full` Waves (`EXP-D11..D21`, `2026-12-04..06`, `PROMOTE`):**
   - `11` Kaggle CPU waves (`EXP-D11..D21`, pinned up to `hw-score-sim@9ccd127` pre-R1 + `doc-photo-degrade@345de60`): **`48,556`** verified unpacked local pages (`49,088` raw) + local `hwsim_v01019_5k` (`5,000`) + `hwsim_20c21c_local_1200` (`1,223`) + `hwsim_20c21c_local_wave2_1000` (`1,000`).
3. **Bug-B / R1–R8 Quarantine & Surgical Poison Prune (`2026-12-06..07`):**
   - **`EXP-D22`, `EXP-D22b` (`3,750`), `EXP-D23-hwsim`, `EXP-D24-hwsim` QUARANTINED** after detecting pre-`sim50_r4` Bug-B GT-fidelity & R1–R8 sepia/hairline mode-collapse regressions.
   - Commit `0eded2c` surgically pruned `1,522` poisoned legacy `hw_sim` rows from training pools.
4. **Certified Zero-Bug `VARIANCE.md v5` 5-Way Parallel Waves (`EXP-D25..D30`, `2026-12-07..08`, `PROMOTE`):**
   - Pinned engine pair: **`hw-score-sim@a66d471` + `doc-photo-degrade@d49019e`** (`30/30` Kaggle CPU shards, `$0 / 0` GPU burn):
     - `EXP-D25`: `5,507` · `EXP-D26`: `5,501` · `EXP-D27`: `5,505` · `EXP-D28`: `5,530` · `EXP-D29`: `5,441` · `EXP-D30`: `5,458` = **`32,942` certified zero-bug `hw_sim` pages** (`3,400` `modern_tablet_stylus`, `2,197` `T6_orch 8–16st`, `5,305` `dense_choir_orch`, `54/54` visual eyeball PASS).
5. **Active Training Manifest Integration (`2026-12-08..14`):**
   - `iter29` manifest (`D:\tmp\uni_fullpage_iter29.jsonl`): `26,417` `hw_sim` rows.
   - Certified `v5` manifest (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`): **`28,670`** synthetic-HW rows (`25,333` `hw_sim` + `3,337` `synth_hw` = **`49.13%`** of `58,352`-row corpus; `64.20%` `20c_21c`).
   - Next wave **`EXP-D31`** (`experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md`) planned & ready on Kaggle 5-way CPU (`$0 / 0 CU`).
