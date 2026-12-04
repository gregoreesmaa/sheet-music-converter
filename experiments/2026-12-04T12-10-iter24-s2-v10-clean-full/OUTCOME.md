# OUTCOME — `iter24_s2` (`v10_iter24` + `EXP-U02` Substrates + `EXP-U05` KL-Lock, `6,000` Steps)

- **Verdict:** **`PROMOTE` (as SFT base for `EXP-L4` clean 3-term multiplicative RLVR; available in WebUI model dropdown)**
- **WebUI Default Decision:** Live WebUI default remains **`EXP-L3 step_000400`** (`NS v0.3 = 55.77`, `HWM = 42.27`, `CFR_HWM = 15.0%`, `dbcbaee`) until `EXP-L3 800` or `EXP-L4` beats it; `iter24_s2_6k` is exported and selectable in the WebUI dropdown (`d12b9a9`).
- **Date Closed:** `2026-12-04`
- **Artifacts on Disk:**
  - `2k` EMA: `D:\tmp\northstar-eval-runs-v0.3\iter24_s2_2k\report.json` & `D:\tmp\uni-omr-suite31-ood\iter24_s2_2k\report.json`
  - `6k` EMA: `D:\tmp\northstar-eval-runs-v0.3\iter24_s2_6k\report.json` & `D:\tmp\uni-omr-suite31-ood\iter24_s2_6k\report.json`

## Measured Results (`NorthStar v0.3` 261p + `suite31_hw` 90p)

| Milestone | NS v0.3 | M_geom | Tier-W | CDR (CFR) | ALS (CFR) | RWP (CFR) | HWM (CFR) | 20c_21c | NC (v0.3) | S_note / S_struct / S_expr (text) | mean_NTSR / NUPR | S31 PR (C/P) | S31 HW14 (C/P) | S31 HW11_valid (C/P) |
|---|---:|---:|---:|---|---|---|---|---:|---|---|---|---|---|---|
| `iter23_s2 2k` (prev SFT base) | `52.47` | `66.49` | — | — | `89.22 (2.33%)` | — | `40.38 (25.0%)` | — | `22/24` | — | — | — | — | `0.5151 / 0.4510` |
| **`iter24_s2 2k` EMA** | `50.78` | `66.27` | `52.47` | `73.88 (23.16%)` | `87.39 (4.65%)` | `74.45 (16.46%)` | `40.13 (30.00%)` | — | — | `0.8210 / 0.8819 / 0.5436 (0.2852)` | `0.678 / 15.2%` | `0.9326 / 0.9410` | `0.4199 / 0.3657` | `0.5091 / 0.4412` |
| **`iter24_s2 6k` EMA (PROMOTED SFT BASE)** | **`51.26`** | **`67.42`** | **`55.48`** | **`77.40 (18.95%)`** 🏆 | **`89.73 (2.33%)`** 🏆 | **`76.39 (15.19%)`** 🏆 | `38.96 (30.00%)` | **`61.47`** 🏆 | **`24/24 (0.0% NMHR)`** 🏆 | **`0.8391 / 0.8879 / 0.5793 (0.3186)`** 🏆 | **`0.722 / 11.8%`** 🏆 | `0.9347 / 0.9296` | **`0.4229 / 0.3628`** | **`0.5116 / 0.4380`** |

🏆 = All-time best on NorthStar v0.3 (`261p`) across all evaluated models.

## Key Takeaways & Hypothesis Verification

1. **`24/24` v0.3 Negative Controls Locked (`0.0% NMHR`):** Adding `292` hard graphical chord-over-lyric NCs in `datasets/iter24/` completely closed `nc03-hard-chord-lyric-01/02` (`22/24 -> 24/24 PASS`).
2. **Zero `2k -> 6k` HW Drift:** Unlike `iter23_s2` (which drifted `HW11_valid 0.5151/0.4510 -> 0.5023/0.4186` and `NS 52.47 -> 49.03` from `2k -> 4k`), `iter24_s2` held HW rock-steady from `2k -> 6k` (`HW11_valid 0.5091/0.4412 -> 0.5116/0.4380`, `HW14 0.4199/0.3657 -> 0.4229/0.3628`, HW photo DecOK `78.6% -> 85.7%`) while climbing on every printed/expressive/20c-21c axis (`M_geom +1.15`, `Tier-W +3.01`, `CDR +3.52`, `ALS +2.34`, `RWP +1.94`, `S_expr +0.0357`, `S_expr_text_nonempty 0.0097 -> 0.0457`, `NUPR 15.2% -> 11.8%`).
3. **Forensic Fixes Landed from `Learn24-01..06` (`569083f`):**
   - Enforced `n_staves >= 8` (incl. `16–24` st), `bars_per_sys >= 3` / `>= 4` total bars, and visible `<part-name>` / `<transpose>` guard in `build_iter24_orchestral_boost.py`.
   - Added dedicated `<multirest>` quota in `build_iter24_printed_tails.py` + phantom all-rest extra-staff guard inside `rlvr_clean_verifier.py` (`staff_consist_ok`).
   - Surfaced `assembly-serialize --lenient` `DecodeWarnings` & `schema_v1/v2a` telemetry in `dual_verifier.py` / `eval_uni_northstar_infer.py`.

## Next Action

- **Warm-start `EXP-L4`** (`v24_clean` 3-term smooth multiplicative RLVR, pre-staged at `bd7a632` with `569083f` phantom all-rest staff guard) directly from **`iter24_s2 6k` EMA** to push `HWM` (`38.96 -> 45+`) and `NS v0.3` past `EXP-L3 400` (`55.77`) while preserving `iter24_s2 6k`'s all-time `CDR/RWP/ALS/20c_21c/S_expr` and `24/24 NC` records.
