# OUTCOME — `2026-12-07T04-45-exp-l6c-rlvr-next-iter27-6k` (`EXP-L6c`)

- **Verdict:** **`DISCARD`** — Post-WSD `RLVR-Next` (`DAPO` + `DensePRM 0.35` + `MVSC` + `5f5ba4d` + `--mvsc-zoomed-anchor`) on top of WSD-cooled `iter27_s2 6k` (`NS 59.88`) regressed composite `NS v0.3` to **`58.17` (`200 EMA`)** and **`58.11` (`400 EMA`)** (`-1.77 NS` vs `iter27_s2 6k` base), driven by `HWM CFR` rising from `15.0% -> 20.0%` (`+5.0 pp`). Confirms the campaign policy: **Pure SFT + WSD Cooldown** beats post-WSD RLVR once the SFT base reaches `iter27` quality (`NS ~60`).
- **Completed:** `2026-12-07` (`19:24` local)
- **Platform:** Google Colab Slot 1 A100-40G (`exp-l6c-slot1`, `1daeccf`, `400/400` steps, `rc=0`, `exp-l6c-slot1` cleanly terminated on finish).
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24 NC`, `0` py-fallback)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`) & `suite31_hw` (`90p`)

| Metric | `iter27_s2 6k` Base (Champ) | `EXP-L6c 200 EMA` | **`EXP-L6c 400 EMA`** | Delta (`400` vs Base) |
|---|---|---|---|---|
| **NorthStar v0.3 Composite `NS`** | **`59.88`** | `58.17` | **`58.11`** | **`-1.77`** |
| **`M_geom`** | **`71.19`** | `70.89` | `70.84` | `-0.35` |
| **`Tier-W`** | `65.26` | `65.84` | **`65.86`** | **`+0.60`** |
| **`HWM` Q / CFR** | **`46.46` / `15.00%`** | `45.86` / `20.00%` | `45.76` / `20.00%` | `-0.70` / `+5.00 pp` |
| **`CDR` Q / CFR** | `78.13` / `15.79%` | `78.58` / **`13.68%`** | **`78.66` / `13.68%`** | **`+0.53` / `-2.11 pp`** |
| **`ALS` Q / CFR** | **`90.09` / `0.00%`** | `89.78` / `0.00%` | `89.61` / `0.00%` | `-0.48` / `0.00 pp` |
| **`RWP` Q / CFR** | **`78.56` / `13.92%`** | `78.04` / `13.92%` | `78.06` / `13.92%` | `-0.50` / `0.00 pp` |
| **`P90` / `NUPR`** | `573.70` / — | **`549.10`** / `8.0%` | `566.30` / `8.9%` | `-7.40` |
| **`24/24 NC` / `trunc` / `py_fallback`** | `24/24` / `2` / `0` | `24/24` / `1` / `0` | `24/24` / `3` / `0` | PASS |
| **`suite31_hw` `PR` (clean / photo)** | **`0.9428 / 0.9410`** | `0.9386 / 0.9370` | `0.9381 / 0.9370` | `-0.47 / -0.40 pp` |
| **`suite31_hw` `HW11_valid` (clean / photo)** | `0.5792 / 0.4937` | **`0.5805`** / `0.4845` | `0.5714 / 0.4843` | `-0.78 / -0.94 pp` |
| **`suite31_hw` `HW14` (clean / photo)** | `0.4743 / 0.4062` | **`0.4751`** / — | `0.4681 / 0.3984` | `-0.62 / -0.78 pp` |

---

## 2. Key Takeaways

1. **Diminishing/negative returns of post-WSD RLVR on a `~60 NS` SFT base:** Unlike `iter26b_s2 4k` (pre-WSD, `NS 54.17`), where RLVR recovered `+3.5–4.1 NS` by fixing structural/CFR errors, WSD-cooled `iter27_s2 6k` ALREADY achieved `15.79% CFR_max` and `100% suite31 DecOK` purely via SFT. Applying 400 steps of RLVR nudged `CDR CFR` down `-2.11 pp` and `Tier-W` up `+0.60`, but flipped 1 HWM page (`HWM CFR 15% -> 20%`), costing `-1.77 NS`.
2. **Focus shift to `iter28_s2` Pure SFT + WSD Cooldown:** All `407.77 CU` is now conserved for `iter28_s2` Pure SFT + WSD Cooldown on the expanded `EXP-D25` + `20c–21c` Symbolic GOLD dataset.

---

## 3. Artifacts & Provenance

- **NorthStar v0.3 Reports:** `D:\tmp\northstar-eval-runs-v0.3\exp_l6c_{200,400}_ema\report.json`
- **Suite31 HW Reports:** `D:\tmp\uni-omr-suite31-ood\exp_l6c_{200,400}_ema\report.json`
- **Local Checkpoints:** `D:\tmp\exp-l6c-milestones\step_000{200,400}_ema.pt`
- **HF Cleanup:** Discarded `checkpoints/exp_l6c_unified_10k_iter27_6k/` pruned from HF (`~1.58 GB` reclaimed; local copies retained on `D:\tmp`).
