# `2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits` — EXP-D23: V5Wave-Jazz-BigBand & Surgical 10D Tail Micro-Waves (`~2,000p` CPU Data Wave for `iter27+`)

- **Experiment ID:** `2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits` (`EXP-D23` / `V5Wave-Jazz-BigBand-Deficits`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(Pure CPU data-wave generation, rendering, photo-degradation, and strict `VARIANCE.md v5` audit; pairs with `2026-12-06T13-38-v5wave-choir-unicode-lyrics` to feed a 100%-passing `iter27+` manifest)*
- **Baseline Git SHA:** `770cfb4` (`master`, includes `aff757d` `--randomize-engraving-geometry`)
- **Primary Baselines (Frozen Controls):**
  - **Manifest Baseline (`D:\tmp\iter26_v5_10d_deficits.json`, `43,722` total / `42,616` music rows):**
    - `t=2` covering array: `877 / 1,199` (`73.14%`), `222` zero cells, `100` under-min cells
    - `t=3` risk slices: `8 / 12` passing — failing: `tacet_squiggle_slice` (`0p`, `0` works), `organ_3staff_pedal_xstaff` (`1p`, `1` work), `pop_pvg_nav_volta` (`12p`, `5` works), *(plus `choral_melisma_multiverse` `0p`, handled by sibling `2026-12-06T13-38-v5wave-choir-unicode-lyrics`)*
    - `[P0]` hygiene blocker: `v5_nh_slash_pitched_leak` (`80p`, cap `0`)
    - `[P1]` quota shortfalls: `t6_landscape_jazz_font_share = 13.86%` (target `>= 35%`, `n=974`), `spiral_left_share = 0.44%` (target `>= 15%`, `n=34,481`), `mid_piece_pickup_pct = 0.622%` (target `>= 1.5%`)
  - **Model Baseline (Live Champ):** `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `24/24 NC PASS`, `HWM = 43.13 / 25.0% CFR`, `0/0` trunc).

---

## Summary & Hypothesis

**Single Variable Tested (Targeted `~2,000`-Page `VARIANCE.md v5 (10D)` Deficit-Closing CPU Data Wave):** Generating a strictly commercial-clean, surgical **`~2,000`-page** CPU data wave (`< 4%` of the `~50k+`-row `iter27` training mix) closes every remaining non-choral `[P0]` and `[P1]` deficit in `D:\tmp\iter26_v5_10d_deficits.json` without diluting the classical printed or real/synthetic handwritten training distribution:

1. **`V5Wave-Jazz-BigBand` (`~1,600p`):**
   - Curved/bracketless jazz tuplets (`jazz_curved_tup`) and canonical unpitched `nh-slash` + `<harm>` (paired with canonical unpitched `nh-slash` emission, eliminating the `80p -> 0p` `v5_nh_slash_pitched_leak` `[P0]` blocker).
   - `TACET` wavy staves (`tacet_squiggle_slice` / `tacet_squiggle`: **`0p -> >= 30p`**, `>= 5` unique works).
   - 12–24-staff landscape JazzFont / Petaluma big-band scores (`t6_landscape_jazz_font_share`: **`13.86% -> >= 35%`**).
   - `--profile-mix variance_v4` photo-degradation + spiral-bound/3-ring binding (`spiral_left_share`: **`0.44% -> >= 15%`** when combined with the `iter27` `variance_v4` re-degrade pass).
   - `--randomize-engraving-geometry` (`aff757d`, 13 deterministic `.mss` publisher engraving-geometry keys) so the encoder generalizes across publisher staff spacing, stem weights, and beam thicknesses.
2. **Surgical `10D` Tail Micro-Waves (`~400p`):**
   - `organ_3staff_pedal_xstaff` (**`1p -> >= 20p`**, `>= 5` unique works).
   - `pop_pvg_nav_volta` (**`12p -> >= 40p`**, `>= 5` unique works).
   - `hw_sim × tab_guitar` (**`0p -> >= 80p`**, `>= 5` unique works via `hw-score-sim`).
   - `cutaway_part_multirest` (filling under-covered `t=2` cutaway/multirest cells across portrait & landscape parts).
   - `2–3×` mid-piece `<pickup>` upsample (`mid_piece_pickup_pct`: **`0.622% -> >= 1.5%`**).
   - `1–2%` visual-only ossia distractors (visual ossia staves rendered on the page with main-staff-only canonical GT, teaching the model to suppress spurious ossia duplication).

**Why We Expect It to Help:** Adding a bounded `< 4%` surgical wave targets exact structural blind spots measured on `NorthStar v0.3` (jazz slash/comping, big-band landscape dense staves, `TACET` squiggles, 3-staff organ pedal cross-staff, PVG navigation voltas, handwritten guitar TAB, mid-piece pickups, spiral bindings, and engraving-geometry variance) while strictly preserving the core classical/HW mix (`>= 96%` unchanged) and enforcing `0` `bekern-full` GT violations (`validate_bekern_full_gt_rows`), `0` `[P0]` `VARIANCE.md v5` blockers (`audit_hw_variance.py --v5-10d --strict`), and `24/24 NC PASS`.

---

## Quick Links

- **Execution Plan, Exact Commands, QA & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Source Deficit Audit:** `D:\tmp\iter26_v5_10d_deficits.json`
- **Relevant Repo Tooling:**
  - `VARIANCE.md v5` Auditor: [`tmp-train/mvd/audit_hw_variance.py`](../../tmp-train/mvd/audit_hw_variance.py) + [`tmp-train/mvd/variance_v5_10d.py`](../../tmp-train/mvd/variance_v5_10d.py)
  - GT Validator (`validate_bekern_full_gt_rows`): [`tmp-train/mvd/train_uni_v2.py`](../../tmp-train/mvd/train_uni_v2.py#L4657-L4690)
  - Engraving-Geometry Randomizer (`aff757d`): [`data-gen/score-render/src/main.rs`](../../data-gen/score-render/src/main.rs) & [`tmp-train/mvd/build_full_rerender_v1.py`](../../tmp-train/mvd/build_full_rerender_v1.py)
  - Existing Jazz / Big-Band & Slash Utilities: [`tmp-train/mvd/build_bigband_jazz_wave.py`](../../tmp-train/mvd/build_bigband_jazz_wave.py), [`tmp-train/mvd/build_jazz_slash_shape_distractors.py`](../../tmp-train/mvd/build_jazz_slash_shape_distractors.py)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits.json`
  - Staged dataset tarball: `datasets/exp_d23_v5wave_jazz_bigband_deficits.tar`
  - Manifest & audit artifacts: `datasets/exp_d23_v5wave_jazz_bigband_deficits_manifest.jsonl`, `evals/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits_audit.json`
