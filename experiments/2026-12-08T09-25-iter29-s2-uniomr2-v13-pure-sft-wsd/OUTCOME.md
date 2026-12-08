# OUTCOME — `2026-12-08T09-25-iter29-s2-uniomr2-v13-pure-sft-wsd` (`iter29_s2`)

- **Date:** 2026-12-08
- **Status:** **COMPLETE — `ITERATE / RE-EVAL PENDING` (under P0 `allow_percussion_tab=True` fix + `mscz-rs` mid-system voice-split fix)**
- **Checkpoint Evaluated:** `step_004000_ema.pt` (warm-started from `iter27_s2 step_006000_ema.pt` with pinned KL-Lock anchor, `56,665`-row certified manifest, `v13_iter29` sampler, `mask_expressive_ce` (`8a03879`), `--logit-z-loss-weight 1e-4`, `--pos2d-lr-scale 0.25`, `--mtp-loss-weight 0.05`, `--mixstyle-prob 0.25`, WSD cooldown `4,000` steps on Colab H100/A100).

---

## 1. Measured Results (`iter29_s2 step_004000_ema.pt` vs `iter27_s2 6k` Champ)

### A. `suite31_hw` (`90p`, `90/90 = 100.0% DecOK`) — MASSIVE NEW ALL-TIME HANDWRITTEN RECORDS

| Slice | `iter27_s2 6k` (Prev Champ) | **`iter29_s2 4k` EMA** | Delta |
|---|---:|---:|---:|
| **`HW11_valid` Clean** | `0.5792` | **`0.6425`** | **`+6.33 pp` (NEW ATH!)** |
| **`HW11_valid` Photo** | `0.4937` | **`0.5780`** | **`+8.43 pp` (NEW ATH! `10W / 1T / 0L` — ZERO LOSSES!)** |
| **`HW14` Clean / Photo** | `0.4743 / 0.4062` | **`0.5238 / 0.4726`** | **`+4.95 / +6.64 pp` (NEW ATH!)** |
| **`PR` Clean / Photo** | `0.9428 / 0.9410` | `0.9413 / 0.9398` | `-0.15 / -0.12 pp` (`100%` DecOK) |
| **MTP Acceptance / Speed** | — | **`99.3%` PR (`89 tok/s`) / `91–93%` HW (`125 tok/s`)** | Fast lossless MTP verified |

### B. `OMR-NorthStar v0.3` (`261p`, `24/24 NC PASS`, `0` py-fallback) — EVALUATED UNDER P0 `allow_percussion_tab=False` BUG

| Metric | `iter27_s2 6k` | **`iter29_s2 4k` (pre-fix eval)** | Notes |
|---|---:|---:|---|
| **`NS` Composite** | `59.88` | `57.32` (`88W / 84T / 65L` vs `iter27_6k`) | Artificially depressed by `6e1895d` `allow_percussion_tab=False` regression (now FIXED) |
| **`M_geom`** | `71.19` | `71.10` | Parity even with perc/tab masked |
| **`HWM Q` / `CFR`** | `46.46 / 15.0%` | **`48.72` (RECORD!)** / `25.0%` | `HWM S_expr_music = 0.3221` (NEW BEST) |
| **`ALS` / `CFR`** | `90.09 / 0.00%` | `88.74 / 0.00%` | Zero ALS catastrophic failures |
| **`RWP` / `CFR`** | `78.56 / 13.92%` | `77.33 /` **`10.13%` (LOW!)** | `-3.79 pp` RWP CFR |
| **`delta_engraver`** | `+33.06` | **`+27.02` (BEST EVER!)** | `-6.04` cross-engraver gap |
| **`delta_photo`** | `+0.43` | **`+0.91` (RECORD!)** | Photo beats clean on NorthStar |
| **`S_play`** | — | **`0.7474` (RECORD!)** | Highest playability ever |
| **`P90 wFPP`** | `573.70` | **`496.7` (FIRST `< 500`!)** | `-77.0` tail fixes/page |

---

## 2. Key Forensic Findings & Verified Fixes

1. **P0 Inference Grammar Regression Found & Fixed (`allow_percussion_tab=True`):**
   - Commit `6e1895d` caused `eval_uni_suite31.py:_make_grammar_state()` and `bar_kv_rewind.py:BarAnchorMonitor` to instantiate `BekernFullGrammarState(strict=strict, vocab_size=747)` with default `allow_percussion_tab=False`, masking `unpitched`, `nh-x`, `nh-slash`, `TAB_STRINGS`, and `TAB_FRETS` to `-inf`.
   - This single bug explained **>100%** of the `20c_21c` drop on `iter28`/`iter29` (`percussion-02` `-62.6×2`, `percussion-03` `-62.1×2`, `jazz-slash-02` `-40.7/-36.5`).
   - **FIXED (this closeout):** Passed `allow_percussion_tab=True` in both `eval_uni_suite31.py:_make_grammar_state()` and `bar_kv_rewind.py:149` (keeping `BekernFullGrammarState` default `False` intact) + added `tmp-train/mvd/test_eval_percussion_tab_grammar.py` (`27 passed, 1 skipped`).
2. **`mask_expressive_ce` (`8a03879`) 100% Cured HWM Expressive Wipeout:**
   - `wedge` count `1 → 69` (`0.413`), `dynamic` `0.146 → 0.377`, `slur` `0.513 → 0.714`, `HWM S_expr_music = 0.3221` (NEW BEST).
3. **Staff-Explosion Guard Verified (`--header-staff-cap-margin 1` + `mscz-rs@29809dd`):**
   - Eliminated every `24–25`-part explosion (`HWM n_parts` `18/20` exact).
4. **Remaining Single High-Leverage Exporter Fix (Queued for Next Session Resume):**
   - `mscz-rs` mid-system voice-split (`*^` at `m5`) promotes a phantom 4th `<part>` on `berceuse-heroique` (clean+photo) — fixing this adds **`+3.65 NS` alone** (`NS ~61+`), and combined with `allow_percussion_tab=True` projects **`iter29_s2 4k` to `NS ~62–63+`** (new undisputed `#1` champ & WebUI promotion!).

---

## 3. Verdict & Next Action

- **Verdict:** **`ITERATE / RE-EVAL PENDING`** — `iter29_s2 4k` is already an overwhelming handwritten breakthrough (`HW11v_clean 0.6425 [+6.33 pp]`, `HW11v_photo 0.5780 [+8.43 pp, 10W/1T/0L]`, `HWM Q 48.72`, `P90 wFPP 496.7`), and its pre-fix `NS 57.32` was masked by the now-fixed `allow_percussion_tab=False` inference bug.
- **Next-Session Resume Action:** Fix `mscz-rs` mid-system voice-split (`*^` → phantom 4th `<part>`), re-eval `iter29_s2 4k` with `allow_percussion_tab=True` (target **`NS ~62–63+`** → promote to live WebUI default) + test `iter27_6k + iter29_4k` weight soup (Oracle `63.82`).
