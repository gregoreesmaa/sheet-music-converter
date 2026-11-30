# OUTCOME — Iter 16a Ordering & Clean HW Remix 24k (`iter16a_s2` + `iter16a_kdhw`)

- **Experiment ID:** `2026-11-30T18-10-iter16a-ordering-remix-24k`
- **Status:** `COMPLETED (STOPPED AT 8K GATE)`
- **Completed UTC:** `2026-11-30T22:21:15Z`
- **Platforms:** Colab A100 (`iter16a-s2-a100`, primary `iter16a_s2`) + Local RTX 4080 SUPER (A/B arm `iter16a_kdhw`)
- **HF Artifact Paths:** `gregoreesmaa/sheet-music-converter-omr` — `checkpoints/iter16a_s2/milestones/step_004000_ema.pt`, `checkpoints/iter16a_s2/milestones/step_008000_ema.pt`
- **Local Eval Artifacts:**
  - `D:\tmp\iter16a-milestones\milestones.json`
  - `D:\tmp\iter16a-milestones\evals\step_004000_suite31_hw.json`, `step_004000_northstar_v02\report.json`
  - `D:\tmp\iter16a-milestones\evals\step_008000_suite31_hw.json`, `step_008000_northstar_v02\report.json` (`1,928.94 s`)
  - `D:\tmp\iter16a-milestones\evals\iter16a_kdhw_step004000_suite31_hw.json`
- **Verdict:** **`ITERATE`** — stop `iter16a_s2` cleanly at the 8k STOP gate (saving ~75 CU) and immediately launch **`iter16b`** (`experiments/2026-12-01T00-20-iter16b-v091-structfix-24k/`) warm-starting from `step_008000_ema.pt` with the `bar-rest` structural-weight fix, decode/export fixes, and `+4,599` `hw-score-sim` v0.9/v0.9.1 pages.

---

## Measured Results

### 1. `suite31_hw` (45 Pieces: 31 Printed + 14 Real Historical HW, Clean / Photo Strict Note F1)

| Model / Arm | Step | PR Clean | PR Photo | HW Clean | HW Photo | HW LCS (C/P) | All-45 Clean | All-45 Photo | DecOK (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iter 14 `v2a` (same-pack ref) | 16k | `0.9345` | `0.9291` | **`0.2650`** | **`0.2450`** | — | — | — | — |
| Iter 15 `pro200m` (warm-start base) | 64k EMA | `0.9398` | `0.9369` | `0.2090` | `0.2240` | `0.290 / —` | `0.7125` | `0.7150` | — |
| **`iter16a_s2` (`--kd-hw-scale 0.0`)** | **4k EMA** | `0.9422` (`+0.0024`) | `0.9474` (`+0.0105`) | `0.2406` (`+0.0316`) | `0.2203` (`-0.0037`) | `0.3394 / 0.3127` | `0.7239` (`+0.0114`) | `0.7212` (`+0.0062`) | — |
| **`iter16a_s2` (`--kd-hw-scale 0.0`)** | **8k EMA** | `0.9349` (`-0.0049`) | **`0.9536`** (`+0.0167`) | `0.2410` (`+0.0320`) | `0.2212` (`-0.0028`) | `0.3260 / —` | `0.7190` (`+0.0065`) | **`0.7257`** (`+0.0107`) | `0.9333 / 0.9556` |
| **`iter16a_kdhw` (`--kd-hw-scale 0.5`)** | **4k EMA** | **`0.9530`** (`+0.0132`) | `0.9423` (`+0.0054`) | `0.2301` (`-0.0105` vs s2) | `0.2066` (`-0.0137` vs s2) | — | **`0.7281`** | `0.7134` | — |

*(Deltas in parentheses are vs Iter 15 64k EMA baseline, except `iter16a_kdhw` HW deltas which are vs `iter16a_s2` 4k EMA.)*

### 2. `OMR-NorthStar v0.2` (117 Pages, 100% Rust `assembly-serialize.exe`, `py_fallback=0`)

| Model / Arm | Step | NS | TierW | CDR | ALS | RWP | HWM | S_note | S_struct | S_expr | S_play | med wFPP | mean NTSR | NMHR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iter 14 `v2a` (ref) | 16k | **`35.75`** | — | — | — | — | **`24.46`** | — | — | — | — | — | — | `0.0%` |
| Iter 15 `pro200m` | 64k EMA | `31.35` | `32.41` | `84.8` | `82.1` | `85.3` | `21.46` | `0.771` | — | — | — | `63.5` | `0.61` | `0.0%` |
| **`iter16a_s2`** | **4k EMA** | **`32.29`** (`+0.94`) | **`57.11`** | **`87.87`** | **`86.64`** | **`88.06`** | `21.60` | **`0.7964`** | **`0.8789`** | `0.5838` | `0.7679` | `67.5` | — | `0.0%` |
| **`iter16a_s2`** | **8k EMA** | `32.23` (`+0.88`) | `56.69` | `85.08` | `84.98` | `87.69` | **`22.30`** (`+0.84`) | `0.7849` | `0.8730` | **`0.5891`** | **`0.7697`** | **`50.5`** | `0.5579` | `0.0%` |

*(8k NorthStar was scored with rebuilt `assembly-serialize.exe` `3bc7c90`; `n_pages=117`, `rust=113`, `neg_gate=4` PASS, `py_fallback=0`, `errors=0`, `no_eos=1`, `truncated=1`, `rest_bar_excess=516`.)*

---

## Scrutiny & Anomaly Check

1. **Coverage & Harness Integrity (PASS):** All `45/45` `suite31_hw` pieces (clean + photo) and `117/117` NorthStar v0.2 pages scored cleanly (`py_fallback=0`, `errors=0`, `neg_gate=4` PASS `NMHR=0.0%`). Zero silent fallbacks or NaNs.
2. **8k STOP Gate Trip (`STOP.flag` written):** `printed_clean.decode_ok_rate = 0.9677` (`30/31 < 0.99` threshold) tripped the 8k STOP gate (all other 8k gates passed: `printed_clean.note_f1 = 0.9349 >= 0.92`, `hw_clean.note_f1 = 0.2410 >= 0.20`, `hw_clean.tok_lcs = 0.3260 >= 0.30`, `hw_clean.note_hr_ratio = 0.7901 ∈ [0.70, 1.30]`).
   - The single `printed_clean` failure was `aloha-oe` (`truncated=True, no_eos=True, note_f1=0.2323`), alongside HW early-EOS `short_output=True` truncations on `hw-mozart-k421` (clean & photo), `hw-debussy-lindaraja` (clean), and `hw-schubert-d810` (photo).
3. **Smoking-Gun Bug Identified (`bar-rest` 2× upweighting):** `learn-from-suite31` (`D:\tmp\learn16a_4k\`) + `learn-from-northstar` (`D:\tmp\learn16a_4k_ns\`) caught that `--struct-token-loss-weight 2.0` accidentally upweighted `bar-rest` 2× in both `uni_omr.py` and `train_uni_v2.py` while omitting `<staff>` and `voice-*`. This directly inflated rest-bar emissions (`rest_bar_excess = 516` at 8k NorthStar) and tripled HWM `hallucination_loop` catastrophic failures (`2 → 6`).
4. **Domain / Arm Asymmetry (`iter16a_kdhw` A/B verdict):** Setting `--kd-hw-scale 0.5` boosted `printed_clean` to a new record (`0.9530`) but dragged HW backward by `-1.05 pp` clean (`0.2301`) and `-1.37 pp` photo (`0.2066`) vs `iter16a_s2`. Teacher anchoring on HW is harmful; **keep `--kd-hw-scale 0.0`** for Iter 16b (retaining KD on printed only).
5. **Plateau Between 4k and 8k:** While `iter16a_s2` jumped `+0.0316` HW clean and `+0.94` NS over Iter 15 64k in the first 4k steps and set new records at 8k (`PR photo 0.9536`, `All-45 photo 0.7257`, `median_wFPP 50.5`, `HWM 22.30`), HW `suite31_hw` stalled from 4k to 8k (`0.2406 → 0.2410` clean, `0.2203 → 0.2212` photo) under the `bar-rest` bug and pre-v0.9.1 HW sim distribution. Halting at 8k saved ~75 Colab CU.

---

## Forensic Learnings & Fixes Landed Before Iter 16b

- **Model / Loss (`76f5023`, `70 passed`):** Removed `bar-rest` from `--struct-token-loss-weight 2.0` and added `<staff>` + `voice-*` anchors in both `uni_omr.py` & `train_uni_v2.py`.
- **Decode Guards & Dewarp (`76f5023`):** Fixed `--suppress-early-eos` (`eos_min_tokens_per_sys=180`), upgraded `--all-rest-gate` (`consecutive_rest_bars`), and added `oemer_dewarp` `max_dy > 40px` guard.
- **Export / Bucket B (`mscz-rs` `3bc7c90`, `195 passed`):** Fixed cutaway `7→3` staff alignment (`aloha-oe` `47.21 → 91.17`, eliminating the sole printed CFR) and mid-piece multi-staff clef overwrite (`joplin` context drift `90.6% → 0.0%`).
- **Inference / Bucket C (`439debb`, `22 passed`):** Fixed `eval_uni_northstar_infer.py` empty-beKern NC abstention (`gate_status: INCONCLUSIVE → PASS`).
- **HW Data Scale (`hw-score-sim` v0.9 + v0.9.1: `5064b99`, `d203486`, `dfa2d5b`):** Rendered and merged **`+4,599` verified realistic HW pages** (`2,798` v0.9 + `1,200` v0.9.1 4-staff landscape `openscore_sq` `83.5% clef-C-3` `sp_1024 p50=5.53px` + `601` v0.9.1 dense faint-sepia archival, `0` OOV, `0` eval overlap across 260 GT files) into `D:\tmp\uni_fullpage_iter16b_ready.jsonl` (`59,715` rows).
- **Training Perf & Safety Wave:** Perf optimizations (`8c94e4f`, `8f6dbf7`, `7148a51`, `f618a35`) + `gpu_guard` fix (`bf21d55`).

---

## Follow-Up Action / Successor Experiment

- **Verdict:** **`ITERATE`**
- **Successor Experiment:** [`experiments/2026-12-01T00-20-iter16b-v091-structfix-24k/`](../2026-12-01T00-20-iter16b-v091-structfix-24k/PLAN.md) (`iter16b_s2`)
  - Warm-starts from `checkpoints/iter16a_s2/milestones/step_008000_ema.pt` via `H100 > A100 > Local` with `--kd-hw-scale 0.0`, fixed `--struct-token-loss-weight 2.0`, `--cass-start-frac 0.05`, `--canonicalize-strips`, `--use-sys-count-aux`, `--max-seq-len 4096`, and `D:\tmp\uni_fullpage_iter16b_ready.jsonl` (`59,715` rows, `v5_iter16b_24k`).
