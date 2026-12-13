> [!IMPORTANT]
> **[STATUS: SUPERSEDED BY 2026-12-13 PM HANDOFF]** — Retained solely as an immutable historical record. Do **not** execute tasks or use thresholds from this file. For the active project charter, architecture specification, and task-by-task plan, start from [`goal.md`](goal.md), [`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md), and [`docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md).

# 48-Hour Master Execution Plan — `PLAN_48H.md`

> **Synthesized from:** 25-Agent Speed (`Speed-01..12`) & 48-Hour Strategic Planning (`Plan-01..13`) Sweep (2026-12-02)
> **Targets:** [goal.md](goal.md) | **Plan of Record:** [todo.md](todo.md) | **Measured State:** [progress.md](progress.md) | **Data Standard:** [VARIANCE.md](VARIANCE.md)

---

## 1. 48-Hour Goal-Gap Math, Realism & Kill Criteria (`Plan-13`)

### 1.1 Honest Ceiling Math (`HW14` vs `HW11_valid`)
- **Frozen `HW14` Ceiling = `0.805`:** Forensic audits confirmed that `3/14` D-B pairs in `suite31_hw` (`morgengruss`, `herbstlied`, `im-herbste`) are title-collision GT mismatches (`11/14 = 0.7857` valid + `~0.019` residual noise floor ⇒ `0.805` hard ceiling). Reaching `>= 0.85` on frozen `HW14` is mathematically impossible without a v2 clean-GT split.
- **Binding Dual Ruler:** Always report **both** frozen `HW14` (continuity) and **`HW11_valid`** (honest progress on the 11 valid real-HW manuscripts), alongside **NorthStar v0.2 `NS_nc`** (NC-penalized score) and **`HWM` / `CFR_HWM`**.

### 1.2 Baseline vs. 48-Hour Realistic Target Band

| Metric | Current Best Measured (2026-12-02) | 48h Realistic Target | Long-Term `/goal` |
| :--- | :--- | :--- | :--- |
| **`HW11_valid` (clean / photo)** | `0.4285` (`EXP-HW-01 8k`) / `0.3706` (`EXP-HW-01 2k`) | **`0.50–0.58` / `0.46–0.54`** | `>= 0.85` / `>= 0.85` |
| **`HW14` frozen (clean / photo)** | `0.3556` / `0.3102` | `0.41–0.47` / `0.38–0.44` (cap `0.805`) | — |
| **NorthStar v0.2 `NS_nc`** | `44.66` (`EXP-HW-01 2k`, `4/4 NC`) / `44.36` (`iter18 4k`, `3/4 NC`) | **`56–64`** (`4/4 NC PASS`) | `>= 80.0` |
| **NorthStar `HWM`** | `31.31` (`iter18 4k`) / `31.18` (`EXP-HW-01 2k`) | **`40–46`** | `>= 80.0` |
| **`CFR_HWM`** | `40.0%` (`iter18 4k`) / `50.0%` (`EXP-HW-01 2k`) | **`<= 25%`** | `<= 10%` |
| **`S_expr_text` (Layer 3)** | `0.000` (pre-`iter19` `265`-vocab) | **`>= 0.70`** | `>= 0.85` |
| **Printed `suite31_hw` (clean / photo)** | `0.9580` / `0.9580` (`CDR 90.02`, `RWP 90.26`) | `>= 0.955` / `>= 0.952` (`DecOK >= 99%`) | `>= 0.96+` |
| **Negative Controls (`NC`)** | `4/4 PASS` at `2k`; regressed `2/4–3/4` at `>= 4k` | **`4/4 PASS` (`NMHR = 0.0%`) — PERMANENT** | **`4/4 PASS`** |

### 1.3 Concrete Kill Criteria Table (Enforce Autonomously — Zero Sunk-Cost Drift)

| Run / Track | Eval Checkpoint | **CONTINUE / PROMOTE** | **EARLY-STOP / KILL** | Action on Kill |
| :--- | :--- | :--- | :--- | :--- |
| **`iter19_s2`** (Colab S1, `16k`) | `2k / 4k / 6k / 8k` | `2k`: `NS_nc >= 45`, `4/4 NC`, `S_expr_text >= 0.45`; `4k`: `HW11 >= 0.44 / 0.39`, `NS_nc >= 49`, `CFR_HWM <= 38%` | `2k`: `PR < 0.94` or `DecOK < 98%` or `S_expr_text < 0.25`; `>= 4k`: `>= 2` drift signals (see §3.1) or `NS_nc` drops `>= 2.5` vs prior best | Trigger immediate WSD cooldown or stop, archive best `4/4 NC` EMA, free Slot 1 for `iter20_s2` |
| **`EXP-L1`** (Colab S2, RLVR GRPO) | `250 / 500 / 1k` steps | `>= +2.0 pp` `HW11_valid` or `>= +2.5` `HWM` / `-5 pp CFR_HWM` with `4/4 NC PASS` & `PR` drop `<= 0.5 pp` | Reward variance collapses `< 1e-4` for `> 100` steps, KL explodes `> 0.15`, `NMHR > 0%`, or `HW11` gain `< +0.5 pp` at `500` steps | Kill run, apply DAPO zero-var fix immediately, pivot Slot 2 directly to `EXP-L2` |
| **`EXP-L2`** (Colab S2, `747`-vocab RLVR+DAPO) | `300 / 600 / 1.2k` steps | `HWM >= +3.0` or `HW11 >= +2.5 pp`, `S_expr_text >= 0.70`, `4/4 NC PASS`, `PR >= 0.950` | CU remaining `< 300`, `NMHR > 0%` after `300` steps, `S_expr_text` drops `> 5 pp`, or flat reward `< +0.01` over `300` steps | Stop cleanly, promote best `4/4 NC` EMA or revert to `iter19_s2` peak EMA |
| **`EXP-INF-03`** (Local 4080S, 5-view MBR) | `suite31_hw` + `HWM` subset | `>= +1.5 pp` `HW11_valid photo` or `-5 pp CFR_HWM` at `<= 2.5×` median latency (confidence-gated) | Gain `< +0.5 pp` on `HW11_valid` or `CFR_HWM` neutral/worse or latency `> 4×` | Drop MBR from default eval; keep only single-pass + `oemer-dewarp` |
| **`EXP-D7..D10`** (Kaggle CPU, `4.5k` ea.) | Pre-merge QA gate | `>= 3,800` valid pages, `0` OOV, `0` eval overlap, `>= 88%` expressive, `VARIANCE.md` pass, `hf/fullpage AUC` trending down | `> 10%` parse/render fail, any OOV/eval leak, or realism AUC regresses `> +0.02` vs prior round | Quarantine batch, fix generator bug in `hw-score-sim`, re-seed next `EXP-D*` |
| **`iter20_s2`** (Colab S1, `16k`) | `2k / 4k / 8k / 12k` | `4k`: `HW11 >= 0.49 / 0.45`, `NS_nc >= 54`, `HWM >= 38`, `CFR_HWM <= 30%`, `4/4 NC PASS` | `4k`: fails to beat `iter19_s2` peak by `>= +1.5 NS_nc` or `>= +1.5 pp HW11`; `>= 6k`: `>= 2` drift signals | Early-stop, run `learn-from-suite31` + `learn-from-northstar` before next training |

---

## 2. 48-Hour Multi-Tier Compute Gantt (`Plan-01`)

All 6 active compute tiers run continuously in parallel with zero idle GPU slots; Modal `$30/mo` stays in hot standby for burst spillover.

| Window | Colab Slot 1 (A100/L4) | Colab Slot 2 (A100/L4, **CU >= 300**) | Local RTX 4080S (`<= 13.8 GB`, `--no-cudnn`) | Kaggle 2× T4 FP16 (**Cap `28h/30h`**) | Kaggle CPU (`0` GPU burn) | Local 7800X3D CPU (64 GB RAM) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T+0h – T+4h** | `iter19_s1` finish (`2k`) → launch **`iter19_s2`** (`v7_hw85_full`, `Speed-05/06`) | Land `Speed-01` GRPO (`5.4–8.6×`) → launch **`EXP-L1`** (`265`→ordering RLVR) | Land `Speed-02` (`2.5–3.2×` eval); **NS-v4** + XML-first GOLD decode batch 1 (`1k` pages) | **Wave 2** (`allcenturies`, `4,096` p) w/ `Speed-03` (`2.3–2.9×`) | **`EXP-D7`** finish (`4.5k` R19) → HF upload | Land `Speed-04` (`40–80×` GOLD DP); HF **Wave A** prune (`-17.42 GiB`); `hw-score-sim` R21–R22 |
| **T+4h – T+10h** | **`iter19_s2`** `2k` & `4k` checkpoints → HF sync | **`EXP-L1`** `500/1k` gate eval → verdict (`PROMOTE/KILL`) | Score `iter19_s2` `2k/4k` (`suite31_hw` + NS v0.2); XML-first GOLD batch 2 (`1.5k` p) | **Wave 3** (`+3.5k` real-HW p) → HF upload | **`EXP-D8`** (`4.5k` R22–R23 `T4` omitted-clef + `20c_21c`) | GOLD DP slice batches 1–2 (`Speed-04`); `mscz-rs` modal-`k` + cross-`<sys>` carry-over; R23–R24 |
| **T+10h – T+16h** | **`iter19_s2`** `6k` & `8k` checkpoints (watch 4-signal drift!) | Launch **`EXP-L2`** (`747`-vocab Layer-3 reward + DAPO zero-var) from `iter19_s2` `4k/6k` EMA | Score `iter19_s2` `6k/8k` + **`EXP-INF-03`** 5-view MBR bench; XML-first GOLD batch 3 (`1k` p) | **Wave 4** (`+3.5k` real-HW p) → HF upload | **`EXP-D9`** (`4.5k` R24–R25 realism + dense piano) + **Phase-2 Verovio `--full`** batch 1 | GOLD DP slice batch 3 + eyeball QA (`500–1,050` GOLD pages verified); **`real_hw_stitched_v3`** build (`10k+` p) |
| **T+16h – T+24h** | **`iter19_s2`** `12k/16k` OR early-stop WSD → close `iter19` (`OUTCOME.md`) | **`EXP-L2`** `600/1.2k` gate eval → verdict & promote best `4/4 NC` EMA | Score `iter19_s2` final + `EXP-L2` milestones; auto-promote WebUI if gate passes | **Wave 5** (`+4.0k` real-HW p) → HF upload | **`EXP-D10`** (`4.5k` R26–R28) + **Phase-2 Verovio `--full`** batch 2 (`25k+` total) | `hw-score-sim` R25–R28 realism bench (`fullpage < 0.72`, `hf < 0.78`); `VARIANCE.md` full audit |
| **T+24h – T+30h** | Mandatory `learn-from-suite31` + `learn-from-northstar` on `iter19` + `EXP-L2` → launch **`iter20_s2`** | Idle / **CU guard `>= 300`** check (or `EXP-L2b` if CU `> 450` & `iter20` ready) | Forensic CPU/GPU ablations + `iter20_s2` pre-launch 20-step perf gate | **Wave 6** (final `+3.9k` real-HW p; **HARD STOP at `28.0h` T4**) | **Phase-2 Verovio `--full`** finish + `photo-degrade` `65/35` parity pack | Assemble **`iter20` unified manifest** (`VARIANCE.md` 100% pass, `0` OOV, `0` leak); HF **Wave B** prune (`-19.46 GiB`) + `super_squash_history` |
| **T+30h – T+42h** | **`iter20_s2`** `2k / 4k / 6k / 8k` milestones | **`EXP-L2-iter20`** (`747`-vocab DAPO RLVR on `iter20_s2` peak EMA — Modal burst if Colab CU `< 300`) | Score `iter20_s2` `2k/4k/6k/8k` (`suite31_hw` + NS v0.2); verify `EXP-INF-03` on `iter20` | **OFF** (`<= 28h` weekly cap preserved; `2h` safety buffer) | Background `EXP-D11` (post-48h pipeline) | Continuous `learn-from-suite31` / `learn-from-northstar` scouts + `T4` error forensics |
| **T+42h – T+48h** | **`iter20_s2`** `12k/16k` or WSD cooldown → final `iter20` EMA | **`EXP-L2-iter20`** final checkpoint → HF sync | Final `48h` benchmark sweep (`suite31_hw` + NS v0.2 + `EXP-INF-03`); WebUI final promotion | **OFF** | Archive `EXP-D11` | Final `OUTCOME.md`, `progress.md`, `todo.md` updates + HF quota audit |

- **Modal Burst Standby (`$30/mo`):** Triggered ONLY if (a) Colab Slot 2 hits the `CU < 300` guard while `EXP-L2` / `EXP-L2-iter20` is queued, or (b) Colab Slot 1 suffers > 45 min preemption during `iter20_s2`.

---

## 3. Model, RLVR, Text & `T4` Structural Gates (`Plan-02`, `03`, `08`, `09`, `10`, `11`)

### 3.1 `iter19_s2` Milestone Gates & 4-Signal `>4k` Drift Fingerprint (`Plan-02`)
`iter19_s2` (`16k` steps, `v7_hw85_full`: `83.5% HW` incl. `6.0%` `real_hw_pseudo` + `14.5% PR` + `2.0% NC`, `no-KD`, `--tok-dropout 0.12`) is gated at every milestone:

| Step | **Continue Gate** | **WebUI Auto-Promote Gate** | **Early-Stop Trigger** |
| :--- | :--- | :--- | :--- |
| **`2k`** | `NS_nc >= 45.0`, `4/4 NC PASS`, `S_expr_text >= 0.45`, `PR >= 0.945` | `NS_nc > 44.66` & `4/4 NC` & `HW11 >= 0.40/0.37` | `PR < 0.940` or `DecOK < 98%` or `S_expr_text < 0.25` |
| **`4k`** | `NS_nc >= 49.0`, `HW11 >= 0.44/0.39`, `CFR_HWM <= 38%`, `4/4 NC` | Strictly beats incumbent `NS_nc` + all §5.2 checks | `NS_nc < 44.0` or `NMHR > 0%` |
| **`6k`** | `NS_nc >= 51.0`, `HW11 >= 0.46/0.41`, `S_expr_text >= 0.65`, `4/4 NC` | Strictly beats `4k` `NS_nc` + `4/4 NC` | **`>= 2` Drift Signals** (below) |
| **`8k`** | `NS_nc >= 53.0`, `HW11 >= 0.48/0.43`, `CFR_HWM <= 32%`, `4/4 NC` | Strictly beats `6k` `NS_nc` + `4/4 NC` | **`>= 2` Drift Signals** or `NS_nc` flat `< +0.5` vs `4k` |
| **`12k / 16k`** | Monotonic `NS_nc` / `HWM` gain with `4/4 NC PASS` | Strictly beats `8k` `NS_nc` + `4/4 NC` | Any `>= 2` Drift Signals → stop & keep peak EMA |

**4-Signal `>4k` Drift Fingerprint** (empirically observed in `iter17a 8k`, `iter18 6.32k`, and `EXP-HW-01 8k`):
1. **NC Hallucination Re-emergence:** Any FP (`> 0`) on `neg-blank-staff-01` or any of the 4 negative controls (`NMHR > 0%`).
2. **`CFR_HWM` Reversal:** `CFR_HWM` rises `>= +5.0 pp` above the run's best prior milestone.
3. **Photo-Clean Divergence:** `HW11_valid photo` drops `>= 1.5 pp` while `HW11_valid clean` or `PR` still inches upward (synthetic overfitting / photo-robustness erosion).
4. **Structural / Runaway Regression:** `rest_bar_hyp_unreferenced` rises `>= +15%`, `DecOK < 99%`, or single-piece `PR` collapse (`PR_clean` drops `>= 1.5 pp`, e.g. `aloha-oe`).
- **Rule:** Firing `>= 2` signals at `6k` or `8k` triggers immediate WSD cooldown / early stop — never burn CU past a verified drift inflection.

### 3.2 RLVR Progression: `EXP-L1` → `EXP-L2` (`Plan-03`)
- **`EXP-L1` (Ordering Proof-of-Concept):** Sequence-level verifiable-reward GRPO (`TokLCS + BarNoteF1 + sys_completeness - RBE - staff_drop`) on `Speed-01` (`5.4–8.6×` throughput). Proves RLVR lifts HW ordering without hurting `PR` or `NC`.
- **`EXP-L2` (`747`-Vocab Layer-3 + DAPO Zero-Variance Fix):**
  - Upgrades reward to full `747`-vocab `bekern-full` (`<part_name>` + mid-bar `<transpose>` landed in `mscz-rs@c980f2a` & `bekern_full.py@c9cbe4d`) adding **Layer-3 text span F1** (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`) + explicit **NC empty-page reward** (`+1.0` for empty output on `neg_control`, `-2.0` hard penalty for any FP token).
  - **DAPO Zero-Variance Fix:** Filter/resample zero-variance rollout groups (where all `G` rollouts receive identical reward ⇒ zero gradient), asymmetric clip-higher (`eps_high = 0.28 > eps_low = 0.20`), and token-level policy gradient normalization so long multi-system HW pages don't get under-weighted.

### 3.3 Layer-3 Text (`S_expr_text`: `0.000 → >= 0.70`) & Phase-2 `--full` Re-Render (`Plan-08`, `Plan-09`)
- **Stage 1 (`iter19_s1`)** warms up the new `265 → 746` embeddings + `text_mode_gate` on `rerender_full_v1` (`6,385` pages) + `EXP-D6` (`4,106` pages, `2,873` Layer-3 pages / `16,687` spans).
- **Phase-2 `--full` Re-Render (Kaggle CPU):** Expand native `bekern --full` multi-engraver renders (Verovio + MuseScore + OSMD) from **`6.4k → 25k+` pages** with verified `<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>` spans, `65/35` photo/clean, `0` OOV, and `0` Layer-3 poisoning, feeding `iter20_s2`.
- **Target:** `S_expr_text >= 0.50` by `iter19_s2 4k`, **`>= 0.70` by `iter19_s2` final / `EXP-L2`**, and `>= 0.75` on `iter20_s2`.

### 3.4 `T4` Omitted-Clef 4-Prong Attack (`Plan-10`)
All `5/5` valid string-quartet autographs in `suite31_hw` omit clefs/key signatures on systems `2..N`, causing massive pitch-shift `CFR` on `HWM`. We attack this from 4 independent angles simultaneously:
1. **`mscz-rs` Modal-`k` Key/Clef Propagation:** Deterministic modal key-signature (`k`) & clef resolution across systems in `bekern2musicxml` so a single misread system-2 header cannot poison downstream measures.
2. **Cross-`<sys>` State Carry-Over:** Explicitly carry forward active per-staff `(clef, key, time)` across `<sys>` breaks when omitted by the manuscript/decoder, only overriding on explicit mid-piece changes.
3. **Training Data Parity (`hw-score-sim` R21–R28 + `VARIANCE.md` v3):** Enforce **`T4_quartet_satb` (4-staff) = `18–24%`** (and `T3_keyboard` 2-staff = `26–32%`) training share with realistic system `2..N` clef/key omission on 4-staff chamber/SQ/SATB pages.
4. **`EXP-INF-03` Confidence-Gated 5-View MBR (`fsa_logprob_mbr_struct`):** Run multi-contrast × multi-scale structural MBR reranking ONLY on low-confidence / high-`CFR` HW pages to rescue borderline clef/staff-count hypotheses without slowing clean printed pages.

### 3.5 Permanent `4/4 NC PASS` Gate (`Plan-11`)
- **Non-negotiable invariant:** Every checkpoint candidate (SFT, RLVR, MBR, WebUI, or `iter20` warm-start) MUST pass **`4/4` non-vacuous Negative Controls (`NMHR = 0.0%`, `0` FP tokens across all 4 blank/non-music pages)**.
- Enforced structurally in training (`neg_control >= 2.0%` in `v7_hw85_full` + RLVR NC penalty in `EXP-L2`) and in automated eval/promotion hooks (`iter_gates.py`).

---

## 4. Data, GOLD & `VARIANCE.md` Blitz (`Plan-04`, `05`, `06`, `07`)

### 4.1 XML-First Real-HW GOLD Decode Blitz (`Plan-04`)
- **Target Corpus:** Prioritize the **`2,500–3,500` XML-backed archival pages** (real historical manuscripts with matched digital MusicXML scores) using Local RTX 4080S decode + Local 7800X3D **`Speed-04` (`40–80×` GOLD DP slicer)**.
- **Strict Promotion Gate (`.agents/skills/hw-gold-harvest/SKILL.md`):** Visual canvas/staff-count gate → forced single-page `[m_start, m_end)` & `<sys>` alignment/slicing → eyeball QA (never merge unsliced multi-page matches).
- **48h Yield Target:** **`500–1,050` verified GOLD single-page alignments** ⇒ **`1,430–3,000` training rows** at `65/35` photo/clean parity, native `bekern --full`, `0` eval overlap.

### 4.2 Real-HW Pseudo Waves 4–6 & `real_hw_stitched_v3` (`Plan-05`)
- **Kaggle 2× T4 FP16 Waves 2–6 (`28h/30h` cap, `Speed-03` `2.3–2.9×`):** Decode **`+11,404` real-HW archival pages** across Waves 4–6 (building on Wave 1's `161` verified GOLD pages and Wave 2's `4,096` All-Centuries pool). High-confidence pages (`mtp_acc >= 0.94`, structural/bar-conservation clean) promote into `real_hw_pseudo` (`6% → 10–12%` weight in `iter20`).
- **`real_hw_stitched_v3` (`10k+` pages, Local 7800X3D CPU):** Synthesize `10,000+` multi-system stitched full pages from verified real-HW strips + GOLD systems with diverse margins, 1–8 staff counts, and 18c–21c archival backgrounds.

### 4.3 `VARIANCE.md` Gap Closure (Mandatory Pre-`iter20` Gate, `Plan-06`)
Before `iter20_s2` launches (`T+24h–30h`), the unified manifest MUST pass every [`VARIANCE.md`](VARIANCE.md) gate:
- **Composer Cap:** **`bach <= 15%`** of total rows (eliminate Baroque/chorale over-representation).
- **Modern Era Floor:** Real HW **`<=18c <= 45%`**, **`19c >= 20%`**, **`20c–21c >= 35%`** (combined **`19c–21c >= 55%`**, `era=unknown <= 5%`); Synth HW **`50–65%` 20c–21c modern presets** (`VARIANCE.md` §3.1).
- **Hard Layout Quota (`VARIANCE.md` v3):** **`T3_keyboard` (2-staff dense piano/organ/harp) = `26–32%`** and **`T4_quartet_satb` (4-staff chamber/SQ/SATB with system `2..N` omitted clefs/keys) = `18–24%`**.
- **Domain & Anti-Collapse Gates:** **`65/35` photo/clean** parity, 4 DPI buckets, `variance_ratio ∈ [0.85, 1.25]`, `within_page_std_ratio >= 0.85`, commercial allowlist (`0` NC/Gallica/OpenEWLD-EU leaks), `0` OOV, `0` eval overlap.

### 4.4 `hw-score-sim` R21–R28 Realism Sprint (`Plan-07`)
- **Realism Classifier Targets:** Drive Tier-1/Tier-2 realism discriminators to **`fullpage AUC < 0.72`** and **`hf (high-frequency) AUC < 0.78`** across `EXP-D8`, `EXP-D9`, and `EXP-D10` (`+13,500` fresh native `bekern --full` pages on Kaggle CPU).
- **Focus Rounds (R21–R28):** Ink-flow/nib micro-texture, archival paper fiber/bleed/foxing matching 19c–21c manuscripts, non-uniform staff-spacing/wobble, system `2..N` omitted clefs/keys (`T4`), dense piano polyphony, and full Layer-3 text visual-to-XML parity.

---

## 5. Infra, HF Quota, WebUI & Speed Multipliers (`Plan-12` + `Speed-01..12`)

### 5.1 Hugging Face Quota Hygiene & Local Disk Guardrails (`Plan-12`)
- **HF Free-Tier Headroom (`100 GB` cap, current HEAD `67.41 GiB`):**
  - **Wave A Pruning (`-17.42 GiB`, `T+0h–4h`):** Delete superseded non-peak intermediate checkpoints (`iter14/15/16a/16b/17a` intermediate steps + obsolete Wave-20 scratch artifacts) after verifying peak EMA archival.
  - **Wave B Pruning (`-19.46 GiB`, `T+24h–30h`):** Delete superseded pre-`v0.10` / legacy non-`bekern-full` dataset shards once unified `iter20` shards are byte-verified.
  - **`super_squash_history` Cadence:** Run `HfApi.super_squash_history()` immediately after Wave A, after Wave B, and whenever total HF repo storage crosses `75 GiB` so LFS commit history never exhausts quota.
- **Local Disk Guardrails:**
  - **`C:` `>= 10 GB` free (HARD FLOOR):** Zero HF caches, temp renders, or checkpoint staging on `C:`. All caches/staging stay on `D:\tmp` (`427 GB` free).
  - **Windows RTX 4080S:** Always `--no-cudnn`, NCHW (no `--channels-last`), `VRAM <= 13.8 GB`, unbuffered `python -u`.

### 5.2 WebUI Auto-Promotion Gate (`Plan-12`)
Automatically promote a checkpoint to WebUI ONLY when **all 6 gates** pass simultaneously:
1. **`4/4 NC PASS`** (`NMHR == 0.0%`, non-vacuous parseable output).
2. **`NS_nc`** strictly exceeds current WebUI incumbent.
3. **`PR clean >= 0.945`** and **`PR photo >= 0.945`** with **`DecOK >= 99.0%`**.
4. **`HW11_valid`** non-regressing (`>= incumbent - 0.5 pp`) on both clean & photo.
5. **Zero truncation / zero runaway** (`trunc == 0`, `no_eos == 0`).
6. **ONNX / WASM Parity:** `TestBekernFullAnisoExport` + `mscz_wasm` `<schema:full>` lenient fallback pass on CPU.

### 5.3 Immediate Speed Multipliers (`Speed-01..12`)

| ID | Target Subsystem | Optimization Summary | Measured / Projected Gain | Status |
| :--- | :--- | :--- | :--- | :--- |
| **`Speed-01`** | RLVR GRPO (`EXP-L1 / L2`) | Batched KV-cached rollout generation + shared encoder forward across `G` rollouts + fused logprob/advantage pass | **`5.4–8.6×` GRPO step speed** | Landing now |
| **`Speed-02`** | Local 4080S Eval (`suite31_hw` + NS) | Dynamic batching + width-bucketing + async Rust `bekern2musicxml` worker pool + persistent encoder/KV buffers | **`2.5–3.2×` faster local eval** | Landing now |
| **`Speed-03`** | Kaggle 2× T4 FP16 Decode (Waves 2–6) | Dual-GPU `T4×2` data-parallel sharding + FP16 batched KV decode + pre-fetched image decode pipeline | **`2.3–2.9×` Kaggle T4 throughput** | Landing now |
| **`Speed-04`** | GOLD DP Slicer (7800X3D CPU) | Vectorized NumPy/Numba DP alignment + multiprocessing shard pool + pre-indexed Verovio/XML bar caches | **`40–80×` GOLD DP slicing** | Landing now |
| **`Speed-05`** | SFT Decoder / CE (`iter19 / iter20`) | Fused chunked cross-entropy + active-vocab/Layer-3 mask fusion + `torch.compile` safe decoder blocks | **`15–22%` SFT step speedup** | Landing now |
| **`Speed-06`** | Colab Cold-Start Staging | Pre-baked wheelhouse + parallel HF tar streaming (`hf_transfer`) + local NVMe scratch unpack | **`13–20 min` saved / session** | Landing now |
| **`Speed-07`** | DataLoader & Manifest I/O | Pre-tokenized mmap/index sidecars + zero-copy shard reader + no Windows `pin_memory` lock contention | Eliminates data-wait (`<= 5%`) | Landing now |
| **`Speed-08`** | `photo-degrade` GPU Batching | Shared `GpuContext` + fused `chain_full+affine` batch CLI for `65/35` photo parity packs | `~0.18 s/page` (`~5.5×` vs CPU) | Active |
| **`Speed-09`** | `hw-score-sim` CPU Generation | Process-pool worker recycling + cached glyph/paper textures + parallel `mscz-rs` `--full` conversion | `1.8–2.4×` Kaggle CPU `EXP-D*` | Landing now |
| **`Speed-10`** | Verovio `--full` Re-Render | Multi-process Verovio SVG→PNG + batched Rust `bekern --full` extraction (`0` MuseScore lock contention) | `3–4×` Phase-2 re-render speed | Landing now |
| **`Speed-11`** | `EXP-INF-03` MBR Reranking | Confidence-gated trigger (skip high-confidence pages) + shared multi-view batch encode | `~3×` lower MBR average cost | Landing now |
| **`Speed-12`** | Milestone Watch & HF Sync | Async background upload + delta-only EMA sync + automated `iter_gates.py` kill/promote hook | Zero GPU stall during checkpointing | Active |
