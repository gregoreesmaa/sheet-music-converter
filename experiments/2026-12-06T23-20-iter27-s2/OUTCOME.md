# OUTCOME — `2026-12-06T23-20-iter27-s2` (`iter27_s2`)

- **Verdict:** **`PROMOTE` — NEW ALL-TIME CHAMPION (`NS v0.3 = 59.88 / 100.00`, `24/24 NC PASS`, `90/90 = 100.0% DecOK` on `suite31_hw`!)**
- **Headline Breakthrough:** Pure SFT `iter27_s2 step_006000_ema.pt` smashed the previous SFT record (`iter26b_s2 6k`, `NS 55.17`) by **`+4.71 NS`** AND beat our previous #1 RLVR champion (`EXP-L5c 400`, `NS 58.29`) by **`+1.59 NS`** — auto-promoted to live WebUI default!
- **Completed:** `2026-12-07` (`07:36` local)
- **Platform:** Google Colab Slot 1 A100-40G (`exp-v3-01-slot1`, `c0188b0`, `6,000` steps on `44,592` strict rows, warm-started from `iter26b_s2 step_004000_ema.pt`, `-PureCEKeepSysStruct` + **`--state-token-loss-weight 2.5`** + `97a5d0f` real-HW photo/pencil augs).
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24 NC`, `2` trunc, `0` py-fallback)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`) & `suite31_hw` (`90p`)

| Metric | `iter26b_s2 6k` (Prev SFT Best) | `EXP-L5c 400` (Prev #1 Champ) | **`iter27_s2 6k` EMA (NEW #1 CHAMP!)** | Delta vs Prev SFT / Prev #1 |
|---|---|---|---|---|
| **NorthStar v0.3 Composite `NS`** | `55.17` | `58.29` | **`59.88`** | **`+4.71` / `+1.59`** |
| **`CFR_max`** | `25.00%` | `16.46%` | **`15.79%` (ALL-TIME LOW!)** | **`-9.21 pp` / `-0.67 pp`** |
| **`M_geom`** | — | `70.27` | **`71.19`** | **`+0.92`** |
| **`Tier-W`** | — | — | **`65.26`** | — |
| **`HWM` Q / CFR** | `43.13` / `25.0%` | `43.26` / `15.0%` | **`46.46` (ALL-TIME RECORD!) / `15.00%`** | **`+3.33` / `+3.20`** |
| **`ALS` Q / CFR** | — | — | **`90.09` / `0.00% CFR!!`** | — |
| **`RWP` Q / CFR (`delta_photo`)** | — | — | **`78.56` / `13.92%` (`+0.43` FIRST POSITIVE!)** | — |
| **`CDR` Q / CFR** | — | — | **`78.13` / `15.79%`** | — |
| **`s_expr_text`** | — | — | **`0.3458` (ALL-TIME RECORD!)** | — |
| **`P90` / `P99` Latency** | — | — | **`573.70` / `1796.74`** | — |
| **`24/24 NC` / `trunc` / `py_fallback`** | `24/24` / `0` / `0` | `24/24` / `0` / `0` | **`24/24` / `2` / `0`** | PASS |
| **`suite31_hw` `DecOK`** | — | — | **`90/90 = 100.0%!!`** | — |
| **`suite31_hw` `HW11_valid` (clean / photo)** | — | — | **`0.5792` (ALL-TIME RECORD!) / `0.4937`** | — |
| **`suite31_hw` `HW14` (clean / photo)** | — | — | **`0.4743 / 0.4062`** | — |
| **`suite31_hw` `PR` (clean / photo)** | — | — | **`0.9428 / 0.9410`** | — |

---

## 2. Key Causal Drivers of the `+4.71 NS` SFT Jump

1. **`iter27_delta_shard_00.tar` (`44,592` strict rows, `0` leaks, `real_hw_era_gates_pass = True`):** Added fresh `19c–21c` era-balanced real/synth handwritten & engraved coverage without any `nh-slash` or eval leakage.
2. **`--state-token-loss-weight 2.5` + `-PureCEKeepSysStruct` (`SysYHead 0.25` + `struct=3.0`):** Sharpened clef/key/time state transitions and cut `CFR_max` to an all-time low of **`15.79%`** (`0.00%` CFR on `ALS`, `15.00%` CFR on `HWM`, **`90/90 = 100.0% DecOK`** on `suite31_hw`!).
3. **`97a5d0f` real-HW photo/pencil augmentations:** Flipped `RWP` **`delta_photo = +0.43`** (first positive ever!) and lifted `HWM Q` to an all-time record **`46.46`** and `HW11_valid_clean` to **`0.5792`**.

---

## 3. Artifacts & Provenance

- **HF Archived Checkpoints:**
  - `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (**LIVE WEBUI CHAMPION!**)
  - `checkpoints/iter27_s2/milestones/step_004000_ema.pt`
  - Redundant `latest/` & `step_002000_ema.pt` already pruned on HF.
- **Local Checkpoints:** `D:\tmp\iter27-milestones\step_006000_ema.pt` (`757.53 MB`)
- **Eval Reports:**
  - NorthStar v0.3: `D:\tmp\northstar-eval-runs-v0.3\iter27_s2_6k_ema\report.json`
  - Suite31 HW: `D:\tmp\uni-omr-suite31-ood\iter27_s2_6k_ema\report.json`

---

## 4. Verdict-Driven Next Action

- **`PROMOTE`** to live WebUI default (in progress by Agent 2) AND immediately stack **`EXP-L6c`** (`RLVR-Next` + `5f5ba4d` + `--mvsc-zoomed-anchor` on `iter27_s2 step_006000_ema.pt`, ALREADY LIVE on Colab Slot 1 A100 at `step 41+/400`!) to push into **`62–65+ NS`**!
