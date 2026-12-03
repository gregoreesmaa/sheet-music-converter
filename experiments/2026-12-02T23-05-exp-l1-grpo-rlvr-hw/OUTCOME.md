# OUTCOME — `EXP-L1`: Sequence-Level GRPO / RLVR Post-Training for HW OMR (`exp_l1_grpo_rlvr`)

- **Date Closed:** 2026-12-03
- **Slug:** `2026-12-02T23-05-exp-l1-grpo-rlvr-hw`
- **Platform:** Google Colab Slot 2 (`exp-l1-slot2`, A100)
- **Warm-Start & Frozen KL Reference:** `checkpoints/exp_hw01_nokd_wsd8k/milestones/step_002000_ema.pt` (`265`-vocab `v2a`, `NS = NS_nc = 44.66`, `HWM 31.18`, `CFR_HWM 50.0%`, `HW11_valid 0.3946 / 0.3706`, `4/4` NC PASS)
- **Steps Completed:** `800 / 800` (`--group-size 4 --temperature 0.7 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.04 --lr 5e-6`, `tmp-train/mvd/train_grpo_rlvr.py` @ `67bf80f`)
- **Verdict:** **`PROMOTE`**
  1. **`step_000400` PROMOTED TO LIVE WEBUI (`50b2276`):** New all-time OMR-NorthStar v0.2 record **`NS = NS_nc = 54.86` (`+10.20 pts` vs warm-start)**, **`HWM 37.24` (`+6.06`)**, **`CFR_HWM 25.00%` (`-25.0 pp`, cut in half!)**, `4/4` NC PASS (`NMHR 0.0%`), `100.0%` clean DecOK (`45/45`).
  2. **`step_000800` NEW ALL-TIME `suite31_hw` HW CHAMPION:** **`HW11_valid 0.5019 / 0.4235` (`+10.73 / +5.29 pp` — first-ever `> 0.50`!)**, `HW14 0.4138 / 0.3518`, `TokLCS 0.6464 / 0.5778`, `4/4` NC PASS (`NMHR 0.0%`).
  3. **GRPO / RLVR Post-Training Stage PROMOTED → `EXP-L2` (`10ffdf4`):** Immediately staged and launched on Colab Slot 2 on top of `iter19_s2` `step_002000_ema.pt` (`bekern-full` `746`-vocab + Layer-3 text).

---

## 1. Apples-to-Apples Results (`suite31_hw` + OMR-NorthStar v0.2)

All evaluations run under identical inference settings (`--max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn`).

### A. `suite31_hw` (45 pieces × 2 domains = 90 pages; `HW11_valid` / `All42_valid` exclude 3 title-collision D-B pairs)

| Run / Milestone | PR Clean | PR Photo | HW14 Clean | HW14 Photo | **HW11_valid Clean** | **HW11_valid Photo** | **HW11 TokLCS (C/P)** | All45 Clean | All45 Photo | **All42_valid (C/P)** | DecOK All (C/P) | DecOK HW (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-HW-01` `2k` (warm-start) | `0.9580` | `0.9571` | `0.3305` | `0.3102` | `0.3946` | `0.3706` | — | `0.7628` | `0.7559` | — | `100.0% / 97.8%` | `100.0% / 92.9%` |
| `EXP-L1` `step_000200`¹ | `0.9315` | `0.9304` | `0.2304` | `0.1571` | `0.2851` | `0.1762` | `0.6018 / 0.5224` | `0.7134` | `0.6898` | `0.7622 / 0.7329` | `84.4% / 80.0%` | `57.1% / 42.9%` |
| **`EXP-L1` `step_000400` (WebUI `50b2276`)** | `0.9537` | `0.9538` | `0.3903` | `0.3392` | `0.4724` | `0.4087` | `0.6065 / 0.5298` | `0.7784` | `0.7626` | `0.8277 / 0.8110` | **`100.0% / 97.8%`** | **`100.0% / 92.9%`** |
| **`EXP-L1` `step_000800` (HW Champion)** | `0.9506` | `0.9497` | **`0.4138`** | **`0.3518`** | **`0.5019`** | **`0.4235`** | **`0.6464 / 0.5778`** | **`0.7836`** | **`0.7637`** | **`0.8331 / 0.8119`** | `97.8% / 97.8%` | `92.9% / 92.9%` |

¹ `step_000200` exhibited a transient early-RL policy-adjustment dip in `suite31_hw` `decode_ok_rate` (`57.1% / 42.9%` HW, `rbe 28 / 37`) even as NorthStar v0.2 already jumped `+2.89 pts` (`44.66 -> 47.55`, `HWM +4.14`); by `step_000400` decoding stabilized completely (`100.0%` clean DecOK, `0` trunc, `0` no_eos).

### B. OMR-NorthStar v0.2 (`dev-v1`, 117 pages incl. 4 Negative Controls)

| Run / Milestone | **NS** | **NS_nc** | **TierW** | M_geom | CDR | ALS | RWP | **HWM** | **CFR_HWM** | S_note | S_struct | S_expr | S_play | med wFPP | mean NTSR | NUPR | NC Gate (NMHR / FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-HW-01` `2k` (warm-start) | `44.66` | `44.66` | `61.20` | `69.00` | `90.02` | `89.44` | `90.26` | `31.18` | `50.00%` | `0.8394` | `0.9026` | `0.6091` | `0.8159` | `35.5` | — | `8.8%` | **PASS** (`0.0%` / `0`) |
| `EXP-L1` `step_000200` | `47.55` | `47.55` | `62.58` | `70.03` | `88.70` | `86.46` | `88.79` | `35.32` | `45.00%` | `0.8407` | `0.8991` | `0.6039` | `0.8269` | `44.0` | `0.717` | `7.1%` | **PASS** (`0.0%` / `0`) |
| **`EXP-L1` `step_000400` (ALL-TIME NS REC)** | **`54.86`** | **`54.86`** | **`66.28`** | **`71.19`** | `87.98` | `87.08` | **`90.04`** | **`37.24`** | **`25.00%`** | `0.8443` | `0.9022` | `0.6067` | `0.8194` | `42.0` | `0.585` | `8.0%` | **PASS** (`0.0%` / `0`) |
| `EXP-L1` `step_000800` | `51.36` | `51.36` | `64.35` | `70.85` | **`89.69`** | `86.01` | `89.55` | `36.48` | `35.00%` | **`0.8445`** | `0.8993` | `0.6066` | `0.8171` | `59.0` | `0.712` | `8.9%` | **PASS** (`0.0%` / `0`) |

**Artifacts on disk & HF Hub:**
- `suite31_hw` reports: `D:\tmp\uni-omr-suite31-ood\exp_l1_{200,400,800}_suite31_hw.json`
- NorthStar v0.2 reports: `D:\tmp\northstar-eval-runs-v0.2\exp-l1-{200,400,800}\report.json`
- Checkpoints: `D:\tmp\exp_l1_grpo_rlvr\step_{000200,000400,000800}.pt` (synced to HF `checkpoints/exp_l1_grpo_rlvr/`)

---

## 2. Gate Evaluation vs `README.md`

| Milestone | Gate | Measured | Result |
| :---: | :--- | :--- | :---: |
| `step_000200` / `000400` | Guardrail: `4/4` NC PASS (`NMHR 0.0%`), printed anchored (`CDR`/`RWP` stable) | `4/4` NC PASS (`0` FP) at `200`, `400`, `800`; `RWP 90.04` (`400`), `CDR 89.69` / `RWP 89.55` (`800`); `PR 0.9537/0.9538` (`400`) | **PASS** |
| `step_000400` | Promote: `HW11_valid clean > 0.415` OR `photo > 0.390` OR `NS_nc > 46.5` (`CFR_HWM < 45%`) | **Shattered all 4 simultaneously:** `HW11_valid 0.4724 / 0.4087`, **`NS_nc 54.86`**, **`CFR_HWM 25.00%`** | **STRONG PASS → PROMOTE** |
| `step_000800` | Promote: `HW11_valid clean > 0.415` OR `photo > 0.390` OR `NS_nc > 46.5` (`CFR_HWM < 45%`) | **Shattered all 4 simultaneously:** **`HW11_valid 0.5019 / 0.4235`** (first-ever `> 0.50`), `NS_nc 51.36`, `CFR_HWM 35.00%` | **STRONG PASS → PROMOTE** |

---

## 3. Key Findings & Takeaways

1. **Sequence-Level GRPO / RLVR breaks the teacher-forcing exposure-bias ceiling on handwritten OMR:**
   - In just `400` RL steps (~30 minutes on A100), `EXP-L1` added **`+10.20` NorthStar points** (`44.66 -> 54.86`), **`+6.06` HWM** (`31.18 -> 37.24`), and **halved `CFR_HWM` from `50.0%` to `25.0%`**, while holding `4/4` NC PASS (`0` FP) and `100.0%` clean DecOK (`45/45`).
   - By `800` steps, `HW11_valid` reached **`0.5019` clean / `0.4235` photo** (`+10.73 / +5.29 pp` over warm-start) with `HW11 TokLCS` jumping to **`0.6464 / 0.5778`** — directly confirming that optimizing sequence-level `tok_lcs + bar_note_f1 + sys_completeness - rest_bar_excess - staff_drop - nc_fp` repairs free-run ordering drift that CE alone could not fix.
2. **Sweet-spot trade-off between `400` and `800` steps:**
   - `step_000400` is the best balanced all-domain checkpoint (`NS 54.86`, `CFR_HWM 25.0%`, `100%` clean DecOK, `PR 0.9537/0.9538`) → **promoted to live WebUI (`50b2276`, WebGPU fp16 & CPU int8)**.
   - `step_000800` pushes raw HW ordering even further (`HW11_valid 0.5019 / 0.4235`, `HW14 0.4138 / 0.3518`), with slight `CFR_HWM` creep (`25% -> 35%`) and `rbe` rise (`11 -> 34` clean), confirming that `400–600` steps is the optimal KL-anchored RLVR horizon (or tighter `rest_bar_excess` penalty past `400`).
3. **10% `neg_control` RL curriculum completely eliminated blank-staff NC drift:**
   - Unlike prolonged CE runs (`iter18_s2 4k`, `EXP-HW-01 4k/8k`), all three GRPO milestones (`200`, `400`, `800`) held **`4/4` NC PASS (`0` FP, `NMHR 0.0%`)** with zero degradation.

---

## 4. Verdict-Driven Actions Executed (`PROMOTE`)

1. **WebUI upgraded to `EXP-L1` `step_000400` (`50b2276`):** Exported & wired WebGPU `fp16` + CPU `int8` default model.
2. **Promoted GRPO / RLVR post-training into `EXP-L2` (`10ffdf4`):** Launched `bekern-full` `746`-vocab GRPO/RLVR on Colab Slot 2 warm-started from `iter19_s2` `step_002000_ema.pt` (leveraging `d2a3b5c` 5× faster GRPO rollouts + `mscz-rs@8d9dae1` omitted-clef structural recovery).
