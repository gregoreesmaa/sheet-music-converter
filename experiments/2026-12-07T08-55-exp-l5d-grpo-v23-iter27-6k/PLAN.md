# PLAN — `2026-12-07T08-55-exp-l5d-grpo-v23-iter27-6k` (`EXP-L5d`)

- **Status:** `LAUNCHING ON WARM SLOT 2 A100 (exp-v3-04-slot2)`
- **Parent / Base Checkpoint:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (NEW ALL-TIME CHAMPION: `NS v0.3 = 59.88`, `24/24 NC PASS`, `90/90 = 100% DecOK` on `suite31_hw`, `HWM Q = 46.46 / 15.0% CFR`).
- **Platform:** Google Colab Slot 2 A100-40G (`exp-v3-04-slot2`, `-ReuseExistingSession -KeepSession`, ZERO 503 wait; keeps `/content/data/{iter25,iter26_delta,rlvr_10k}` intact for immediate `iter28_s2` Joint SFT+RLVR hot-swap upon completion!).
- **HF Checkpoint Prefix:** `checkpoints/exp_l5d_grpo_v23_iter27_6k/` (milestones `step_000200{,_ema}.pt`, `step_000400{,_ema}.pt`).

---

## 1. Hypothesis & Recipe

`EXP-L5c` (`v23` Dr. GRPO `ga=2`, 400-step hard cap) delivered **`+4.12 NS`** on top of `iter26b_s2 4k` (`54.17 -> 58.29`). `EXP-L5d` applies the exact same proven `v23` Dr. GRPO recipe (plus `5f5ba4d` core fixes + `--ema-decay 0.995` saving both RAW and EMA at `200` and `400`) on top of our new **`iter27_s2 6k` (`59.88 NS`)** SFT champion, running in parallel with `EXP-L6c` (`RLVR-Next + --mvsc-zoomed-anchor`) on Slot 1 for an exact apples-to-apples RLVR shootout targeting **`63–65+ NS`**!

---

## 2. Evaluation Gate (STRICT — v0.2 retired)

- **OMR-NorthStar v0.3 (`261p`, `24/24 NC PASS`, `--no-strict-validate` on `dev-v1`)** + **`suite31_hw` (`90p`, `HW14` + `HW11_valid`)** on Local RTX 4080 SUPER (`Agent 2`).
- **Promotion Target:** Beat `iter27_s2 6k` (`NS 59.88`, `CFR_max 15.79%`, `HWM 46.46`, `HW11v_clean 0.5792`) with `24/24 NC PASS`.
