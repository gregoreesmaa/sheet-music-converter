# PLAN — `EXP-Z1`: De-Confounded Pure-CE + Keep `InkTokenRouterV2` & `EXP-U05` KL-Lock (`2026-12-05T10-00-exp-z1-purece-keep-router`)

- **Experiment ID:** `2026-12-05T10-00-exp-z1-purece-keep-router` (`EXP-Z1`)
- **Status:** `PLANNED`
- **Baseline Commit SHA:** `24561e2` (`origin/master`)
- **Baseline Checkpoint (`--init-from`):** `checkpoints/iter25_s2/milestones/step_002000_ema.pt`
- **Control Comparison:** `iter25_s2` `2k -> 4k` (`checkpoints/iter25_s2/milestones/step_004000_ema.pt` — `NS v0.3 = 54.18`, `Tier-W = 64.88`, `HWM = 41.01`, `CFR_HWM = 25.0%`, `24/24 NC PASS`, `suite31_hw PR = 0.9292/0.9324`, `HW11_valid = 0.5425/0.4570`)
- **HF Paths (`gregoreesmaa/sheet-music-converter-omr`):**
  - Checkpoints: `checkpoints/exp_z1_purece_keep_router/{latest,milestones}/`
  - Run ledger: `runs/exp_z1_purece_keep_router.json`
  - Evals: `evals/exp_z1_purece_keep_router_northstar_v03.json`, `evals/exp_z1_purece_keep_router_suite31_hw.json`

---

## 1. Hypothesis & `EXP-Z0` Arm B Confounder Evidence

### Confounder Discovered in 21-Subagent Post-Mortem (`PostMortem-Z0-A` + `Z0-C`)
In `EXP-Z0` (`experiments/2026-12-04T15-50-exp-z0-zero-heuristic-ablation/OUTCOME.md`), Arm B (`Pure-CE pro200m`) regressed **`-6.10 NS`** (`50.78 -> 44.68`), **`HWM -3.90`** (`39.96 -> 36.06`, `CFR_HWM 30% -> 45%`), and **`4-5x` slower decode** (`17-38 tok/s` vs `150-180 tok/s`). Forensic audit proved Arm B was **severely confounded** by three unintentional breakages bundled into its launch flags:
1. `--no-dynamic-routing` did **not** remove `InkTokenRouterV2` — it hard-clamped `keep_ratio = 0.40`, dropping 60% of tokens indiscriminately on dense archival HW pages.
2. `--saliency-loss-weight 0.0` left the router's `saliency_net` **completely unsupervised** while it was still gating tokens, corrupting token selection and exploding uncompressed memory/decode latency.
3. `--pseudo-struct-rkl-weight 0.0` silently disabled **`EXP-U05` KL-Lock**, removing the structural anti-drift regularizer on pseudo-labeled/HW batches.

**Crucial positive signal despite the confounders:** Even while crippled by all three bugs, `EXP-Z0` Arm B **BEAT Arm A (Control)** on:
- **`Tier-W`: `+2.67`**
- **`CDR`: `+2.35`**
- **`S_play`: `+2.40 pp`**
- **`S_expr_text_nonempty`: `3.2x` higher**

### `EXP-Z1` Single-Variable Hypothesis
Stripping the kitchen-sink auxiliary loss/head stack (`bd3=0`, `stroke_hog=0`, `sys_y=0`, `sys_count=0`, `staff_seg=0`, `mtp=0`, `cass=0`, `label_smoothing=0`, and uniform token weights `state=expr=struct=1.0`) while **keeping `InkTokenRouterV2` (`dynamic_routing=True`, `max_keep_ratio=0.75`), keeping router `saliency_loss_weight=0.10`, and keeping `EXP-U05` KL-Lock (`pseudo_struct_rkl_weight=0.25`)** will:
1. Preserve or improve Arm B's printed/expressive gains (`Tier-W`, `CDR`, `S_expr_text`) and yield **`>= 10-15%` faster training `steps/s`** (zero aux head forward/backward overhead), AND
2. Recover full `HWM` / `CFR_HWM` / `HW11_valid` and `150-180 tok/s` decode speed against `iter25_s2 4k`.

---

## 2. Exact Flags Delta vs `iter25_s2` (`2k -> 4k` Control)

Both runs share the exact same codebase (`origin/master` w/ `BugFix-B1..B5`), dataset (`datasets/iter25_shards/`, `25,453` `VARIANCE.md v4` `bekern-full` rows + `EXP-U02` substrates `real-substrate-prob=0.40` + `rism_style_1500`, `stratified-preset=v10_iter24`, `max-image-repeats=7`, permissive-only / zero `CC-BY-NC`), `pro200m` + `aniso-patch-merger` (`6144`), `text-aux-loss-weight=0.25`, `tok-dropout=0.12`, `muon-lr=1.5e-4`, `lr=1.0e-4`, and `torch-compile=false`.

| Flag | `iter25_s2` (`2k -> 4k` Control) | `EXP-Z1` (`exp_z1_purece_keep_router`) | Rationale |
|---|---|---|---|
| `--init-from` | `iter24_s2 6k` (continuous through `2k -> 4k`) | `checkpoints/iter25_s2/milestones/step_002000_ema.pt` | Exact `2k -> 4k` matched delta (`2,000` steps) |
| `--dynamic-routing` | `True` (`max_keep_ratio=0.75`) | **`True` (KEPT)** | Fixes `EXP-Z0` Arm B `keep_ratio=0.40` clamp |
| `--saliency-loss-weight` | `0.10` | **`0.10` (KEPT)** | Fixes `EXP-Z0` Arm B unsupervised `saliency_net` |
| `--pseudo-struct-rkl-weight` / `temp` | `0.25` / `1.0` | **`0.25` / `1.0` (KEPT)** | Keeps `EXP-U05` KL-Lock |
| `--bd3-repair-weight` | `0.25` | **`0.0` (STRIPPED)** | Pure-CE ablation |
| `--stroke-hog-weight` | `0.15` | **`0.0` (STRIPPED)** | Pure-CE ablation |
| `--mtp-loss-weight` | `0.30` | **`0.0` (STRIPPED)** | Pure-CE ablation |
| `--use-sys-y-aux` / `--sys-y-loss-weight` | `True` / `0.25` | **`False` (`--no-use-sys-y-aux`) / `0.0` (STRIPPED)** | Pure-CE ablation |
| `--use-sys-count-aux` / `--sys-count-loss-weight` | `True` / `0.15` | **`False` (`--no-use-sys-count-aux`) / `0.0` (STRIPPED)** | Explicit `--no-use-sys-count-aux` (CLI default is `True`) |
| `--use-staff-seg-aux` / `--staff-seg-loss-weight` | `True` / `0.20` | **`False` (`--no-use-staff-seg-aux`) / `0.0` (STRIPPED)** | Explicit `--no-use-staff-seg-aux` (CLI default is `True`) |
| `--label-smoothing` | `0.05` | **`0.0` (STRIPPED)** | Pure-CE ablation |
| `--cass-prob` / `--cass-batch-prob` | `0.30` / `0.50` | **`0.0` / `0.0` (STRIPPED)** | Pure-CE ablation |
| `--state-token-loss-weight` | `2.5` | **`1.0` (UNIFORM)** | Pure-CE ablation |
| `--expr-token-loss-weight` | `2.5` | **`1.0` (UNIFORM)** | Pure-CE ablation |
| `--struct-token-loss-weight` | `3.0` | **`1.0` (UNIFORM)** | Pure-CE ablation |
| `--steps` / `--milestones` | `6000` / `[2000, 4000, 6000]` | `2000` / `[1000, 2000]` | Tight `2k`-step delta |
| `--warmup-steps` / `--wsd-decay-frac` | `300` / `0.30` | `100` / `0.15` | Clean 2k-step WSD schedule |
| `--gpu-ema-decay` / `--gpu-ema-every` | `0.9985` / `5` | `0.995` / `2` | Prevents `0.9985^400 = 55%` step-0 EMA lag trap on 2k runs |

---

## 3. Platform, Compute Budget & Launch / Resume Protocol

- **Platform:** Google Colab **`H100 -> A100` ONLY** (zero L4 fallback), session `exp-z1-slot`.
- **Budget:** **`~12 CU`** (`~1.7-1.9h` wall-clock on A100 40 GB at `>= 0.32 steps/s`, or `~1.0h` on H100 80 GB).
- **Mandatory Pre-Launch 20-Step Perf Gate:** Executed automatically by `colab_remote_iter25.py` before step 1 of the 2,000-step run; verifies `rc == 0`, finite loss, BF16 active, no OOM, and records steady-state `steps/s` (steps `6-20`) vs `iter25_s2`'s `0.294 steps/s` baseline on A100.
- **5-Minute Checkpointing & HF Auto-Resume:** `--save-every-minutes 5.0` atomic `.tmp -> os.replace` synced every `10-15 min` (plus `SIGTERM`/final flush) to `checkpoints/exp_z1_purece_keep_router/latest/` and `milestones/step_{001000,002000}_ema.pt`. Re-running `launch_exp_z1.ps1` automatically detects HF `latest/` and resumes seamlessly.
- **Launch Command (dry-run / live):**
  ```powershell
  # Dry-run spec verification (0 CU):
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-00-exp-z1-purece-keep-router\launch_exp_z1.ps1 -DryRun

  # Live Colab H100 -> A100 launch (~12 CU):
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-00-exp-z1-purece-keep-router\launch_exp_z1.ps1
  ```
- **Live Query Identifiers (populate on launch):**
  - Colab session: `exp-z1-slot` (`.\.venv\Scripts\colab.exe status -s exp-z1-slot`)
  - Local spec staging: `D:\tmp\colab-exp-z1\run_spec_exp_z1.json`

---

## 4. Companion `0 CU` Local `--raw-decode` Heuristic-Debt Check

Before or alongside `EXP-Z1`, run **`iter25_s2 step_004000_ema.pt`** locally on RTX 4080 SUPER (`0 CU`, ~12 min) with **`--raw-decode`** (disabling all post-hoc decode/preprocess heuristics: `apply_raw_decode_overrides`) to measure exact heuristic debt `delta_heur = NS_guarded - NS_raw` and compare `EXP-Z1` (`step_002000_ema.pt` + RAW check) under both guarded and `--raw-decode` modes:

```powershell
# Local RTX 4080 SUPER (0 CU) — NorthStar v0.3 raw-decode heuristic-debt probe on iter25_s2 4k:
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --ckpt D:\tmp\iter25-milestones\step_004000_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\iter25_s2_4k_rawdecode `
  --raw-decode
```

*(Also evaluate `EXP-Z1` `step_002000_ema.pt` AND `uni_omr_v2_latest.pt` RAW on NorthStar v0.3 `261p` + `suite31_hw` `90p` to verify zero EMA lag and confirm `rust_pages == n_pages`.)*

---

## 5. Hard Kill-Gate & Decision Tree (`step_002000_ema.pt` = Effective `step 4k`)

Compare `EXP-Z1` (`2k` from `iter25_s2 2k`) apples-to-apples against **`iter25_s2 4k`** (`NS 54.18`, `HWM 41.01`, `CFR_HWM 25.0%`, `HW11v_clean 0.5425`, `24/24 NC PASS`, A100 `0.294 steps/s`):

- **`PROMOTE` (Make De-Confounded Pure-CE the New Default SFT Recipe for `iter26+`):**
  - **Either** beats `iter25_s2 4k` outright (`NS v0.3 > 54.18`, `24/24 NC PASS`, `HWM >= 40.5`),
  - **Or** meets ALL FIVE parity + speedup conditions:
    1. `NS v0.3 >= 53.7` (within `-0.48` of `54.18`),
    2. `HWM >= 40.5` and `CFR_HWM <= 30.0%`,
    3. `suite31_hw` `HW11_valid_clean >= 0.540`,
    4. `24/24 NC PASS` (`0.0% NMHR`, `rust_pages == n_pages`),
    5. Training throughput `>= +10%` faster `steps/s` vs `iter25_s2` on matched GPU (`>= 0.323 steps/s` on A100) AND decode speed stays `>= 140 tok/s`.
- **`DISCARD` & Permanently Close `EXP-Z*` Forever:**
  - If **`HWM < 39.5`** OR **`CFR_HWM > 30.0%`** OR **`NC < 24/24`** OR `NS v0.3 < 53.0`.
  - Action: Prune HF `checkpoints/exp_z1_purece_keep_router/`, close the entire `EXP-Z*` Pure-CE line permanently, and keep the full `iter25_s2` aux-head stack for `iter26+`.
- **`ITERATE` (Narrow Edge Case Only — e.g. `NS >= 53.7` & `HWM 39.5-40.5` with `>= +15%` speed):**
  - Only if a single stripped loss (e.g., `struct-token-loss-weight=2.0` or `sys_y` alone) clearly explains a tiny `< 1.0` HWM gap; otherwise default to `DISCARD` to prevent endless micro-ablations.
