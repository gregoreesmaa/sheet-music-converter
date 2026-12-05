# PLAN — `EXP-L6-MVSC`: Multi-View Symbolic Self-Consistency + Rust Compile Gate on `rlvr_megacorp_unlabeled_10k.tar` (`2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr`)

- **Experiment ID:** `EXP-L6-MVSC` (`2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr`)
- **Status:** `PLANNED — GATED ON 0-CU PHASE-0 SPEARMAN PRE-GATE + rlvr_megacorp_unlabeled_10k.tar`
- **Baseline to Beat:** `EXP-L5b` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k`, Verifier-`v23` Dr. GRPO on `iter25_s2 step_006000_ema.pt`, `400` steps, `G=4`, `T=0.85`, `ga=2`, `lr=4e-6`, `kl_beta=0.05`, `--unlabeled-frac 0.30`)
- **Baseline Git SHA:** `24561e2` (will map to exact pushed commit SHA containing the `~165 LOC` MVSC implementation in `tmp-train/mvd/train_grpo_rlvr.py` before launch)
- **Warm-Start & Frozen KL Reference:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (HF `gregoreesmaa/sheet-music-converter-omr`)
- **Config File:** `experiments/2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr/config.json`
- **Launcher Script:** `experiments/2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr/launch_exp_l6_mvsc.ps1`

---

## 1. Single-Variable Hypothesis & Mechanism

**Variable Isolated:** Replace the heuristic label-free structural reward on unlabeled real-HW pages (`30%` of batches) with **4-View Symbolic Self-Consistency + Rust `assembly-serialize` Compile Gate + Anti-Collapse Floor** (`--unlabeled-multiview --unlabeled-compile-gate`) trained over the expanded **`rlvr_megacorp_unlabeled_10k.tar`** real-handwritten corpus, holding all labeled `v23` Dr. GRPO hyperparameters identical to `EXP-L5b`.

### Mechanism (`ZERO` Pixel DTW)
1. **4-View Rollout Geometry (Exact View-Matched Logprobs):**
   - For each unlabeled real-HW page, construct `G=4` views: **2 weak views** (minimal photometric jitter) + **2 strong photo views** (phone-photo degradation + `±1.5°` rotation).
   - Compute `old_lp`, `ref_lp`, and `new_lp` against each rollout's **exact matched view** (preventing off-policy view-mismatch KL drift).
2. **Pairwise Symbolic Consensus (`0` Pixel DTW):**
   - Score every pair `(i, j)` of the 4 rollouts purely in symbolic space:
     `S(i, j) = 0.60 * DP_Note_F1(y_i, y_j) + 0.40 * LCS(y_i, y_j)`.
   - Apply a **`1.5×` cross-tier weight** to pairs spanning `(weak, strong_photo)` so the policy is explicitly rewarded for producing identical notation across clean and degraded/rotated views of the same manuscript.
3. **Deterministic Rust Compiler Gate (`4×` Edge Multiplier):**
   - Validate each rollout through Rust `assembly-serialize` (`compile_ok ∈ {0, 1}`).
   - Multiply consensus edges where both rollouts compile cleanly by **`4.0×`**, suppressing syntactically broken or unparseable consensus modes.
4. **Anti-Collapse Density & Diversity Floor:**
   - Enforce a hard anti-collapse floor per rollout/group:
     - `>= 12` notes per system
     - `rest_ratio <= 0.35`
     - `>= 6` unique note tuples per page
     - Group collapse guard (rejects degenerate identical-trivial consensus groups).

**Expected Effect:** Turning 10,000 real historical/modern handwritten manuscript pages into a high-precision, compiler-verified self-consistency signal without pixel DTW overhead should directly lift real-HW accuracy and slash catastrophic failures: **`HWM Q >= +1.50`**, **`CFR_HWM <= -3.0 pp`**, **`HW11_valid_photo >= +1.5 pp`**, and **`NS v0.3 >= +1.00`** over `EXP-L5b @ 400`, while holding **`24/24 NC PASS`**.

---

## 2. Phase-0 Pre-GPU Gate (`0 CU`, `< 5 min` CPU — MANDATORY)

Before spending a single Colab Compute Unit:
1. Run 4-view `iter25_s2 step_006000_ema.pt` rollouts on the **20 NorthStar v0.3 `HWM` pages** (local CPU / 4080 SUPER, **`0 CU`**).
2. Compute `R_MVSC` for each rollout and measure rank correlation against ground-truth `Strict Note F1` plus Rust `assembly-serialize` `compile_ok_rate`.
3. **Hard Go/No-Go Thresholds:**
   - `Spearman ρ(R_MVSC, Strict Note F1) >= +0.45`
   - `compile_ok_rate ∈ [0.35, 0.90]` (non-degenerate dynamic range; neither near-0% dead signal nor >90% saturated)
4. Write result JSON to `D:\tmp\colab-exp-l6-mvsc\phase0_mvsc_gate.json` (`{"passed": true, "spearman_rho": ..., "compile_ok_rate": ...}`). `launch_exp_l6_mvsc.ps1` enforces this gate automatically. If Phase-0 fails, **DO NOT LAUNCH GPU** — diagnose and retune MVSC weights on CPU first.

---

## 3. Platform Chosen, Budget & Identifiers

- **Platform:** Google Colab **`H100 -> A100` ONLY** (strictly **ZERO L4 fallback**).
- **Compute Budget:**
  - Phase-0 Pre-Gate: **`0 CU`** (`< 5 min` local)
  - 400-step GPU Run: **`~48–56 CU`** (`~2.5h` on H100 / `~4.0h` on A100; `--save-every 200` gives `step_000200.pt` at ~2h and `step_000400.pt` at ~4h).
- **Follow-Up Query Identifiers:**
  - **Colab Session:** `exp-l6-mvsc` (status: `.\.venv\Scripts\colab.exe list`; stop: `.\.venv\Scripts\colab.exe stop -s exp-l6-mvsc`)
  - **Local Staging Dir:** `D:\tmp\colab-exp-l6-mvsc\` (`run_spec_grpo_l2b.json`, `phase0_mvsc_gate.json`)
  - **HF Dataset Repo:** `gregoreesmaa/sheet-music-converter-omr`
  - **HF Checkpoint Prefix:** `checkpoints/exp_l6_mvsc_megacorp_rlvr/` (`latest.pt`, `step_000200.pt`, `step_000400.pt`)
  - **HF Run Ledger:** `runs/2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr.json`
  - **HF Eval Artifacts:**
    - `evals/exp_l6_mvsc_megacorp_rlvr_step200_ns_v03.json`
    - `evals/exp_l6_mvsc_megacorp_rlvr_step400_ns_v03.json`
    - `evals/exp_l6_mvsc_megacorp_rlvr_step400_suite31_hw.json`

---

## 4. Required Training & Eval Data (Commercial-Clean Verified)

| Role | HF Path (`gregoreesmaa/sheet-music-converter-omr`) | Target Dir on VM | License / Compliance |
|---|---|---|---|
| Warm-Start & KL Ref | `checkpoints/iter25_s2/milestones/step_006000_ema.pt` | `/content/init_grpo_l2b.pt` | Internal trained weights |
| Labeled Curriculum | `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` | `/content/data/exp_l2b_labeled` | Permissive / PD only (0 `CC-BY-NC`) |
| `EXP-D8` T4/20c–21c Shard | `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` + `manifest_shard_04.jsonl` | `/content/data/exp_d8_shard04` | Permissive synthetic HW |
| **Unlabeled Real-HW 10k** | `datasets/exp_l6/rlvr_megacorp_unlabeled_10k.tar` *(auto-discovered if staged under another HF prefix)* | `/content/data/exp_l2b_unlabeled` | Public-domain archival HW (0 `CC-BY-NC`, 0 BnF Gallica, 0 eval overlap) |

- **Evaluation Protocol (Local RTX 4080 SUPER, `0 CU`):**
  - **OMR-NorthStar v0.3** (`261p`, assert `rust_pages == 261`, `24/24 NC`)
  - **`suite31_hw`** (`90p`, `suite31_hw_manifest.json` — never legacy 31-piece printed-only manifest)

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Dry-run staging check (verifies HF shards & writes D:\tmp\colab-exp-l6-mvsc\run_spec_grpo_l2b.json)
.\experiments\2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr\launch_exp_l6_mvsc.ps1 -DryRun

# Full Colab H100 -> A100 launch (after Phase-0 0-CU Spearman pre-gate passes)
.\experiments\2026-12-05T10-30-exp-l6-mvsc-megacorp-rlvr\launch_exp_l6_mvsc.ps1
```

Underlying VM command executed by `colab_remote_grpo_l2b.py`:
```bash
python3 -u /content/repo/tmp-train/mvd/train_grpo_rlvr.py \
  --init-from /content/init_grpo_l2b.pt \
  --manifest /content/data/exp_l2b_merged_labeled.jsonl \
  --unlabeled-hw-manifest /content/data/exp_l2b_unlabeled/manifest_unlabeled_real_hw.jsonl \
  --out-dir /content/runs/exp_l6_mvsc_megacorp_rlvr \
  --preset iter15_pro200m --bekern-full --aniso-patch-merger \
  --max-mem-tokens 6144 --max-len 1536 \
  --verifier-version v23 --enable-v23-struct-rewards \
  --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum \
  --photo-aug-prob 0.50 --unlabeled-frac 0.30 \
  --unlabeled-multiview --unlabeled-compile-gate \
  --group-size 4 --temperature 0.85 --top-p 0.95 \
  --clip-eps 0.2 --kl-beta 0.05 --lr 4e-6 \
  --max-steps 400 --save-every 200 --save-every-minutes 5.0 --log-every 5 \
  --grad-checkpoint --bf16
```

---

## 6. 5-Minute Checkpointing, HF Sync & Preemption Auto-Resume

- **Rolling Local Checkpoints:** `--save-every-minutes 5.0` writes atomic `.tmp -> os.replace` checkpoints (`latest.pt` + milestone `step_000200.pt`, `step_000400.pt`).
- **Continuous HF Sync:** `GrpoHfSyncer` polls every `30 s` and uploads every new `step_*.pt` milestone and updated `latest.pt` to `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_l6_mvsc_megacorp_rlvr/`.
- **Automatic Resume on Preemption:** Re-running `launch_exp_l6_mvsc.ps1` detects `checkpoints/exp_l6_mvsc_megacorp_rlvr/latest.pt` on HF, downloads it, and resumes via `--resume-from /content/resume_grpo_l2b_latest.pt --ref-ckpt /content/init_grpo_l2b.pt` (preserving the frozen `iter25_s2 6k` KL anchor).
- **Mandatory 3–5 Minute Early Health Check-In:** Verify `H100`/`A100` `BF16` active, `assembly-serialize` Rust binary reachable on VM, non-zero `compile_ok_rate ∈ [0.35, 0.90]`, non-zero MVSC reward variance, finite KL/loss, and healthy 5-min checkpoint loop.
- **Zero Idle Burn:** `launch_exp_l6_mvsc.ps1` wraps execution in `try / finally { colab.exe stop -s $sess }`.

---

## 7. Evaluation Gate & Hard Kill-Gate Decision Tree (vs `EXP-L5b`)

| Stage | Condition | Action |
|---|---|---|
| **Phase-0 (`0 CU` CPU)** | `Spearman ρ(R_MVSC, Strict Note F1) < +0.45` OR `compile_ok_rate ∉ [0.35, 0.90]` | **HARD BLOCK** — Do NOT launch GPU; fix MVSC consensus/gate weights on CPU first |
| **Step 200 Abort Gate** | `NS v0.3 < EXP-L5b@200 - 0.50` OR `NC < 24/24` OR `CFR_HWM > EXP-L5b@200 + 5.0 pp` OR anti-collapse floor triggered on `> 40%` of unlabeled groups | **ABORT IMMEDIATELY** — Stop Colab VM, save `~25 CU`, write `OUTCOME.md` (`DISCARD` or `ITERATE`) |
| **Step 400 `PROMOTE`** | **ALL required:** `HWM Q >= EXP-L5b@400 + 1.50` AND `CFR_HWM <= EXP-L5b@400 - 3.0 pp` AND `HW11_valid_photo >= EXP-L5b@400 + 1.5 pp` AND `NS v0.3 >= EXP-L5b@400 + 1.00` AND `24/24 NC PASS` (`rust_pages == 261`) | **PROMOTE** — Adopt MVSC + compile gate as default unlabeled RLVR verifier, update WebUI if new champion, combine with `EXP-L6-DAPO` / `EXP-L6-DensePRM` |
| **Step 400 `ITERATE`** | `24/24 NC PASS` and `HWM Q` / `CFR_HWM` improve meaningfully, but misses full promote threshold (e.g., `NS +0.4..+0.9` or `HWM +0.8..+1.4`) | **ITERATE** — Run `learn-from-northstar` + `learn-from-suite31` forensic scouts on worst `HWM` pages and queue targeted follow-up in DAG |
| **Step 400 `DISCARD`** | No gain over `EXP-L5b@400` (`HWM Q < +0.5` or `NS <= EXP-L5b@400`) or `NC < 24/24` regression | **DISCARD** — Keep `EXP-L5b` / `EXP-L6-DAPO` recipe, record findings in `OUTCOME.md` |
