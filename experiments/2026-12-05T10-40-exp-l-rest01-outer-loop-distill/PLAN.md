# PLAN — `EXP-L-REST01`: Outer-Loop `ReST^EM` RLVR→SFT Distillation (`2026-12-05T10-40-exp-l-rest01-outer-loop-distill`)

- **Experiment ID:** `EXP-L-REST01` (`2026-12-05T10-40-exp-l-rest01-outer-loop-distill`)
- **Status:** `PLANNED`
- **Baseline Commit SHA:** `24561e2`
- **Depends On:** `["2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k"]` (`EXP-L5b` `step_000400.pt` uploaded & verified on HF)
- **Base to Beat:** `EXP-L5b` (`v23` Dr. GRPO on `iter25_s2 step_006000_ema.pt`, `400` steps, `G=4`, `T=0.85`, `ga=2`, `lr=4e-6`, `kl_beta=0.05`, `--unlabeled-frac 0.30`) and direct `iter26 + 400-step RLVR` without `ReST^EM` distillation.

---

## 1. One-Paragraph Summary & Hypothesis

On-policy RLVR (`EXP-L1..L5b`) hits a `400`-step support ceiling: KL anchoring (`kl_beta=0.05`) and small policy step size (`lr=4e-6`) sharpen probability mass over trajectories already inside the SFT support, while pushing past `400` steps drifts away from the anchor without expanding the underlying representation. **`EXP-L-REST01`** tests **outer-loop `ReST^EM` (Reinforced Self-Training / Expectation-Maximization)** to break that ceiling:
1. **E-step (`0 CU` Harvest):** Use `EXP-L5b step_000400.pt` to sample `N=4` rollouts across **Stream A** (`2,000` hard labeled pages on local RTX 4080 SUPER) and **Stream B** (`10,000` unlabeled real historical handwritten pages from `rlvr_megacorp_unlabeled_10k.tar` on free Kaggle `2× T4`), retaining only strictly verified trajectories (`compile_ok` via Rust `assembly-serialize`, `r_meter >= 0.95`, `sys_exact`, plus `>= 3/4` symbolic consensus on Stream B).
2. **M-step (`~14 CU` `2k` SFT Proxy → Full `iter26` SFT):** Distill the verified trajectories back into `iter26` SFT with **`EXP-U05` KL-Lock** (`--pseudo-struct-rkl-weight 0.25`) anchored to frozen `EXP-L5b step_000400.pt`, expanding model support onto verified real-HW and hard-labeled solutions without catastrophic forgetting or structural collapse.
3. **Fresh RLVR Burst:** Run a fresh `400`-step RLVR burst on top of the `ReST^EM`-distilled SFT checkpoint.

**Hypothesis:** Consolidating verified RLVR rollouts (especially `>=3/4`-consensus real-HW pages from `rlvr_megacorp_unlabeled_10k.tar`) via KL-Locked SFT resets the trust-region anchor to a strictly stronger support, enabling the subsequent `400`-step RLVR burst to beat direct `iter26 + RLVR` by **`NS >= +1.5`** AND (**`HWM >= +2.0`** OR **`HW11_valid >= +1.5 pp`**) while maintaining **`24/24 NC PASS`**.

---

## 2. Platform Chosen & Rationale

| Phase | Platform | Precision | Est. Wall-Clock | Est. Cost | Rationale |
|---|---|---|---:|---:|---|
| **Gate 0 — Stream A Harvest** (`2k` hard labeled, `N=4`) | Local RTX 4080 SUPER (`16 GB`) | `BF16` (`--no-cudnn`, NCHW) | `~2.5–3.5 h` | **`0 CU`** | Zero cloud cost; local access to labeled manifests & `assembly-serialize` binary. |
| **Gate 0 — Stream B Harvest** (`10k` unlabeled megacorp, `N=4`) | Free Kaggle `2× T4` (`30 hrs/wk` quota) | **`FP16`-only** (Turing T4 — NEVER BF16!) | `~8–10 h` (sharded `2×` T4) | **`0 CU`** | Free compute; `N=4` parallel rollout generation + symbolic consensus fits comfortably in `16 GB` T4 VRAM and `20 GB` disk with incremental HF sync. |
| **Gate 1 — `2k` KL-Locked SFT Proxy** | Colab **`H100 -> A100` ONLY** (zero L4 fallback) | `BF16` | `~1.2–1.6 h` | **`~14 CU`** | Fast, cheap validation gate before committing full `6k` `iter26` SFT + RLVR budget. |
| **Gate 2 — Full `iter26` SFT + Fresh `400`-step RLVR** | Colab **`H100 -> A100` ONLY** (or hot-swap live A100/H100) | `BF16` | `~4.5 h` SFT + `~4.0 h` RLVR | `~85–100 CU` | Triggered **only** if Gate 0 AND Gate 1 both pass. |
| **OOD Evaluation** (`NorthStar v0.3 261p` + `suite31_hw 90p`) | Local RTX 4080 SUPER | `BF16` | `~25 min` / ckpt | **`0 CU`** | Standard apples-to-apples local eval protocol. |

---

## 3. Identifiers for Follow-Up Queries

- **Local Harvest & Staging Dir:** `D:\tmp\exp-l-rest01\`
  - Stream A output: `D:\tmp\exp-l-rest01\stream_a_verified.jsonl` + `D:\tmp\exp-l-rest01\stream_a_stats.json`
  - Colab spec staging: `D:\tmp\colab-exp-l-rest01\run_spec_rest_em_sft_2k.json`
  - Local logs: `D:\tmp\exp-l-rest01\logs\`
- **Kaggle (Stream B Harvest):**
  - Kernel slug: `gregoreesmaa/exp-l-rest01-stream-b-harvest`
  - Status check: `kaggle kernels status gregoreesmaa/exp-l-rest01-stream-b-harvest`
- **Colab (Gate 1 `2k` SFT Proxy & Gate 2 RLVR Burst):**
  - Session name: `exp-l-rest01-proxy` (or hot-swap existing A100/H100 session via `-ReuseExistingSession`)
  - Status check: `.\.venv\Scripts\colab.exe list`
- **Hugging Face Private Dataset Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Teacher / KL-Lock Reference: `checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000400.pt`
  - Unlabeled Megacorp Input: `datasets/exp_l6/rlvr_megacorp_unlabeled_10k.tar`
  - Harvested Verified Trajectories: `datasets/exp_l_rest01/stream_a_verified.jsonl`, `datasets/exp_l_rest01/stream_b_verified.jsonl`, `datasets/exp_l_rest01/rest_em_v1_combined.tar`
  - Gate 1 SFT Proxy Checkpoints: `checkpoints/exp_l_rest01_sft_2k/` (`latest.pt`, `latest_ema.pt`, `milestones/step_002000_ema.pt`)
  - Gate 2 RLVR Burst Checkpoints: `checkpoints/exp_l_rest01_rlvr_400/` (`step_000200.pt`, `step_000400.pt`)
  - Run Ledger & Evals: `runs/exp_l_rest01.json`, `evals/exp_l_rest01_sft_2k_northstar_v03.json`, `evals/exp_l_rest01_sft_2k_suite31_hw.json`, `evals/exp_l_rest01_rlvr_400_northstar_v03.json`, `evals/exp_l_rest01_rlvr_400_suite31_hw.json`

---

## 4. Required Training & Eval Data

All inputs MUST satisfy [`VARIANCE.md`](../../VARIANCE.md) and the commercial-permissive allowlist (**ZERO** `CC-BY-NC`, **ZERO** `cvc-muscima`, **ZERO** `debussy-omr`/`real-hw-train-debussy`, **ZERO** `openewld`, **ZERO** eval overlap with `suite31_hw` or `OMR-NorthStar v0.3`):

1. **Teacher & Frozen KL-Lock Anchor Checkpoint:**
   - `checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000400.pt` (HF).
2. **Stream A Input (`2,000` hard labeled pages, Local 4080S):**
   - Hard-page slice from the active `iter25` commercial-clean labeled manifest (`datasets/iter25_shards/uni_fullpage_iter25_colab.jsonl` + `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar`), filtered to pages where baseline SFT exhibits high error (`0.25 <= DP_Note_F1 < 0.85` or `CFR > 0`), keeping strict `0` overlap with eval sets.
   - Acceptance filter (per page, best of `N=4` rollouts at `T=0.85`): Rust `assembly-serialize` `compile_ok == True`, `r_meter >= 0.95`, `sys_exact == True`, `DP_Note_F1 >= 0.85`, and `DP_Note_F1 > greedy_baseline_f1 + 0.03`.
3. **Stream B Input (`10,000` unlabeled real historical HW pages, Kaggle `2× T4`):**
   - `datasets/exp_l6/rlvr_megacorp_unlabeled_10k.tar` (commercial-permissive archival/RISM real HW pages, `0` eval overlap, 18c–21c era-tagged per `VARIANCE.md`).
   - Acceptance filter (per page, `N=4` rollouts at `T=0.85`):
     - `>= 3/4` symbolic consensus cluster (pairwise `0.60 * DP_Note_F1 + 0.40 * LCS >= 0.82` across `>= 3` of `4` rollouts);
     - Medoid trajectory passes Rust `assembly-serialize` `compile_ok == True`, `r_meter >= 0.95`, and `sys_exact == True` (consensus system count across `>= 3/4` rollouts);
     - Anti-collapse guards: `>= 12` notes/system, `rest_ratio <= 0.35`, `>= 6` unique note tuples, non-empty pitch/duration variance.
4. **SFT Base Corpus (`iter26` SFT Proxy):**
   - Active `iter25/iter26` `VARIANCE.md` v4 sharded corpus (`datasets/iter25_shards/`) mixed with harvested `ReST^EM` Stream A + Stream B trajectories (capped at `<= 15%` effective batch mix with `max_image_repeats = 7` and `neg_control` preserved at `>= 4%`).
5. **Eval Benchmarks (ONLY):**
   - OMR-NorthStar v0.3 (`261` pages, asserting `rust_pages == n_pages` and `24/24 NC PASS`).
   - `suite31_hw` (`45` pieces × `clean`/`photo` = `90` pages via `suite31_hw_manifest.json`).

---

## 5. Exact Launch Commands & Hyperparameters

All hyperparameters and gate thresholds are versioned in [`config.json`](config.json) and driven by [`launch_rest_em_proxy.ps1`](launch_rest_em_proxy.ps1).

### Stage 0A — Stream A Hard-Labeled Harvest (Local RTX 4080 SUPER, `0 CU`)
```powershell
.\experiments\2026-12-05T10-40-exp-l-rest01-outer-loop-distill\launch_rest_em_proxy.ps1 -Stage HarvestLocal
```
Equivalent CLI (`tmp-train/mvd/harvest_rest_em_rollouts.py`):
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\harvest_rest_em_rollouts.py `
  --stream a `
  --ckpt D:\tmp\exp-l-rest01\ckpts\exp_l5b_step_000400.pt `
  --manifest D:\tmp\exp-l-rest01\stream_a_hard_2000.jsonl `
  --out-jsonl D:\tmp\exp-l-rest01\stream_a_verified.jsonl `
  --num-rollouts 4 --temperature 0.85 --top-p 0.95 `
  --require-compile-ok --min-r-meter 0.95 --require-sys-exact `
  --min-dp-note-f1 0.85 --min-gain-over-greedy 0.03 `
  --bf16 --no-cudnn --resume --save-every 50
```

### Stage 0B — Stream B Unlabeled Real-HW Harvest (Free Kaggle `2× T4`, `0 CU`)
```powershell
.\experiments\2026-12-05T10-40-exp-l-rest01-outer-loop-distill\launch_rest_em_proxy.ps1 -Stage HarvestKaggle
```
- Runs `harvest_rest_em_rollouts.py --stream b --fp16` (Turing T4 FP16-only!) across `rlvr_megacorp_unlabeled_10k.tar` with `--consensus-min-votes 3 --consensus-pair-min 0.82 --require-compile-ok --min-r-meter 0.95 --require-sys-exact --hf-sync-every 250`.

### Stage 0C — Gate 0 Verification & Blind Eyeball QA (`0 CU`)
```powershell
.\experiments\2026-12-05T10-40-exp-l-rest01-outer-loop-distill\launch_rest_em_proxy.ps1 -Stage VerifyGate0
```
- Confirms `>= 300` Stream A + `>= 500` Stream B verified pages AND `>= 90%` blind eyeball QA pass rate on a random `40`-page audit sample (`20` Stream A + `20` Stream B) before any Colab CU is spent.

### Stage 1 — Gate 1: `2k`-Step KL-Locked SFT Proxy (Colab `H100 -> A100`, `~14 CU`)
```powershell
.\experiments\2026-12-05T10-40-exp-l-rest01-outer-loop-distill\launch_rest_em_proxy.ps1 -Stage SftProxy -DryRun
.\experiments\2026-12-05T10-40-exp-l-rest01-outer-loop-distill\launch_rest_em_proxy.ps1 -Stage SftProxy
```
Key SFT proxy overrides (on top of `iter20` / `stage2` recipe):
- `--init-from checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000400.pt`
- `--pseudo-struct-rkl-weight 0.25 --pseudo-struct-rkl-temp 1.0`
- `--pseudo-rkl-ref-ckpt checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000400.pt` *(frozen EXP-U05 KL-Lock anchor preserved across resumes)*
- `--steps 2000 --warmup-steps 150 --wsd-decay-frac 0.30 --min-lr-ratio 0.05`
- `--muon-lr 1.0e-4 --lr 6.0e-5 --tok-dropout 0.12 --max-image-repeats 7`
- `--gpu-ema-decay 0.99 --gpu-ema-every 1` *(mandatory short-proxy EMA lag guard)*
- `--save-every-minutes 5.0 --ema-milestone-steps 1000,2000`

### Stage 2 — Gate 2: Full `iter26` SFT + Fresh `400`-Step RLVR Burst (Only if Gate 1 PASS)
- Run mandatory 20-step perf gate (`.agents/skills/optimize-training-perf/SKILL.md`) before full `6k` `iter26` SFT.
- Launch fresh `400`-step `v23` Dr. GRPO burst (`--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --unlabeled-frac 0.30 --group-size 4 --temperature 0.85 --clip-eps 0.2 --kl-beta 0.05 --lr 4e-6 --max-steps 400 --save-every 200`, or winning `EXP-L6-*` upgrade if promoted first).

---

## 6. 5-Minute Checkpointing, Early Health Check & Remote HF Auto-Resume Plan

- **Local Stream A:** `--resume --save-every 50` writes atomic `.tmp` → `os.replace` JSONL shards every `50` pages; restarting skips completed stems.
- **Kaggle Stream B (ephemeral `/kaggle/working`, `12h` limit, `20 GB` disk):** On startup, pulls existing `datasets/exp_l_rest01/stream_b_progress/` from HF and skips completed page IDs; pushes incremental `250`-page verified shards + progress ledger to HF every `~15 min` and on `SIGTERM`/exit.
- **Colab SFT Proxy & RLVR Burst (ephemeral `/content`):**
  - `--save-every-minutes 5.0` with atomic `.tmp` → `os.replace` for both `latest.pt` and `latest_ema.pt`.
  - Remote runner checks `checkpoints/exp_l_rest01_sft_2k/` on HF at startup and auto-resumes from `latest.pt` while preserving `--pseudo-rkl-ref-ckpt` pointing to the original frozen `EXP-L5b 400` anchor (`iter_recipe.py` BugFix-B1).
  - Syncs rolling checkpoints to HF every `10–15 min` and flushes on `SIGTERM`/exit; `launch_rest_em_proxy.ps1` guarantees `colab stop -s $Sess` in `finally` (zero idle CU burn).
- **Mandatory 3–5 Min Health Check:** Verify finite CE + KL-Lock RKL loss (`pseudo_struct_rkl > 0` and non-NaN), `BF16` active on H100/A100 (`FP16` on Kaggle T4), `GPU util >= 85%`, and first checkpoint written cleanly.
- **Scrutiny Check:** Compare **both RAW and EMA** checkpoints at step `2000`, verify `rust_pages == n_pages` on NorthStar v0.3, and verify `24/24 NC PASS` (never treat missing NC outputs as pass).

---

## 7. Evaluation Gates & Decision Tree

### Gate 0 — Harvest Yield & Blind Quality Gate (`0 CU`)
- **PASS:** `stream_a_verified >= 300` pages **AND** `stream_b_verified >= 500` pages **AND** blind eyeball QA pass rate `>= 90%` (`>= 36/40`).
- **FAIL:** Do **NOT** launch Colab SFT proxy. Tighten consensus/anti-collapse filters or diagnose harvest failure mode first.

### Gate 1 — `2k`-Step KL-Locked SFT Proxy Gate (`~14 CU`)
Evaluated on OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) vs `EXP-L5b step_000400.pt`:
- **PASS (Advance to Gate 2):** `24/24 NC PASS` **AND** at least one of:
  - `NS >= EXP-L5b@400 + 1.0`, **OR**
  - `HWM >= EXP-L5b@400 + 1.5`, **OR**
  - `CFR_HWM <= EXP-L5b@400 - 5.0 pp`.
- **ITERATE:** `24/24 NC PASS` and directional gain (`+0.3 <= ΔNS < +1.0`) without regression → inspect Stream A vs Stream B mix ratio and `pseudo-struct-rkl-weight` (`0.15` vs `0.50`) before scaling.
- **DISCARD / ABORT:** `NC < 24/24`, or `NS < EXP-L5b@400 - 0.5`, or `CFR_HWM` regresses `> +3.0 pp` → stop immediately, record `OUTCOME.md`, do not spend full `iter26` SFT budget.

### Gate 2 — Final Outer-Loop `ReST^EM + 400-Step RLVR` Promotion Gate
Evaluated against direct `iter26 + 400-step RLVR` (same RLVR recipe, without `ReST^EM` harvested data):
- **PROMOTE:** `24/24 NC PASS` **AND** `NS >= direct_iter26_rlvr + 1.5` **AND** (`HWM >= direct_iter26_rlvr + 2.0` **OR** `HW11_valid >= direct_iter26_rlvr + 1.5 pp`).
  - Action: Promote `ReST^EM` outer-loop distillation as the standard `iter27+` flywheel and update WebUI champion if strictly higher on NorthStar v0.3 & `suite31_hw`.
- **ITERATE:** Beats direct `iter26 + RLVR` on `HWM`/`HW11_valid` but misses `+1.5 NS` due to printed/expr drift → rebalance Stream A/B mix and KL-Lock weight in `EXP-L-REST02`.
- **DISCARD:** Fails to beat direct `iter26 + RLVR` → retain direct SFT → RLVR pipeline and document in `OUTCOME.md`.
