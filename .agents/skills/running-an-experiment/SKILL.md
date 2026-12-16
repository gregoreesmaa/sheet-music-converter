---
name: running-an-experiment
description: Mandatory lifecycle playbook for creating, tracking, checkpointing, evaluating, and documenting every training, pretraining, data, or ablation experiment in `experiments/YYYY-MM-DDTHH-MM-<slug>/`. Activate BEFORE launching any new local or cloud experiment (Modal, Kaggle, or Local RTX 4080 SUPER) and again when writing `OUTCOME.md` after results arrive.
---

# Running an Experiment (`experiments/`)

Every experiment in `sheet-music-converter` — whether local (`RTX 4080 SUPER`) or cloud (`Colab`, `Kaggle`, `Modal`) — MUST live in its own timestamped folder under `experiments/` and follow this exact lifecycle.

Cross-references:
- **Mandatory pre-launch perf gate (flagship `iter` runs):** `.agents/skills/optimize-training-perf/SKILL.md`
- Cloud round-robin routing & platform rules: `.agents/skills/test-in-cloud/SKILL.md`
- Provider playbooks: `cloud-colab`, `cloud-kaggle`, `cloud-huggingface`, `cloud-modal`
- Mandatory post-eval forensic loop: `.agents/skills/learn-from-northstar/SKILL.md` (`suite31_hw` deprecated 2026-12-13)

---

## 1. Folder Naming Convention (Minute Precision)

Create one folder per isolated experiment under `experiments/`:

```text
experiments/YYYY-MM-DDTHH-MM-<kebab-slug>/
├── README.md      # Concise explanation, hypothesis, baseline SHA, live status
├── PLAN.md        # Platform, query identifiers, exact data/command, 5-min ckpt, decision tree
└── OUTCOME.md     # Written after results & suite31_hw eval arrive (never skipped)
```

- Timestamp uses local ISO-like minute precision with hyphens (Windows-safe, no colons):
  `YYYY-MM-DDTHH-MM-<short-slug>` — e.g., `2026-11-26T00-39-cut-rism-real-ink`.
- **1 variable per experiment:** Isolate a single architectural, optimizer, loss, or data hypothesis against a named baseline commit SHA (`git rev-parse --short HEAD`).
- **Hyperparameter Discipline Rule (MANDATORY — Differentiable-First or HPO):** Whenever you add or modify ANY hyperparameter (loss weight, temperature, scaling factor, drop/aug probability, sampling/bucket weight, LR multiplier, decode/router threshold):
  1. **First ask: Can it be made differentiable and learned end-to-end during normal training?** (e.g., clamped `nn.Parameter` / log-variance task weights, learnable temperature/scale, soft gate — with stability bounds so it cannot collapse). If YES, make it differentiable rather than hardcoding a static magic number.
  2. **If NOT differentiable** (discrete schedule, optimizer/regularization/data/decode knob): **wire it into our active HPO loop** — either **in-training online HPO** (`--online-hpo-every 1000 --online-hpo-eta 0.35 --online-hpo-arms ...` + `G10` `DeficitJitController` outer-loop re-weighting) OR **post-training decode/threshold HPO** (`EXP-HPO-01..04`). Every flagship training run MUST actively run HPO during and/or after training (record active HPO arms and any newly added differentiable parameters explicitly in `PLAN.md`).
- **Never commit weights, logs >1 MB, or secrets** into `experiments/` — store weights/shards on Hugging Face (`gregoreesmaa/sheet-music-converter-omr`) or `D:\tmp\`, and link them from `PLAN.md` and `OUTCOME.md`.
- **Zero-Prior-Context Handoff Rule (MANDATORY):** Every experiment folder MUST be 100% self-contained so a fresh agent or human with **zero prior conversation context** can walk into `experiments/YYYY-MM-DDTHH-MM-<slug>/`, read `README.md` + `PLAN.md`, and immediately monitor, cancel, resume, evaluate, or take over the run without notice. Always place the experiment's exact launcher script (e.g., `run_modal.py` or `kaggle_kernel/`), exact status/log/resume/eval copy-paste commands, exact live cloud IDs (`app_id`, URL, kernel slug, HF repo paths), and exact baseline numbers directly inside the folder!

---

## 2. Required Files & Exact Templates

### A. `README.md` (Written BEFORE Launch)
Must clearly state:
1. **Experiment ID & Title** (`YYYY-MM-DDTHH-MM-<slug>`)
2. **Status:** `PLANNED` → `RUNNING` → `EVALUATING` → `COMPLETED (PROMOTED | ITERATE | DISCARDED)`
3. **One-Paragraph Summary & Hypothesis:** What single variable is being tested, why we expect it to help, and what baseline it compares against (exact commit SHA + checkpoint path).
4. **Quick Links:** `PLAN.md`, `OUTCOME.md` (once completed), HF repo paths (`checkpoints/<exp_id>/`, `evals/<exp_id>_suite31_hw.json`).

### B. `PLAN.md` (Written BEFORE Launch, Updated with Live Query IDs on Launch)
Must detail ALL of the following:
1. **Platform Chosen & Rationale:** `Modal (L4/A10G/A100)` | `Kaggle (2× T4, FP16-only!)` | `Local RTX 4080 SUPER (BF16)`, plus estimated wall-clock & quota/credit cost.
2. **Identifiers for Follow-Up Queries:**
   - **Modal:** profile (`gregoreesmaa1`), app name, `app_id` (`ap-...`), dashboard URL, Volume name.
   - **Kaggle:** kernel slug (`gregoreesmaa/<slug>`), kernel URL, `kaggle kernels status <slug>` command.
   - **Local:** background `taskId`, log path, `--out-dir` on `D:\tmp\`.
   - **Hugging Face:** `gregoreesmaa/sheet-music-converter-omr` paths for `runs/<exp_id>.json`, `checkpoints/<exp_id>/`, and `evals/<exp_id>_suite31_hw.json`.
3. **Required Training & Eval Data:**
   - Exact manifest(s) / HF `.tar` shard filenames + SHA-256 / sample counts + license confirmation (permissive only; ZERO `CC-BY-NC`).
   - Exact baseline checkpoint (`--init-from` / `--init-encoder-from`).
4. **Exact Launch Command & Hyperparameters:** Full reproducible CLI invocation (zero secrets!).
5. **5-Minute Checkpointing & Remote HF Resume Plan (MANDATORY):**
   - Confirm `--save-every-minutes 5.0` (atomic `.tmp` → `os.replace` for both raw & EMA checkpoints).
   - **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab / Kaggle):** Because Colab `/content` and Kaggle `/kaggle/working` are ephemeral, **every** remote script running `> 15 min` MUST (a) check HF Private Hub (`checkpoints/<exp_id>/`) on startup and automatically resume from the latest saved state/arm/page, and (b) push incremental state (per-arm JSONs, rolling training checkpoints every `10–15 min`, or per-25-page eval tarballs + `SIGTERM`/final flush) to HF Private Hub so a dropped terminal or VM preemption never loses work.
   - Exact resume command if preempted/timed out.
6. **Evaluation Gate & Decision Tree ("What We Do With the Result"):**
   - Exact metric(s) to measure (e.g., `OMR-NorthStar v0.3` `NS Score`, `M_geom`, `CFR_max`, `CDR/ALS/RWP/HWM`, `NC Pass`, `Δ_heur`, plus speed/size if applicable).
   - Concrete **Promote** condition (what gets merged/wired into the next Iter), **Iterate** condition (what follow-up experiment to spawn), and **Discard** condition (when to drop cleanly).
7. **Anti-Whack-a-Mole & Band-Aid Sunset Gate (MANDATORY Before Launching a New `iter`):**
   - List every active **`[WHACK-A-MOLE ESCALATION]`** item from the last `>= 2` NorthStar ledgers / `OUTCOME.md` files (or explicitly record `None`).
   - Confirm the **4-Layer Root-Cause Trace** (Training GT & Sidecars, Loss/Tokenizer/Truncation, Model Architecture & Capacity, Inference/Serializer Interaction) is complete and that the **upstream root-cause fix is baked into this run's data, loss, or architecture** (never launch an `iter` relying on stacked Bucket B/C surface patches).
   - Audit `# TEMPORARY-BAND-AID(root-cause: ..., sunset: <iter>)` tags and the **Band-Aid Sunset Ledger** (`todo.md`): confirm which deprecated Band-Aids from earlier runs can be deleted/undone now or upon NorthStar verification of this run.

### C. `OUTCOME.md` (Written IMMEDIATELY After Results Arrive)
Must record:
1. **Final Status & Verdict:** `PROMOTE` | `ITERATE` | `DISCARD`.
2. **Measured Results Table:** Apples-to-apples comparison against the baseline (never projected numbers — only verified on-disk measurements).
3. **Forensic Observations:** What moved, what regressed, key surprises (linking any `learn-from-suite31` scout findings).
4. **Artifacts & Reproducibility:** Exact final commit SHA, winning checkpoint path (HF &/or `D:\tmp\`), and `suite31_hw` JSON path.
5. **Next Action Taken:** Exact follow-up experiment or code promotion triggered by this outcome.
6. **Platform Learnings Amended:** Note any new quirk/gotcha discovered during the run and confirm it was immediately amended into `cloud-modal/SKILL.md`, `cloud-kaggle/SKILL.md`, or `cloud-huggingface/SKILL.md`.

---

## 3. Mandatory 5-Step Lifecycle & Git Checkpointing

1. **Create & Plan (with Mandatory Pre-Launch Perf & Anti-Whack-a-Mole Gates):** Create `experiments/YYYY-MM-DDTHH-MM-<slug>/` with `README.md` and `PLAN.md`, and add a row to `experiments/README.md` (or keep it current). Complete the **Anti-Whack-a-Mole & Band-Aid Sunset Gate** in `PLAN.md` (Section 2.B.7). **Before launching any flagship `iter` training run (or `>= 4k`-step GPU run), activate `.agents/skills/optimize-training-perf/SKILL.md`**, pass the 20-step perf gate (`GPU util >= 85%`, `data-wait <= 15%`, Windows 4080S `VRAM <= 13.8 GB`) + Parity Gate, and record the measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM in `PLAN.md`.
2. **Commit & Push BEFORE Launch:**
   ```powershell
   git add experiments/YYYY-MM-DDTHH-MM-<slug>/
   git -c user.name="Gregor Eesmaa" -c user.email="6941817+gregoreesmaa@users.noreply.github.com" commit -m "exp(<slug>): add experiment README and PLAN"
   git push origin master
   ```
   *(Standard branch for `sheet-music-converter` is `origin master`; use `origin main` for companion repos so every launched experiment maps to a pushed commit SHA!)*
3. **Launch & Record Query IDs:** Launch the run with `--save-every-minutes 5.0`. If cloud launch returns a new `app_id` / kernel URL, immediately record it in `PLAN.md` (and commit/push).
4. **Mandatory Early Health Check-In (3–5 min after launch):** Within **3–5 minutes** of launching ANY local or cloud experiment, inspect live logs & GPU state (`modal app logs <app_id>`, `kaggle kernels status <slug>`, or `manage_task status` + `nvidia-smi`) to verify:
   - Zero startup/auth/import/OOM crashes or silent hangs.
   - GPU is actively running at expected precision (`BF16` on `cc >= 8`, `FP16` on T4), loss is finite and moving cleanly, and the 5-minute checkpointing loop is healthy.
   - Catching a broken run at minute 3 saves hours of wasted GPU quota!
5. **On Completion — Activate `experiment-finished` Skill Immediately:** Whenever ANY local or cloud experiment finishes, follow `.agents/skills/experiment-finished/SKILL.md`:
   - Pull & verify artifacts (`evals/<exp_id>.json`, `runs/<exp_id>.json`, checkpoints) and verify remote VMs are stopped (zero idle burn).
   - **Scrutinize results** (`## Scrutiny & Anomaly Check`) — never trust numbers blindly (check truncated `max_len`, silent FP32/CPU fallback, NaNs, domain asymmetry, missing keys).
   - Write `experiments/YYYY-MM-DDTHH-MM-<slug>/OUTCOME.md` with clear verdict (`PROMOTE` / `ITERATE` / `DISCARD`) and amend relevant provider skills immediately with any new empirical learnings.
   - **Mandatory `ITERATE` Continuation Rule:** Whenever the verdict is **`ITERATE`**, **ALWAYS immediately formulate, implement, and queue a follow-up experiment** (`depends_on: ["<this_exp_id>"]`) directly targeting the diagnosed bottleneck/asymmetry — never leave an `ITERATE` verdict dangling without a queued successor!
6. **DAG Dependency-Chain Scheduling (Never Wave Barriers):** Think of queued experiments as a **DAG of dependency chains (`depends_on: [...]`)**, NOT rigid waves. As soon as all of an experiment's predecessors have finished (`COMPLETED` locally or on HF `evals/`), it is immediately eligible to launch on the next free GPU slot.
7. **Commit & Push:**
   ```powershell
   git add experiments/ .agents/skills/
   git -c user.name="Gregor Eesmaa" -c user.email="6941817+gregoreesmaa@users.noreply.github.com" commit -m "exp(<slug>): record OUTCOME, skill updates, and follow-up DAG experiment"
   git push origin master
   ```

---

## 4. Empirical Learnings & Gotchas

- **Short-proxy EMA lag trap (`2026-11-26`, Exp 4 `ablation-muon-vs-adamw`):** Using `--gpu-ema-decay 0.997 --gpu-ema-every 5` on short from-scratch proxy runs (`<= 1,500` steps) yields only `<= 300` EMA updates, leaving `0.997^240 = 48.6%` of the EMA checkpoint at random step-0 initialization (which collapsed `AdamW` EMA `token_f1` from `0.3609` RAW to `0.0865` EMA). For short proxy runs (`<= 2,000` steps), use `--gpu-ema-decay 0.99 --gpu-ema-every 1` (at `1,200` steps `0.99^1200 = 5.8e-6`) and ALWAYS compare both RAW and EMA checkpoints in `## Scrutiny & Anomaly Check`.

- **[2026-11-30] Eval harness honesty gotchas:** (1) `assembly-serialize bekern2musicxml --out` takes a DIRECTORY plus `--stem`; passing a file path makes it create a dir, `is_file()` is False and the pipeline silently uses the Python fallback converter (Iter15 64k NorthStar 9.65 vs true 31.35; old-watcher 1k-8k NS values are artifacts). Always report/assert `rust_pages == n_pages` in the NS report. (2) NC (negative-control) gate counts missing prediction files as PASS — treat as INCONCLUSIVE. (3) Compare NorthStar only on the same benchmark pack version (1.0.0 dev-v1 vs 0.2.0-local-pack differ by ~3 points) and the same resolution. (4) Proxy PROMOTEs (800-4k steps, 1 seed) must be re-checked at full scale before being treated as flagship evidence; HW sampling ratios need a rep-cap given tiny real-HW pools. (5) A/B claims must change one factor: cold-vs-warm start and a bug fix cannot be separated by comparing two different runs.
- **[2026-12-05] Windows disk layout & cuDNN guard:** `C:\Users\grego\projects` is mounted on `D:` while `C:` holds Windows' dynamic `pagefile.sys` — keep `TMP`/`TEMP` (and all scratch/shard staging) on `D:\tmp` so temp spills never starve `C:` or `pagefile.sys`. Always verify `--no-cudnn` + NCHW on Windows local runs (`train_uni_v2.py` now enforces this guard automatically).
