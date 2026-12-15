---
name: test-in-cloud
description: >-
  Master round-robin & DAG cloud experimentation orchestrator and ground rules for
  sheet-music-converter across Google Colab (L4/A100), Modal (L4/A10G/A100),
  Kaggle (2x T4), Local RTX 4080 SUPER, and Hugging Face Private Dataset Hub.
  Activate whenever planning, dispatching, monitoring, or resuming cloud OMR
  training, ablations, data prep, or OOD evaluation runs.
---

# Test in Cloud — Master Multi-Provider DAG Orchestration & Ground Rules

**Trigger:** Activate this skill whenever dispatching or resuming any OMR training run, proxy ablation, or data job on cloud GPUs (`Colab` / `Modal` / `Kaggle`) or coordinating parallel runs alongside the local `RTX 4080 SUPER`. Always pair with the provider-specific skill (`cloud-colab`, `cloud-modal`, `cloud-kaggle`, `cloud-huggingface`), `running-an-experiment`, and `experiment-finished` (plus `learn-from-suite31` after `suite31_hw` evals).

---

## Ground Rules for Using Our Models in Cloud (Non-Negotiable)

1. **Isolation (1 Variable per Trial):**
   - Every cloud trial tests **ONE** hypothesis against an exact baseline commit SHA (`git rev-parse HEAD`).
   - Commit and push all code changes **before** launching any cloud run (using `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>`).
   - Never bundle 3 unrelated changes into one cloud ablation — if it regresses or wins, you must know why.

2. **Budget & Duration Discipline:**
   - **Proxy ablations:** `2k–4k` steps (~15–30 min on Colab `L4`/`A100`, or Modal `L4`/`A10G` burst standby if explicitly needed). Use these to kill bad ideas cheaply before committing overnight compute.
   - **Full runs:** `8k–36k` steps (Colab `H100 > A100 > Local RTX 4080 SUPER` fallback race; Kaggle `2× T4` FP16 for background decoding/eval/data prep).
   - Always pass `--save-every-minutes 5.0` locally and sync rolling checkpoints to Hugging Face every 15–30 min (and on clean exit / SIGTERM) so spot preemptions or timeouts lose `<= 5–15 min` of GPU work.

3. **Mandatory `suite31_hw` Eval Gate:**
   - Every cloud trial **must** be evaluated on **`suite31_hw`** (`45` pieces, `90` pages via `suite31_hw_manifest.json` — never the legacy 31-piece printed-only manifest).
   - Upload the resulting JSON report to HF `evals/<run_id>_suite31_hw.json` before promoting any change or launching a follow-up trial.
   - Immediately run `learn-from-suite31` on the uploaded report.

4. **Security & License Hygiene:**
   - **NEVER** hardcode or echo API tokens in scripts, configs, git commits, HF datasets, or stdout logs.
   - Always read credentials from local/secret stores: `~/.cache/huggingface/token` (or `HF_TOKEN` secret), `~/.modal.toml`, `~/.secrets/kaggle-token.txt` / `~/.kaggle/access_token`.
   - **Strictly permissive data only** (CC0 / Public Domain / CC-BY / MIT / BSD / Apache). NEVER upload or train on quarantined sources: `cvc-muscima` (`CC-BY-NC`), `debussy-omr` / BnF Gallica (non-commercial ToS — internal eval-only), unverified `openewld` (EU life+70 copyright risk), `DoReMi` (non-commercial / unverified), `rism-pdm-hw-intl` (unaligned opening-staff incipits), or `hw-sim-train-v03-clean/stage2_strips` (barline-corrupted strips).

5. **Living Skill Amendment Rule (MANDATORY):**
   - Whenever **ANY** agent discovers a new platform quirk, CLI flag change, quota ceiling, GPU dtype gotcha, rate limit, or failure mode on Colab, Modal, Kaggle, or Hugging Face, **IMMEDIATELY amend that provider's `SKILL.md`** under `## Empirical Learnings & Gotchas` before moving on.
   - Do not leave hard-won cloud debugging lessons buried in chat logs.

6. **Hyperparameter Discipline Rule (Differentiable-First or Active HPO — MANDATORY):**
   - Whenever adding a hyperparameter to any local or cloud training/eval recipe, first ask whether it can be made **differentiable** (bounded `nn.Parameter` learned end-to-end in training).
   - If not differentiable, wire it into **online in-training HPO** (`--online-hpo-every` / `--online-hpo-arms` / `DeficitJitController`) and/or **post-training HPO** (`EXP-HPO-01..04`) so HPO runs diligently during or after every flagship training session.

---

## Round-Robin Compute Pool & Routing Table

All compute providers pull identical sharded datasets/manifests from and push checkpoints/evals back to **Hugging Face Private Dataset Hub** (`<user>/sheet-music-converter-omr`).

| Provider | Free / Cost | Hardware & Precision | Best Workload | Avoid For |
|---|---|---|---|---|
| **Google Colab** (`cloud-colab`) | `~2,426 CU` Pro+ pool (`~2.33 CU/hr` on `L4`, `~11–13` on `A100`, `~15–18` on `H100`) | `H100` (80 GB) / `A100` (40 GB) / `L4` (24 GB) — **BF16 native**, `torch 2.14.1+cu130` pre-installed | Flagship Iter training (`H100 > A100 > Local` fallback race), RLVR (`EXP-L1`/`EXP-L2`), overnight DAG runner (`run_queue_colab.py --max-parallel 2`), `15–60 min` BF16 ablations, fast Rust+ONNX builds | Leaving named sessions idle (ALWAYS `colab stop -s <name>` in `finally`); large `colab upload` of `.pt` files; `--channels-last` |
| **Modal** (`cloud-modal`) | `$30/mo` free credit *(burst standby / opt-in only; DO NOT USE for flagship Iter training)* | `L4` (24 GB), `A10G` (24 GB), `A100` (40/80 GB), `H100` (80 GB) — **BF16 native** | Burst spillover when Colab hits the `CU < 300` guard or suffers `>45 min` preemption, or when explicitly requested by user | Flagship Iter training (use Colab `H100 > A100 > Local` instead); burning `$30/mo` on jobs that fit on Colab/Kaggle/Local |
| **Kaggle** (`cloud-kaggle`) | `30 hrs/wk` free (`2× T4`, refreshes weekly; cap at `28h/30h`) | `2× T4` (14.56 GiB × 2, Turing SM 7.5) — **FP16/FP32 ONLY (NO native BF16!)**, HF auth via private dataset `gregoreesmaa/omr-hf-auth` | Cooperative parallel DAG worker (`run_queue_kaggle.py --max-parallel 2`, tail-first) for T4/FP16-safe eval, decoding, TTA, pseudo-label waves & CPU data prep (`0` GPU burn) | Anything requiring `--bf16` or >20 GB `/kaggle/working` disk (unpack to `/tmp`) |
| **Local RTX 4080 SUPER** | `~$0.05/hr` electricity | `1× 4080 SUPER` (16 GB, Ada SM 8.9) — **BF16 native** (`--no-cudnn`, NCHW, `VRAM <= 13.8 GB`) | Immediate local start during Colab fallback race, short local ablations, and fast interactive `suite31_hw` + NorthStar v0.2 OOD evals | Parallel 4-way hyperparameter sweeps |
| **Hugging Face Hub** (`cloud-huggingface`) | `$0` private dataset storage & bandwidth (`100 GB` cap) | Private Dataset Repo (`datasets/`, `manifests/`, `checkpoints/`, `evals/`, `code/`, `runs/`) | Single source of truth for sharded data, code bundles, rolling checkpoints, and `suite31_hw` eval JSONs | Uploading 50k tiny raw PNGs (always tar/zip into 1–2 GB shards) or per-step commits |

---

## Flagship Iter Training Fallback Order (`H100 > A100 > Local RTX 4080 SUPER`) — MANDATORY

All flagship Iter training runs (e.g. `Iter 15`, `Iter 16`, `Iter 17+`) **MUST** follow the **`H100 > A100 > Local RTX 4080 SUPER`** fallback race (NO Modal):

1. **Never wait idle on Colab 503s — start Local immediately:**
   - Launch Local RTX 4080 SUPER immediately (`1280px`, NCHW, `--no-cudnn`, batch 1, VRAM `< 14 GB`, `--save-every-minutes 5.0`) while racing Colab **`H100` + `A100` in parallel** via `tmp-train/mvd/run_colab_iter.py --race-h100-a100 --local-bridge-dir <local_out_dir>`.
2. **If `H100` provisions first:**
   - Flush local `latest/` (`uni_omr_v2_latest.pt`, `uni_omr_v2_ema_latest.pt`, `train_log.json`, `run_state.json`) to HF `checkpoints/<run_tag>/latest/`.
   - Stop the local training process cleanly via `<local_out_dir>/TRAINING.pid` and remove `D:\tmp\GPU_LOCK_TRAINING` (only AFTER Colab provisions and the HF flush succeeds!).
   - Cancel the `A100` poller (and stop any `A100` session if it simultaneously allocated) and resume on `H100` from HF `latest/`.
3. **If `A100` provisions first (10-minute `H100` upgrade window):**
   - Flush local `latest/` to HF `checkpoints/<run_tag>/latest/`, stop local cleanly, and start training immediately on `A100` while continuing to poll **`H100`** for a **10-minute (`600s`) upgrade window**.
   - If `H100` provisions within the 10-minute window: trigger a clean `A100` flush to HF `latest/`, stop the `A100` session, and seamlessly resume on `H100` from HF `latest/`.
   - If `H100` does not provision within 10 minutes: stop polling `H100` and let `A100` run uninterrupted (re-racing `H100 + A100` on any subsequent auto-resume segment).
4. **Respect the 2-session Colab cap:**
   - Check `colab ls` before racing. If the overnight DAG queue holds 1 slot, the flagship Iter race uses the 2nd slot (stopping any losing session immediately). If 2 Colab slots are already full, stay on Local RTX 4080 SUPER and retry on backoff until a slot frees.
5. **Mandatory Colab & HF hygiene:**
   - **Strict `H100 -> A100` ONLY** for flagship Iter training & RLVR (**NO Modal**).
   - **NEVER use `colab upload` for large `.pt` checkpoints** — always restore from HF `checkpoints/<run_tag>/latest/` (or `--init-hf-path`).
   - **ALWAYS disable `--torch-compile` (`--torch-compile=false`) and strip `--channels-last`** on Colab `A100`/`H100` (causes fused-Adam resume crash and `>13m` step-1 Inductor stalls; enforced by `iter_recipe.py`).
   - **Warm-A100 hot-swap (`-ReuseExistingSession`):** Reuse an active A100 session via `-ReuseExistingSession` for sequential runs to eliminate 503 provisioning waits (proven on `EXP-L5 -> EXP-Z1`).
   - **RLVR step cap:** Default RLVR runs to **`400` steps** max (4/4 runs `EXP-L1/L2/L2b/L3` empirically peaked at `400` steps).
   - **ALWAYS run `hf_prune.py --apply --loop`** (`--prune-loop` in `run_colab_iter.py`) so overwritten rolling `latest/` LFS versions never push the private HF repo toward its 100 GB storage cap.
   - **Kaggle `QUEUED` dataset-wedge escape:** If attaching a newly-created Kaggle dataset wedges a GPU kernel in `QUEUED` indefinitely, wait for dataset replication (`ready`) and launch under a **fresh kernel slug** (e.g. `Wave 11b` jumped to `RUNNING` in `~3 s`).

---

## Cooperative Multi-Provider DAG Scheduling (No Wave Barriers!)

**Think in dependency chains (`depends_on`), NEVER waves.** Any experiment whose `depends_on` predecessors are all satisfied (`COMPLETED` in `queue.json`, local `OUTCOME.md`, or `evals/<dep>.json` on HF) may start immediately on any compatible provider:

1. **Shared queue & atomic locking:** All overnight/follow-up experiments live in `experiments/overnight_queue/queue.json`. Workers coordinate via an atomic `.queue.lock` file + `tmp + os.replace` writes AND check HF `evals/<exp_id>.json` before launching (auto-skipping already-completed jobs).
2. **Opposite-end multi-provider fan-out:**
   - `run_queue_colab.py --max-parallel 2` works **front-to-back** across all BF16 `L4` jobs (with 60s `[WAIT-SLOT]` retry on Colab's 2-L4 cap).
   - `run_queue_kaggle.py --max-parallel 2` works **tail-first (`--order reverse`)** across T4/FP16-safe jobs (with 60s `[WAIT-SLOT]` retry on Kaggle's 2-GPU cap and `title == slug` `omr-ov-XX` metadata).
3. **Mandatory `experiment-finished` loop:** Whenever any cloud/local job finishes, immediately run `experiment-finished` (pull HF JSON, scrutinize, write `OUTCOME.md`, amend provider skills, and on **`ITERATE`** immediately formulate, implement, and append a follow-up experiment with `depends_on: [<parent_id>]` to `queue.json`).

---

## Round-Robin Dispatch & State Tracking Protocol

To guarantee that **no two providers duplicate the same trial** and that **preempted/timed-out trials seamlessly resume on the next available provider**, coordinate every cloud run through a lightweight JSON ledger in HF `runs/<run_id>.json`:

```json
{
  "run_id": "v2-ablation-muon-lr3e4",
  "commit_sha": "abc1234def5678",
  "baseline_run": "uni-omr-iter6-clean",
  "hypothesis": "Switch decoder linear layers to Muon lr=3e-4 (1 variable vs AdamW baseline)",
  "status": "running",
  "provider": "modal-l4",
  "precision": "bf16",
  "target_steps": 4000,
  "current_step": 1500,
  "last_ckpt": "checkpoints/v2-ablation-muon-lr3e4/latest.pt",
  "eval_path": null,
  "updated_at": "2026-11-25T22:30:00Z",
  "notes": ""
}
```

### Status State Machine

`queued` → `running` → (`preempted` → `running` on next provider) → `trained` → `evaluated` → `promoted` | `rejected`

### Round-Robin Scheduling Rules

1. **Before dispatching**, pull `runs/*.json` from HF and check `colab ls` / `colab usage` to verify active trials and remaining budgets (Colab CU pool, Kaggle `30 hrs/wk`, Local GPU busy/idle, Modal `$30/mo` burst standby).
2. **Assign by fit & availability:**
   - Need BF16 flagship training, RLVR, or fast proxy feedback → **Google Colab** (`H100 > A100 > L4`, respecting the 2-session cap and `CU >= 300` guard; Modal `L4`/`A10G`/`A100` burst standby only if Colab is blocked/low-CU or explicitly requested).
   - Need multi-hour background throughput and workload runs cleanly in `--fp16` (or CPU-only data gen) → **Kaggle** (`2× T4` up to `28h/30h` cap, or Kaggle CPU).
   - Need immediate fallback-race start, short local ablation, or quick `suite31_hw`/NorthStar OOD eval → **Local RTX 4080 SUPER**.
3. **Claim before start:** Write/update `runs/<run_id>.json` with `"status": "running"` and `"provider": "<provider>"` before starting training.
4. **Preemption / Timeout Handoff:**
   - If a Colab, Kaggle 12h kernel, or Modal run stops before `target_steps`, its exit handler uploads `latest.pt` and updates `runs/<run_id>.json` (`status: "preempted"`, `current_step`, `last_ckpt`).
   - Any other BF16-capable provider (e.g., Colab, Local, or Modal) can resume from `last_ckpt` — **except** do not resume a BF16 optimizer state into Kaggle FP16 `GradScaler` without verifying precision compatibility.
5. **Completion & Eval:**
   - Once `current_step >= target_steps`, set `status: "trained"`, run `suite31_hw` (on the same GPU if time remains, or on Local 4080 SUPER), upload `evals/<run_id>_suite31_hw.json`, set `status: "evaluated"`, and invoke `learn-from-suite31`.

---

## Standard Cloud Trial Checklist

1. **Code checkpoint:** Run unit tests locally, `git commit` + `git push`, record `git rev-parse HEAD`.
2. **Data sync:** Confirm required dataset shards (`datasets/*.tar`) and manifest (`manifests/*.jsonl`) exist on HF (`cloud-huggingface`).
3. **Register run:** Create `runs/<run_id>.json` with single-variable `hypothesis` and `commit_sha`.
4. **Launch:** Dispatch via `cloud-colab` (`run_colab_iter.py` / `colab run`), `cloud-kaggle` (`kaggle kernels push`), or `cloud-modal` (`modal run --detach`, burst standby / opt-in only).
5. **Monitor & collect:** Check logs/status without tight polling; fetch `evals/<run_id>_suite31_hw.json` once done.
6. **Learn & amend:** Run `learn-from-suite31`, update `progress.md`, and immediately log any new cloud quirks in the relevant provider `SKILL.md`.
