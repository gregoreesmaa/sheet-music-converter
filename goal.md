# Session Goal — System-Level Hybrid OMR Decoder at 10× Sheetly (Active)

Earn our way from `0.356` photo strict-F1 to **surpassing Sheetly 10× in all metrics except time-per-page**, on the 31-piece head-to-head benchmark (`suite31` clean + photo) and the frozen `gate20` benchmark. 10× means 10× error reduction on every bounded accuracy metric (error complement ÷ 10), and Sheetly's baseline ÷ 10 on unbounded effort metrics:
- **End state (Gate D):** `suite31` photo **`Strict-F1 >= 0.9973`** (≤0.27% error vs Sheetly's 2.7%) and clean **`>= 0.9974`** (vs Sheetly's `0.974`); mean **`OMR-NED <= 0.0185`** (vs Sheetly's `0.185`); **median fixes/page `= 0`, mean `<= 0.60`, max `<= 3`** (Sheetly: median ~2, mean ~5.8, max 47 — ours are residual errors in shipped output, NOT human corrections: no human ever reviews); **measure-exact rate `>= 0.988`** (≤7 non-exact measures of ~580); usable rate `31/31` with **zero skipped pages** (the 2/31 grouping-ambiguous skips score as `0.0` until fixed, never excluded).
- **Time-per-page is explicitly NOT a 10× target** (bound, not race): fast path `<= 0.50 s/page` GPU, verifier ceiling `<= 2.0 s/page` median and `<= 5.0 s/page` p95 — reserving ~1.5 s/page of compute for closed-loop visual re-decoding without hurting interactive UX.

---

## Gates (Strictly in Order — No Skipping Rungs)

1. **Gate 1 — Frozen Benchmark, Bug-Free Pretrained Trunk & Crop-Parity Data Lock:**
   - Frozen ≥20-page held-out gate (`data-gen/score-corpus/gate20/`, `dev-12` open / `test-8` sealed single pre-registered run; `gate_manifest.json` SHA-256 `68a0b070277bda6b2e8fd89565fa8dc3952ac1fb29e25e5403c3d78bc4ed18eb`).
   - Permanent in-tree staging of the 31-piece Sheetly benchmark (`data-gen/score-corpus/suite31/`, copied from `%TEMP%\sheetly`, `%TEMP%\omrleg`, `%TEMP%\ours`, `%TEMP%\oursph` so a temp cleanup never deletes the benchmark).
   - Tight system-crop parity (`[y1 - 2.5*space, y2 + 2.5*space]`, `[x1 - 1.5*space, x2 + 1.5*space]`) enforced identically across `build_sys_data.py` and `build_gate20_sys_dev.py`, plus 1–4 staff coverage (including non-excluded `OpenScore-StringQuartets` `sq*` with alto clef `clef-C-3`).
   - Verified `timm` ConvNeXt-Tiny pretrained weight transfer including all 18 `LayerScale` (`gamma` → `layer_scale`) vectors (`178/178` tensors loaded, `0` skipped, `0.0` forward diff vs `timm`).

2. **Gate A — Architecture & Stitch Falsification (photo `>= 0.55`, clean `>= 0.75`, `31/31` scored):** proves the 4x8 stride + dense aux + coordinate supervision bundle (`S13-warm` from S10 with the Step-0 coordinate patch, not cold start) beats 8x16 when properly warm-started and trained to parity, AND that the page stitcher/grouper scores all `31/31` pieces without dropping mid-page headers or skipping the 2 grouping-ambiguous pieces (they score `0.0` until fixed, never excluded).
3. **Gate B — Clean Visual & Representation Ceiling (`suite31` clean `>= 0.96`, photo `>= 0.88`, `gate20` degraded `>= 0.90`):** separates notation reading & corpus coverage from photo optics. Until clean `suite31` exceeds `0.96`, tuning photo degradations is vanity — the reader/pipeline cannot transcribe clean notation across all 31 styles. Per-stratum floors (every suite31 + gate20 piece tagged solo-piano / lieder-vocal / chamber-quartet / folk-repeats-irregular / large-ensemble-5plus): every stratum clean mean >= 0.935, no single piece clean < 0.900 — a stratum below 0.935 diagnoses a deterministic pipeline/grammar bug to fix in code before spending GPU-days on Gate C.
4. **Gate C — Verifier-Entry Base Reader (open-loop `F1 >= 0.990`, `OMR-NED <= 0.05`, top-4 lattice oracle `>= 0.998`):** the base measure reader already beats Sheetly ~3x on its own and places the true measure sequence inside the top-4 beam lattice ≥99.8% of the time, giving the closed-loop verifier actionable candidates. Replaces old Gate 5 (`> 0.975`) as a standalone phase: a `0.975` open-loop reader cannot be pushed to 10x by test-time selection (S6/S7/S15 falsified that family). Per-stratum floors: every stratum photo mean >= 0.985 and top-4 lattice oracle >= 0.995 — if the true measure of an 11/8 folk bar or dense piano bar is not in the top-4 candidates >= 99.5% of the time, the closed-loop verifier cannot recover it.
5. **Gate D — 10x Sheetly End-State:** the End-state numbers above (`F1 >= 0.9973 / 0.9974`, `NED <= 0.0185`, fixes median `0` / mean `<= 0.60` / max `<= 3`, `31/31` valid `.mscz`, time bounds) via closed-loop `HeatNet` visual measure verification + measure-atomic UI lattice + end-to-end Rust orchestrator. Per-stratum & worst-piece floors: every stratum >= 0.995, every piece fixes/page <= 3 (residual errors, zero human review — the p95 time budget funds auto-repair passes), `31/31` valid `.mscz` — no stratum left behind, fully autonomous output.

---

## Standing Rules for This Goal

- **Bite-Sized, Sequential Execution:** Complete one task at a time in exact order in [`todo.md`](todo.md). Every task has an exact file list, exact code changes, a single verification command, and an objective pass criterion. Never mark `[x]` until the verification command exits `0`.
- **Version Control First:** Commit each verified task (`git add <named-files> && git commit -m "Complete TX.Y: ..."`) before starting the next task or launching a long training run. Never stage or delete unrelated untracked/cache files without explicit user confirmation.
- **Never Guess Synthetic Labels with a Detector:** Training system/measure supervision must come deterministically from the engraver/renderer (`big500-symbox`, `system-breaks`, reprojection), never from classical barline heuristics.
- **No Static Unrectified 1D Column Collapse:** Do NOT replace `MvdNet.proj` with a static `Conv2d(768, d, (32, 1))` on unrectified strips (all 5 expert subagents proved this destroys multi-staff polyphonic pitch selection). Preserve 2D vertical resolution `(H/8 = 32)` on unrectified strips, or apply vertical pooling only after Canonical Multi-Staff Slot Rectification (`T2.1`).
- **Metric & Domain Hygiene:** Always report `clean` and `degraded` accuracy/gaps **separately** (never pool `clean + degraded` 50/50 when evaluating a single-domain or mixed checkpoint). Use true standardized white paper (`train.WHITE`) and `swap_other_strip` baselines for grounding probes.
- **Licenses Stay Permissive (MIT/BSD/Apache):** No AGPL/GPL dependencies in the inference or training path.

---

## Current Position (2026-11-19 — 10×-Sheetly Track; Gates A–D)

- **Earlier history (verified, see [`progress.md`](progress.md)):** S10 PASSED (photo F1 0.356); S16 DROPPED (no printing); S13-cold FAIL-at-bar (step budget); Step 0a/0b + Step 1 fixes committed (`b3a7ea`, `a77536b`, `1511d5e`); 10x source survey + legal triage done (PDMX/OpenEWLD/Norbeck C-usable, MUSCIMA-NC quarantined).
- **Gate-A run:** warm-started from ckpt-8000, currently at **eval step 18500/22000** (30k total), loss ~0.52, TER ~0.058, ckpts banked through ckpt-16500. Run dir `D:/tmp/t32s13gateA/`, logs `D:/tmp/t32s13gateA_sup*.log`, eval record `D:/tmp/t32s13gateA/eval_log.jsonl`. Resume template: D:\ `.venv` python + `tmp-train/mvd/train_supervise.py --tries 20 --cooldown 60 --stop-file D:/tmp/t32s13gateA/STOP -- <train args> --resume` (full arg list in progress.md 2026-11-19 entries).
- **Operator owns the GPU stacks — DO NOT launch, kill, or duplicate training processes.** Two supervisor+worker pairs run the same config (one D:\ checkout, one C:\ checkout); supervisors self-heal across GPU resets (observed attempt 7/20). Monitor only: eval_log tail, ckpt arrival, worker CPU growth.
- **10x corpus renders COMPLETE:** PDMX 36,607 PNGs / 13,370 stems in `D:/tmp/corpus10x/pdmx/renders/` (+ per-stem `.musicxml`); OpenEWLD 502 files → 671 PNGs (`D:/tmp/corpus10x/openewld/renders/`); Norbeck 3,128 tunes converted, quarantined NC (`D:/tmp/corpus10x-NC/norbeck/musicxml_partial/`); quota subset `D:/tmp/corpus10x/pdmx/subset_quota.json` (8,000 files, all floors verified) with recipe `D:/tmp/corpus10x/pdmx/quota_recipe.json`. Committed: `43ba7ea` (require-backend), `fbf06d4` (hand-ink `--fraction` + design doc + session state).
- **Decisions in force:** hand-ink ≤20% of composed files biased to folk strata (binary flag exists, tested 7/7); reduced augmentation (no x3 degrade per page — variant count TBD at composition); MUSCIMA stays NC-quarantined; no technical GPU cap exists (no MPS, no admin power limit) — training advances only in real idle windows or under operator launches.

## Handoff — How To Continue (read [`todo.md`](todo.md) + [`progress.md`](progress.md) first)

1. Check Gate-A: `eval_log.jsonl` tail (expect advancing past 18500), newest `ckpt-*.pt`, worker CPU growth. If frozen with no operator activity and GPU idle, relaunch via the resume template above; if operator stacks are alive, touch nothing.
2. At 30k total, run the binding sys-dev gate eval (photo bar `>= 0.55`): `tmp-train/mvd/eval_sys_gate.py` on the final ckpt → verdict PASS or documented KILL in progress.md.
3. Compose the quota-sampled corpus (subset_quota.json + OpenEWLD; hand-ink ≤20% folk-biased via `--fraction`; reduced degrade variants) → launch the corpus-trained next run.
4. Then Gates B→C→D per the gate list above; theory/deviation quantification + verifier/S18 as queued in todo.md.
5. Keep `progress.md` current on every verified result; commit named files only (never `.gitignore`, never stray probe JSONs); full suite green before finishing.
