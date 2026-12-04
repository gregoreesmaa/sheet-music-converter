# PLAN — EXP-U12: Multi-Angle Piecewise DP-Radon + Neural-Consensus Structural Aux & Hard Negative Mining (`2026-12-04T03-45-exp-u12-dp-radon-struct-aux-hard-neg`)

- **Experiment ID:** `EXP-U12` (`2026-12-04T03-45-exp-u12-dp-radon-struct-aux-hard-neg`)
- **Tier:** Tier 4 — Safe Visual SSL & Structural Aux (**CPU extraction READY NOW**)
- **Status:** `PLANNED (READY — CPU Extraction)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** Commercial-allowlist unlabeled archival HW pool (`rism_hw` + `mega_corpus_200gb` archival folios incl. title/prose/blank-stave pages); `iter23_s2` for training integration

## 1. Hypothesis & Mechanism

A primary cause of catastrophic failure (`CFR_HWM`) on real historical manuscripts is **structural mis-segmentation**: curved/warped 18c–19c staves cause `4→3` staff drops, missed bottom systems, or `InkTokenRouter` dropping faint staff bands; meanwhile, archival title pages, prose prefaces, and ruled blank-stave folios are the hardest false-positive traps for `NMHR`. **EXP-U12** fixes both using **0 note labels**:
1. **Multi-Angle Piecewise DP-Radon + Neural-Consensus Structural Aux (`1.5 h` CPU extraction):** Run a deterministic multi-angle piecewise Dynamic-Programming Radon transform across unlabeled archival HW pages to trace curved 5-line staves, cross-checked against frozen `staff_unet2d` / `UniOMR` `sys_y` consensus. Export high-confidence pixel/band pseudo-labels for **`staff_seg`**, **`sys_count`**, and **`InkTokenRouter` staff-band recall (`>= 95%` target)** — requiring **zero symbolic note labels** and adding **`< 3%` training overhead**.
2. **Contrastive Hard Unlabeled Negative / Confounder Mining:** Automatically mine **`~500` real archival hard negatives** (title pages, text/prose prefaces, engraved borders, ruled blank-stave manuscript paper, cover bindings) from `mega_corpus_200gb` where DP-Radon finds `0` notation ink or `0` populated staves, verify via fast visual QA, and inject them into the `neg_control` (`2.0%`) training bucket to lock **`NMHR = 0.0%`** on NorthStar v0.2 (`4/4`) and v0.3 (`24/24`).

**Expected Impact:** Cuts `4→3` staff drops by **`40–60%`**, boosts `InkTokenRouter` staff-band recall `>= 95%`, and locks **`NMHR = 0.0%`** across all 24 NorthStar v0.3 negative controls.

## 2. Platform Chosen & Rationale

- **Phase 0 (CPU Extraction + Hard Negative Mining):** **Local CPU** (Ryzen 7 7800X3D, 12 workers, `~1.5 h`, `$0`, `0 CU`).
- **Phase 1 (Aux Head Training Integration):** **Local RTX 4080 SUPER / Colab A100** (`< 3%` compute overhead inside `iter24` or standalone `2k`-step A/B proxy, `~1.5 h` A100 / `~3 h` 4080S).

## 3. Identifiers for Follow-Up Queries

- **Local Extraction Dir:** `D:\tmp\exp-u12-dp-radon-struct\`
  - Structural aux labels: `D:\tmp\exp-u12-dp-radon-struct\struct_aux_manifest.jsonl`
  - Mined hard negatives: `D:\tmp\exp-u12-dp-radon-struct\hard_negatives_500.jsonl`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u12-dp-radon-struct-aux-hard-neg.json`
  - Dataset shards: `datasets/exp_u12/struct_aux_and_hard_neg_v1.tar`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u12-dp-radon-struct-aux-hard-neg_eval.json`

## 4. Required Data & License Compliance

- **Unlabeled Archival HW Pool:** `5,707` RISM HW pages + `mega_corpus_200gb` commercial-allowlist archives (including full-book frontmatter/endmatter for genuine hard negatives; **ZERO** `CC-BY-NC`, **ZERO** BnF Gallica, **ZERO** `suite31`/`NorthStar` eval overlap).
- **Baseline Checkpoint (Phase 1 A/B):** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`.

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 0 (1.5h Local CPU): Multi-angle piecewise DP-Radon + neural-consensus + 500 hard negatives
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u12_dp_radon_extract.py `
  --in-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --consensus-ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --angles-deg -8,-4,-2,0,2,4,8 --piecewise-strips 6 `
  --min-consensus-iou 0.75 `
  --target-hard-negs 500 `
  --workers 12 --save-every-minutes 5.0 `
  --out-dir D:\tmp\exp-u12-dp-radon-struct

# Phase 1: Train with <3% overhead structural aux + mined real archival hard negatives
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --struct-aux-manifest D:\tmp\exp-u12-dp-radon-struct\struct_aux_manifest.jsonl `
  --hard-neg-manifest D:\tmp\exp-u12-dp-radon-struct\hard_negatives_500.jsonl `
  --struct-aux-weight 0.15 --router-staff-recall-weight 0.10 `
  --steps 2500 --no-cudnn --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u12-struct-aux
```

## 6. 5-Minute Checkpointing & Resume Plan

- Phase 0 saves per-page structural masks & mined hard-negative metadata atomically (`*.tmp` → `os.replace`) every `5.0 min` and supports `--resume`.
- Phase 1 uses `--save-every-minutes 5.0` atomic saves + HF rolling sync on Colab.

## 7. Evaluation Gate & Decision Tree

- **Phase 0 Extraction QA Gate:** Eyeball 30 random DP-Radon structural overlays (`>= 95%` accurate staff-count & band coverage) and 50 random mined hard negatives (`100%` confirmed non-notation / zero accidental music pages so we never train false abstention!).
- **PROMOTE (Phase 1):** `4→3` staff-drop count decreases `>= 40%` on `suite31_hw` + NorthStar HWM, `InkTokenRouter` staff-band recall `>= 95%`, `NMHR = 0.0%` (`4/4` v0.2 & `24/24` v0.3 NC PASS), and training overhead `< 3%` → permanently merge structural aux + hard-negative shard into `iter24`.
- **ITERATE:** Hard negatives pass `24/24` NC but staff-drop reduction is `15–39%` → promote hard negatives immediately and raise `sys_count` / `router-staff-recall-weight` (`0.10 -> 0.25`).
- **DISCARD:** DP-Radon consensus accepts `< 20%` of archival pages OR structural aux adds `> 5%` overhead with `< 10%` staff-drop reduction → keep only the verified 500 hard negatives and drop DP-Radon aux.
