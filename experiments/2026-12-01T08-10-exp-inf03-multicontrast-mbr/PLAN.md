# PLAN — `2026-12-01T08-10-exp-inf03-multicontrast-mbr` (`EXP-INF-03`)

## 1. Platform Chosen & Rationale
- **Primary:** **Kaggle `2× T4` (FP16 ONLY — `amp_dtype = torch.float16`, NEVER `--bf16`!)** — full `30.00h/wk` free GPU quota verified ACTIVE (`omr-dec1-gpu-probe` returned `KAGGLE_DEC1_OK cuda=True count=2 Tesla T4`). Pure inference/eval sweep (~1.2–2.0 GPU-hr on T4, zero Colab CU / Modal credit cost!).
- **Alternative:** Local RTX 4080 SUPER (`BF16, --no-cudnn`, `~1.2 GPU-hr`) once local GPU is free.

## 2. Identifiers for Follow-Up Queries
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-inf03-mbr` (`title == slug`, `"is_private": true`, `"enable_gpu": true`, `"enable_internet": true`, `"dataset_sources": ["gregoreesmaa/omr-hf-auth"]`)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-01T08-10-exp-inf03-multicontrast-mbr.json`
  - Eval JSON: `evals/2026-12-01T08-10-exp-inf03-multicontrast-mbr.json`

## 3. Required Eval Data & Checkpoints
- **Checkpoints (loaded via canonical `eval_uni_suite31.load_uni_checkpoint` with hard-assert `len(missing_keys) == 0`):**
  - Primary: `checkpoints/iter16b_s2/step_004000_ema.pt` (or promoted `iter16b_s3` 4k EMA)
  - Optional sub-arm `03b` ensemble partner: `checkpoints/iter16b_fastadapt_ab/step_004000_ema.pt`
- **Benchmarks:** `datasets/suite31_hw_eval.tar` (90 pages) + `datasets/northstar_eval_pack_v02.tar` (117 pages, `rust_pages == n_pages` asserted).

## 4. Exact Code Changes & Launch Command
- **Code prerequisites (`tmp-train/mvd/eval_uni_suite31.py`, `eval_uni_northstar_infer.py`, `test_eval_uni_suite31_v2_tta.py`):**
  1. Add `fsa_logprob_mbr_struct` to `TTA_RERANK_MODES`:
     `score_i = 0.5*fsa + 1.5*mean_logprob + 1.0*mbr_vote - 0.60*|n_sys - round(sys_count_pred)|/max(1,round(sys_count_pred)) - 0.80*max(0, rest_bar_frac - 0.30) - 0.50*int(trunc or loop)`
  2. Add `--tta-views` (5 views: `V0` autocrop@1536, `V1` autocrop@1792, `V2` sepia_clahe(2.0)@1536, `V3` sepia_clahe(3.5)+unsharp@1536, `V4` local_binarize_blend(0.35)@1408), `--tta-conf-gate -0.10`, and optional `--tta-alt-ckpt`.
  3. Run CPU unit tests (`test_eval_uni_suite31_v2_tta.py`) before launch.
- **2-Page Fail-Fast Sanity Gate (MANDATORY on Kaggle T4):** Assert `dec_ok > 0` and `note_f1 >= 0.05` on first 2 pages before running full 90p + 117p eval.
- **Launch Command (Kaggle T4 FP16):**
  ```bash
  python -u tmp-train/mvd/eval_uni_suite31.py \
    --ckpt /tmp/ckpts/step_004000_ema.pt --fp16 \
    --max-dim 1536 --max-len 3584 --max-mem-tokens 4608 \
    --use-grammar --oemer-dewarp --archival-autocrop \
    --all-rest-gate --max-consec-rest-bars 4 --max-sys-overrun 1 --max-staves-per-measure 8 \
    --tta-rerank fsa_logprob_mbr_struct --tta-conf-gate -0.10 \
    --tta-views autocrop1536,autocrop1792,sepia20,sepia35_unsharp,binarize1408 \
    --out-json /tmp/eval_inf03_suite31_hw.json
  ```

## 5. Checkpointing & Remote HF Resume Plan
- Persist per-page prediction JSONs every `25` pages to HF `checkpoints/2026-12-01T08-10-exp-inf03-multicontrast-mbr/` so a Kaggle timeout/restart resumes cleanly without re-decoding completed pages.

## 6. Evaluation Gate & Decision Tree
- **PROMOTE Gate:** `ΔHW_mean >= +0.015` over base (`EXP-INF-01` or `EXP-INF-02`), `ΔPR_mean >= 0.000`, `NC = 4/4 PASS (0.0% NMHR)`, and median printed page latency overhead `<= 10%`.
- **KILL Gate:** `fsa_logprob_mbr_struct` fails to beat View-0 baseline by `>= +0.010` HW F1 OR 5-view oracle ceiling `< +0.030` over View-0.
- **Expected Gain:** `ΔHW F1 +0.025 to +0.055` (`+0.035–0.065` with `03b` dual-arm ensemble), `ΔNS +3.0 to +6.5`.
