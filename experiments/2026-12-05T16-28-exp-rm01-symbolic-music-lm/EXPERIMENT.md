# Experiment: `EXP-RM-01` — Unified Bidirectional Symbolic `bekern-full` Music-LM ("Musical Plausibility" Reward Model)

- **Slug:** `2026-12-05T16-28-exp-rm01-symbolic-music-lm`
- **Status:** `PRE-TOKENIZED & READY FOR RTX 4080S (~15 min train + ~2 min 3-Tier Phase-0 Gate, 0 CU)`
- **Target Compute:** Local RTX 4080 SUPER (BF16, `cudnn.enabled=False`, CUTLASS `EFFICIENT_ATTENTION`, `0 CU`)

## Architecture & Pure-Musical Filter (`tmp-train/mvd/music_lm.py`)
- **Pure-Musical Filter (`V=480`):** Reuses `bekern_full` IDs `0..470` + `471=<fwd>`, `472=<rev>` (padded to `480`). Strips Layer-3 text/UTF-8 spans (`id >= 471` + everything inside `TEXT_SPAN_OPEN_TOKEN_IDS .. </text_span>`), `<schema:*>`, `<sys>`, engraving-only `stem-*`/`beam-*`, and Layer-2 expressives.
- **Model (`~14.3M` params, `28.6 MB` BF16):** Llama-style causal decoder (`n_layers=8`, `d_model=384`, `n_heads=6`, `d_ff=1024`, `RMSNorm`, `SwiGLU`, `RoPE1D(base=10000)`, tied emb/head, `dropout=0.05`, `max_len=4096`).
- **Bidirectional Scorer:** Single batched forward pass of `2*N` (`<fwd> x_1..x_L <eos>` + `<rev> x_L..x_1 <eos>`), aligning reversed positions back (`s_t = 0.5*(nll_fwd[t] + nll_bwd[t])`), per-measure pitch+duration NLL aggregation (capping consecutive rest bars), and **`s_p95`**.
- **Unhackable One-Sided Penalty:** `r_lm = -clip(max(0, s_p95 - tau) / 2.0, 0, 1) ∈ [-1, 0]` where `tau = max(anchor + 0.35, tau_floor)` (NO positive bonus, NO z-scoring, strict `0.0` bypass on `neg_control` & failed structural gate).

## Training & `0 CU` 3-Tier Phase-0 Kill-Gates
1. **Cache (`D:\tmp\exp-rm01-music-lm\`):** Pre-tokenized on CPU from `D:\tmp\uni_fullpage_iter26.jsonl` (`printed`, `hw_sim`, `real_hw_gold`, `pre_engraved` ONLY; `0` eval leaks; SHA-256 dedup; `95%/5%` canonical `piece_id` split stratified by `(era, tier)`; `<=4` pages/piece in train; `2×` Jazz/Bigband/Modern upsample).
2. **Train (`~15 min` on RTX 4080S):** `.\.venv\Scripts\python.exe -u tmp-train/mvd/train_music_lm.py --max-steps 6000`
3. **3-Tier Phase-0 Gate (`~2 min` on RTX 4080S):** `.\.venv\Scripts\python.exe -u experiments/2026-12-05T16-28-exp-rm01-symbolic-music-lm/eval_phase0_gate.py`
   - **Tier 1 (Held-Out Synthetic Perturbations, `>=200` stratified val pages):** 4 classes (wrong clef, dropped/added key-sig, `±1` diatonic step shift on 1 voice, 15% wrong/dropped accidental) -> **overall AUROC `>= 0.90`**, **every class `>= 0.85`**, **`20c_21c` era gap `< 0.5 σ`**.
   - **Tier 2 (Real v0.3 HWM Pairs, `460` cached `.musicxml` + `per_page.json`):** raw within-page Spearman **`ρ >= +0.40`** AND partial **`ρ(r_lm, s_note | r_meter, rust_ok, bsvr) >= +0.20` (`p < 0.01`)**.
   - **Tier 3 (LOPO-CV Top-1 Rerank on HWM):** **`>= +0.5 pp`** over both `S_struct`-only and `exp_l3_400`, **`20c_21c >= -0.2 pp`**, **`neg_control = 0` FP**.
