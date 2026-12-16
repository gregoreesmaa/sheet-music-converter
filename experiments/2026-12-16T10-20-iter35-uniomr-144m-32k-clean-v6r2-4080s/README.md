# `2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s`

**Status:** `PLANNED` (Local RTX 4080 SUPER, `$0.00 / 0.00` Dec Colab CU — Dec 2026 Colab freeze preserved at `301.79 CU`)

## Summary & Hypothesis
Flagship **32,000-step WSD** training run of exact **Two-Gear `UniOMR-144M` (`v3_rebalanced_140m`, `144.5M` Option A, `40.5 MB` WebGPU/NPU cross-KV cache)**, **100% losslessly warm-started from the new `144M` all-time high `iter34_8k_ema`** (`D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt`, `NS = 59.74`, `M_geom = 72.56`, `24/24` NC PASS), activating **all 6 permanent root-cause cures from step 0**:
1. **Clean Multirest GT (`cb94c6e`):** `D:\tmp\uni_fullpage_v3_140m_v6_r2_jit.jsonl` (`68,608` rows, **`0` poisoned multirest rows**, replacing `iter34`'s `77%`-poisoned `v6_r1`).
2. **40s JIT Renderer Timeout (`09719ca`):** `--online-jit-render-timeout-sec 40.0` (`LilyPond 8.4s -> 40s`), unlocking the full **`36.6%` LilyPond share** (was throttled to `3%` in `iter34`, driving `delta_engraver = +27.91`).
3. **EOS Loss Weight & Truncation Preservation (`c83704c`):** `--eos-token-loss-weight 5.0` + `_cap_token_ids` `EOS_ID` preservation & truncation telemetry.
4. **Upgraded RLVR Verifier (`1705d2b` + `span_balance_penalty`):** Hardcoded `--auto-post-sft-rlvr` (`400` steps @ `1e-5`, `--no-online-jit-render`, `T=0.85` floor) with `tail_bar_loop_penalty` (unpitched percussion + Dice `>= 0.90`), `multirest_double_emit_penalty`, `sys_count_alignment_penalty`, and `span_balance_penalty`.
5. **Calibrated `G10` Stream Telemetry (`9e80468`):** `sid` precedence, micro-epoch reset, and `p_on=0.45 / p_real=0.40 -> p_eff≈0.624` (fixing `iter34`'s `p_eff = 0.6883` drift).
6. **Fixed NorthStar Deficit Routing:** `D:\tmp\iter34_8k_northstar_deficits.json` with fixed `*_pct` scaling and `s_expr_text*` routing (targeting `s_expr_text_nonempty = 0.0621`).

**Hypothesis:** Preserving 100% of `iter34_8k_ema`'s `NS = 59.74` weights while eliminating all 6 diagnosed upstream root causes from step 0 will surpass the overall `198M` champion (`NS = 62.46`) by **`8k` (`NS >= 63.0`)**, reach **`NS >= 66.0` by `16k`** (`HWM >= 53+`, `CFR_max <= 15%`, `delta_engraver <= +18`, `24/24` NC PASS), and unlock deletion of all 12 `SUNSET-ON-ITER35` Band-Aids.

## Quick Links
- [PLAN.md](PLAN.md)
- `OUTCOME.md` *(written on completion / milestone pivot)*
- Predecessor: [`2026-12-16T00-45-iter34-uniomr-144m-32k-v64-4080s/OUTCOME.md`](../2026-12-16T00-45-iter34-uniomr-144m-32k-v64-4080s/OUTCOME.md)
- Output dir: `D:\tmp\uniomr-144m-iter35`
- Warm-start checkpoint: `D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt` (`NS = 59.74`)
- HF paths (`gregoreesmaa/sheet-music-converter-omr`): `checkpoints/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s/`, `evals/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s_northstar_v03.json`
- Baselines: `iter34_8k_ema` (`NS = 59.74`, `144M` ATH), `iter29_v2` (`NS = 62.46`, `198M` overall ATH)
