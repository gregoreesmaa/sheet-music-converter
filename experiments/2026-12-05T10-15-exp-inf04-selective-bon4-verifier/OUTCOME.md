# OUTCOME — `EXP-INF-04`: Selective Same-Image BoN-4 (`T=0.70`) + Rust Verifier Reranking (`2026-12-05T10-15-exp-inf04-selective-bon4-verifier`)

- **Verdict:** **`DISCARD`** — Hard kill-gate triggered early at `60/261` pages (`60 min` wall-clock on RTX 4080 SUPER, `0 CU`): **`median_latency_overhead = +73.13%`** (vs kill-gate `<= +5.0%`, **`14.6×` over budget**) AND **`0 / 104` (`0.0%`) BoN-4 stochastic samples won a single page** (`winners: pass1=49, gated_no_dewarp=11, bon_1..4=0`)!
- **Action:** Stop `EXP-INF-04` early (saving ~3.5 hours of RTX 4080S compute) and close `EXP-INF-04`. Do **NOT** wire same-image stochastic BoN-4 into production inference.
- **Platform & Cost:** Local RTX 4080 SUPER (`--no-cudnn`, NCHW, BF16), `0 CU`, `60 min` elapsed across `60/261` NorthStar v0.3 pages (`iter25_s2 step_004000_ema.pt`, runner commit `b42fd10`).
- **Artifacts:** `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\inf04_summary.json`, `page_cache.jsonl`.

---

## Measured Results (`60/261` Pages, `26` Triggered Pages = `104` BoN-4 Rollouts)

| Metric | Measured (`n=60`) | Kill-Gate Threshold | Pass? |
|---|---:|---:|---|
| Pages completed | `60 / 261` | — | Stopped early |
| Triggered pages (`trigger_rate`) | `26 / 60` (`43.33%`) | `<= 10.0%` clean | **FAIL** |
| `median_pass1_sec` | `12.39 s` | — | — |
| `median_total_sec` | `21.45 s` | — | — |
| **`median_latency_overhead`** | **`+73.13%`** | **`<= +5.0%`** | **FAIL (`14.6×` over)** |
| **BoN-4 (`bon_1..4`) wins** | **`0 / 26` (`0 / 104` rollouts = `0.0%`)** | — | **FAIL** |
| `pass1` wins | `49 / 60` (`81.7%`) | — | — |
| `gated_no_dewarp` wins | `11 / 60` (`18.3%`) | — | — |
| Trigger reasons | `parse_or_compile_fail: 24`, `r_meter<0.80: 2` | — | — |

---

## Scientific Takeaways

1. **Zero BoN-4 Utility (`0 / 104` stochastic rollouts won):** Across `26` triggered pages (`104` grammar-constrained `T=0.70, top_p=0.92` rollouts with full `DecodeGuardState` + `text_mode_gate` + inline UTF-8 text spans at `b42fd10`), **not a single stochastic rollout (`bon_1..4`) beat greedy `pass1` or `gated_no_dewarp`** under the Rust verifier! Every single one of the `11` swaps was `gated_no_dewarp` (which simply re-ran greedy decode without dewarp).
2. **Severe Latency Overhead (`+73.13%` median, `158–220 s/page` when triggered):** Because `parse_or_compile_fail` still fired on `43.33%` of pages (especially dense vocal/text-span scores like `schubert-lindenbaum`, `schumann-dichterliebe-2`, `verdi-la-donna`, `beach-prayer`), BoN-4 blew past the `+5.0%` latency gate by `14.6×`.
3. **Closed at `0 CU`:** Same-image stochastic BoN-4 is not viable for UniOMR `bekern-full`; keep deterministic greedy `pass1` (+ gated no-dewarp fallback if needed) and focus GPU compute on RLVR (`EXP-L6-Unified`) and `iter26_s2`.
