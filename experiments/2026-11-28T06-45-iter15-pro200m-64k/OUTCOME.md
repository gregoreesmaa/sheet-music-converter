# OUTCOME — `2026-11-28T06-45-iter15-pro200m-64k` (Iter 15, `iter15_pro200m`, 194M infer params)

- **Status:** `COMPLETED` 64000/64000 steps (EMA `step_064000_ema.pt` on Hub ~2026-11-30 07:52 +02:00); Colab VM released (`colab sessions` → none active).
- **Run lineage:** local stage1 strip-warmup (4001 steps) → stage2 → Colab A100 run `iter15p-a100` warm-started from the stage-2 ckpt @4001, `--curriculum fullpage --fullpage-frac 1.00 --stratified-preset v4_hw70`, eff. batch 16, ~0.42–0.45 steps/s. (An earlier cold Colab run `iter15-a100` diverged ~12k and was killed 11-28 18:49.)
- **Scoring:** all milestones scored locally (CPU decode of Hub ckpts; suite31_hw 90 pages + OMR-NorthStar v0.2 117 pages). Artifacts: `D:\tmp\iter15-milestones\evals\*`, `milestones.json`, forensic notes `D:\tmp\learn64\*.md`, review `D:\tmp\muse-review\C1-C8_eval.md`.

## Measured results

suite31_hw strict Note F1 (printed clean/photo | HW clean/photo | all45 clean/photo):

| ckpt | printed | HW | all45 | NorthStar (v0.2 pack) |
|---|---|---|---|---|
| strip-warmup stage-2 @4k | 0.590/0.591 | 0.081/0.077 | 0.432/0.431 | — |
| 8k | 0.846/0.823 | 0.112/0.140 | 0.618/0.610 | 21.08 (HWM 14.6) |
| 16k | 0.925/0.922 | 0.158/0.163 | 0.686 | 25.63 (HWM 17.5) |
| 32k | 0.915/0.934 | 0.186/0.214 | 0.688/0.710 | 29.61 (HWM 20.1) |
| 44k | 0.946/0.945 | 0.205/0.210 | 0.716/0.717 | 27.64 |
| 52k | 0.947/0.937 | 0.216/0.204 | 0.720/0.709 | 32.75 (NC: 5 FPs/blank page) |
| **64k (final)** | **0.9398/0.9369** | **0.209/0.224** | **0.7125/0.7150** | **31.35** (TierW 32.41, CDR 84.8/ALS 82.1/RWP 85.3/**HWM 21.46**, S_note 0.771, NC 4/4) |
| Iter 14 v2a @16k (comparator) | 0.9345/0.9291 | 0.265/0.245 | 0.726/0.716 | **35.75** same v0.2 pack (HWM **24.46**, NC pass) |

**Headline: Iter 15 64k did NOT beat Iter 14.** Same-pack NorthStar 31.35 vs 35.75 (−4.40; HWM 21.46 vs 24.46). On suite31_hw all45 it is a tie within noise (0.7125/0.7150 vs 0.726/0.716); printed is tied (~0.94 ceiling), HW is *worse* (0.21 vs 0.25–0.27). The goal gates (0.9 avg on all splits; NS 85) are far from met (avg ≈0.71, NS ≈31). The extra 4× steps and +2× params bought nothing measurable on the hard slice; the LR-decay finale bought nothing (52k ≥ 64k on several metrics; printed 0.947 → 0.940).

## Scrutiny & Anomaly Check

1. **NS 9.65 was a harness artifact, 31.35 is the valid score.** The watcher passed `--out <file>` to `bekern2musicxml` (which wants `--out <dir> --stem`), so `out_xml.is_file()` was always False and every page silently used the Python fallback converter. C2 review reproduced it (SHA256 of rescored Rust MusicXML matches the stored file byte-for-byte). It affected the old non-`p` watcher for 1k/2k/4k/8k and 64k; the `*_iter15p_*` milestones 8k–52k went through the Rust path. Fixed in `2984501`. **Consequence: NS 2.29/1.99/2.20/1.59 at 1k–8k (old cold-run trajectory) are NOT model-quality numbers**; only 8k(iter15p)=21.08 onward is valid. 64k `timing.json` still carries stale `py-fallback`.
2. **Iter 14 comparison was cross-version in the ledger** (32.37 came from benchmark 1.0.0 dev-v1; same v0.2 pack = 35.75). The "52k passes Iter 14's 32.37" claim is unsupported/retracted; on the common pack Iter 15 is below Iter 14 at every point. Resolution also differs (Iter 14 1408 px vs Iter 15 1536 px) — the gap is not obviously a resolution effect (Iter 14 is the *lower* resolution).
3. **NC (negative-control) gate was vacuous at 16k–44k:** `fail=4` = all four neg-control pages had no prediction file, and missing was counted as pass. 8k/52k blank pages emitted notes (real FPs); 64k (reconverted) emitted 0 notes. There is no demonstrated "regression trend"; the narrative "solved itself with scale" is unsupported. Harness now returns INCONCLUSIVE on missing predictions (`d0d4b5e`).
4. **Milestones 12k/26k/44k/52k are EMA snapshots at nearby steps, not exact saves** (12043, 26165, 44284); 64k MTP acc 0.992 printed / 0.870 HW. NS pages scored 113/117 for 16k–44k (4 missing neg controls) vs 117 at 64k — strata comparable, NC not. TierW is erratic (55.6→32.6 between 44k and 52k); do not read single-milestone TierW.
5. **decode_ok blind to truncation / silent truncation:** H1 eyeball: all HW pages `decode_ok=True`, no token explosion, but under-generation at note level (e.g. `k421` photo 0.20× tokens, 179/818 notes). Truncation/no-EOS flags now added (`decode_flags.py`).
6. **HW failure is ordering, not recognition:** TokF1 0.758 → token-LCS 0.290 → Note F1 0.209 on HW. ≈85% of HW loss comes from bag-to-sequence ordering (labels from MusicXML/bekern emit events in an order the page layout doesn't reproduce); the model recognises symbols but loses sequence alignment. `bekern_canon.py` canonical labels exist but are not wired.
7. **HW data starvation:** with `v4_hw70` the sampler draws 18% archival / 20% pseudo / 6.5% stitched per step, but those pools hold only 522 / 792 / 390 rows → each archival page recycled ≈353× (≈171× stitched, ≈259× pseudo) over 64k steps = memorisation, explains HW saturating ~0.2 from 26k on while printed also saturates. Projection of HW 0.3–0.5 at 64k was too optimistic.
8. **Label-smoothing drift bug** (found + fixed, commit `fe55174`, `v1_mask_btv` used for CE+MTP smoothing; survives on master): the unpatched old cold run diverged (loss −3.8…−9.4, MTP −17…−34) at ~12k. Whether the sealed Colab bundle for `iter15p` actually contained `fe55174` is **unverified**.
9. **Printed ceiling ≈0.94** on this mix with one run per milestone (52k 0.947 vs 64k 0.940 is inside run-to-run noise). Router exonerated by scouts (keep_ratio=1.0 seal eval proposed, not run).

## What is / isn't proven

- **Proven:** (a) 64k pro200m does not beat Iter 14 on NS same-pack or HW; (b) NS 31.35 is a genuine Rust-path score and the 9.65 was a harness bug; (c) NS trajectory 1k–8k from the old watcher is invalid; (d) HW is bottlenecked by ordering/data recycling, not by steps or capacity; (e) NC "pass" 16k–44k was vacuous.
- **NOT proven:** the A/B "patched vs unpatched". Unpatched old cold run: suite31 ≈0.03 flat at 1k–8k then divergence; patched local 4k scored 0.432 all45. These differ in **three** things at once — label-smoothing fix, cold start vs warm start from a 4001-step strip-warmup ckpt (stage1/2 curriculum), and different hardware/stack — so the fix's causal contribution cannot be separated from warm-start benefit. The old run's NS ≈2 values are additionally py-fallback artifacts, so only its suite31 number (0.03) is a valid evidence point. A proper ablation (cold + patched, N steps = 4k, same seed) was never run; it is cheap (~1 h L4) and should be before claiming the fix "rescued" training.
- Not proven: any benefit of the 22 wired Iter-15 upgrades over Iter 14 recipe (they were validated only as 1k–4k proxies; at full scale no arm-level ablation exists). Also no real-browser/WebGPU run of the Iter 15 fp16 export.

## Verdict: **ITERATE** (do NOT promote Iter 15 over Iter 14 as flagship; carry 64k EMA as the warm-start for Iter 16a)

Contributing factors, ranked by evidence: (1) HW bag-to-sequence ordering loss; (2) HW real-data recycling 353×; (3) cold-start/divergence cost earlier (time/compute lost, run restarted warm); (4) harness artifacts (py-fallback, vacuous NC, cross-version comparison, silent truncation) that distorted the in-flight read; (5) no evidence capacity (198M vs 85M) helps.

## Follow-Up Action / Successor Experiment

- **Iter 16a (conservative):** legacy 265 vocab, warm-start Iter 15 64k EMA, 24k steps, gates 8k/16k/24k — plan in `docs/UNIOMR.md` §6 and `todo.md` ("Iter 16 PLAN"). Must-have changes before launch (learn-loop ranking): wire canonical `bekern_canon.py` ordering for HW labels, compose the 84 unlabeled Debussy pages + grow pseudo-labels to 2–3k (cut recycling <50×), EOS/length control, rest-bar hallucination gate, keep `decode_flags` + Rust-path assertion (fail if <100% Rust) in watcher, NC inconclusive-on-missing. Compare against Iter 14 on the **same v0.2 pack at the same resolution**.
- Cheap CPU/L4 side-experiments to queue: (i) cold+patched 4k A/B to close the "not proven" item; (ii) `keep_ratio=1.0` router seal eval.
- Verdict-linked ledger: `todo.md` table "Finished-experiment conclusions 2026-11-30".
