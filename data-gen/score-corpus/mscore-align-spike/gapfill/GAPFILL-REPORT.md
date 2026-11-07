# Gapfill run — 6 blocked dev pages + EMPTY metric hygiene (2026-11-07)

Dev only, CPU-only, no training, no GPU. Test-probe sealed: no test-page
recomputation, no test writes; `gate20/` byte-untouched (manifest SHA-256
`68A0B070…ed18` re-verified after the run).

## (1) EMPTY rule, frozen at the type level

- `strict::strict_f1` now returns `StrictOutcome::{Scored(F1Report),
  EmptyReference{hyp_len, hyp_empty, exact_match}}`. Both-empty no longer
  yields a bare `f1 = 1.0` (the silent-pooling hazard); it routes to the
  exact-match column (both empty → 1, hyp nonempty → 0). Rest-only
  references count as empty (rests are unscored).
- `strict_xml::score_pair` returns `PairOutcome` with the same rule
  (both-empty used to pool a deflationary 0.0 there).
- `strict-f1` / `strict-xml` CLIs exit 0 on empty refs and write
  `{"empty_ref": true, "exact_match": …}` (no `f1`/`strict_f1` key, so no
  single-metric parser can pool it; the historic `F1 …` line is not
  printed — the line reads `EMPTY exact_match …`). Undecodable hyp
  content against an empty ref is not an empty prediction (exact 0 +
  `f1_zero_reason`).
- Ref nonempty + hyp empty stays included: F1 = 0.0 (note-list path via
  an empty score shell), SER = 1.0 (all symbols deleted). Other hyp
  failures stay hard errors. Validation-error hyps stay F1 = 0.0 with
  `f1_zero_reason` (probe-script rule, unchanged).
- `ser` CLI mirrors the rule: empty ref → `SER-EMPTY` exact-match report
  (no `ser` key), exit 0.
- `suite-summary`: empty rows carry `strict_f1: null` + `exact_match`,
  are excluded from all F1/NED aggregates (no-output pieces still score
  0.0), and count into `n_empty_ref` / `exact_match{n, n_exact, rate}`.
- `parse_score`'s `"score has no notes"` Err is unchanged (still the
  fail-closed detector); new `is_empty_score_input` / `score_pitched_count`
  helpers let CLIs route without string-matching.

## (2) Bekern gap-fill (root cause, not symptom)

Corpus finding: the 0.166 gaps and the ds0324-p4 dangling stop share one
cause — visual-only `<tuplet>` brackets whose members lack
`<time-modification>` (straight engraved ticks under a triplet bracket:
ds0091 m37, ds0324-p4 split-m8). Opening a scaling span for those
phantom-shifts onsets (0.167-beat lies); quantizing the residue into rest
tokens would bake image-mismatched timing into the reference, so:

- Markers without a ratio open no span and scale nothing. A no-ratio stop
  balances against a pending visual start of the same number on its key
  (emits nothing; chord-tone duplicates idempotent) and otherwise still
  fails closed (`stray_stop_with_no_open_span_errors` kept green).
- Residual dust inside a real (ratio-backed) span snaps to the 64th grid
  iff the snap moves timing ≤ `4·scale·GAP_MIN_BEATS` (ds0324-7: 0.065
  written for a true 64th under a 1.40625 nested scale → `rest 64th`).
  Straight-time gaps and structural remainders still fail closed.
- Page-truncated real brackets (stop carries its ratio, opener off-page)
  open implicitly with an explicit start token and close through the
  normal deferred path — balanced, never dangling.
- Cross-bar reopen now triggers on ratio evidence only (a bare visual
  marker neither restores nor drops a pending span); a visual-only start
  can no longer anchor a timing wrapper (fail closed).
- Parity: all 5 frozen quartet refs re-derive byte-identical; F1/SER on
  the 3 dev quartet pairs match frozen values to the last float.

## (3) Re-derivation (new binaries, frozen procedures)

| page | source | bars | tokens | ref notes | pack errors |
|---|---|---|---|---|---|
| ds0091-3 | ground-truth `--page 3` | 15 | 1111 | 252 | 0 |
| ds0091-5 | ground-truth `--page 5` | 18 | 1440 | 336 | 0 |
| ds0324-7 | ground-truth `--page 7` | 12 | 1124 | 222 | 0 |
| ds0091-p2 | split `--page 1` | 13 | 1122 | 262 | 0 |
| ds0091-p6 | split `--page 1` | 19 | 1549 | 362 | 0 |
| ds0324-p4 | split `--page 1` | 17 | 1246 | 302 | 0 |

Split strip verified a safe no-op (byte-identical tokens; the one hash
diff in the log was PowerShell text-mode mojibake, re-derived from the
pristine file). bekern bars == part-1 measures on all 6. Partition sums
re-verified 8/8 EXACT (ds0091 12+13+15+14+18+19=91, ds0198 21+0=21,
ds0324 16+1+15+17+14+1+12+4=80, ds0364 9+5+0=14, ds0366 6+6+0=12,
ds0367 10+0=10, ds0372 9+0=9, ds0382 20+0=20).

## (4) Rescore — fixed-n (original 5, frozen) vs expanded-n (8)

New dev refs scored against the frozen ckpt-13000 hyps with the frozen
validation rule (any validation error → F1 0.0 + reason). No clustered
bootstrap/LOSO (n < 20 throughout); per-score/per-stratum rows are in
`rescore/compare.json`.

| domain | F1 fixed-n5 median (mean) | F1 expanded-n8 median (mean) | F1 dev fixed-n3 | F1 dev expanded-n6 |
|---|---|---|---|---|
| clean | 0.014134 (0.018402) | 0.018819 (0.022360) | 0.023504 (0.023521) | 0.028499 (0.026238) |
| degraded | 0.000000 (0.009677) | 0.000000 (0.006048) | 0.000000 (0.000000) | 0.000000 (0.000000) |

| domain | SER fixed-n5 median (mean, n) | SER expanded-n8 median (mean, n) |
|---|---|---|
| clean | 1.0679 (1.3017, 5) | 1.0340 (1.2785, 8) |
| degraded | 0.9870 (0.9870, 2) | 1.0000 (0.9913, 3) |

New pages: ds0091-3 clean F1 0.0335 SER 0.984 proxy-fixes 404;
ds0091-5 clean F1 0.0495 SER 0.983 proxy 384; ds0324-7 clean F1 0.0039
SER 1.752 proxy 515; ds0324-7 degraded scored F1 0.0 (matches 0, SER 1.0,
proxy 331, clean bridge). ds0091-3/-5 degraded hyps fail bekern-decode
(bare-token family, same as the probe bridge-fails) → F1 0.0 + reason.

EMPTY reroute (12 rows): 10 exact 0.0 (hyps hold 3–238 notes on
notation-free verse pages — honest zeros, bridge-clean, mscz packed),
2 exact 0.0 with `hyp-bekern-decode-fail` (ds0366-3/ds0382-2 degraded).
No F1 or SER value pools from any of them.

## Open gaps

- Quartet partition sums intentionally uncovered (would touch sealed test
  pages sq7070319-3, sq7070781-2).
- Visual-only brackets spanning a barline (start/stop in different
  measures, no tm anywhere) still fail closed — no corpus case; rule
  documents the limit.
- Mixed real-span + visual-stop on one key closes the real span on number
  match (pre-existing behavior, kept; no corpus case).
- Frozen `suites/*.sh` readers index `['strict_f1']` directly and would
  KeyError on empty-ref reports — use the Rust `suite-summary` path for
  suites containing notation-free pages.
- Model quality itself is untouched (clean F1s 0.004–0.05, degraded
  ~0): gap-fill unblocks measurement, not performance.
