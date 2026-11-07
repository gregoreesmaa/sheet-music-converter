# Bulk ref-derivation run — DEV-probe blocked song pages (2026-11-07)

Frozen spike protocol (MuseScore 4.7.5 headless `--page N` split → musicxml →
strip `new-page` → `bekern --page 1`; EMPTY triple rule; 1 retry/launch;
linger-checks; native platform, no offscreen). CPU-only, no training,
no test-probe contact (dev song scores only: ds0091/ds0198/ds0324/ds0364/
ds0366/ds0367/ds0372/ds0382 — disjoint from all test scores).

## New page refs (11 parsed; `refs/<score>-p<N>-bekern.txt`)

| page | bars | tokens | strip-identical |
|---|---|---|---|
| ds0091-p4 | 14 | 1046 | yes |
| ds0324-p2 | 1 | 133 | yes |
| ds0324-p3 | 15 | 1672 | yes |
| ds0324-p5 | 14 | 1397 | yes |
| ds0324-p6 | 1 | 249 | yes |
| ds0324-p8 | 4 | 250 | yes |
| ds0364-p1 | 9 | 522 | yes |
| ds0364-p2 | 5 | 275 | yes |
| ds0366-p1 | 6 | 401 | yes |
| ds0366-p2 | 6 | 459 | yes |
| ds0382-p1 | 20 | 1073 | yes |

Strip safety re-verified 11/11 hash-identical (stripped vs unstripped bekern).
1-bar pages OK (ds0324-p2 = m17, ds0324-p6 = m64). Zero EMPTY candidates
(all 14 splits held measures, so no visual gate was needed).

## New NOREF pages (3, bekern-typing gap — same issue as the known 3)

- ds0091-p2: rest gap 0.166 at split-m3, fingerprint gap/F4/staff(1,1)/tm None
- ds0091-p6: rest gap 0.166 at split-m9, same fingerprint
- ds0324-p4: `unmatched tuplet-stop (number 1)` at split-m8 (tuplet variant)

Known 3 (ds0091-3, ds0091-5, ds0324-7) unchanged. 6 blocked song pages total.

## Partition sums (split part-1 measures vs score total) — 8/8 EXACT

- ds0091: 12+13+15+14+18+19 = 91
- ds0198: 21+0 = 21
- ds0324: 16+1+15+17+14+1+12+4 = 80
- ds0364: 9+5+0 = 14
- ds0366: 6+6+0 = 12
- ds0367: 10+0 = 10
- ds0372: 9+0 = 9
- ds0382: 20+0 = 20

bekern bars == part-1 measures on every parsed page (spike + bulk).

## Rescore: 6 EMPTY dev pages x clean/degraded (frozen scorer, existing hyps)

All 12 rows: strict-F1 0.0, SER null, proxy-fixes null.
10 rows zeroed by `strict-f1-cli-fail: reference: score has no notes`
(scorer cannot divide by an empty ref — frozen behavior, f1 = 0.0).
2 rows zeroed earlier by `hyp-bekern-decode-fail` (degraded hyps start with
a bare accidental: ds0366-3 `a1`, ds0382-2 `a-1` in measure 0; same pages
bridge-failed in the probe). secs = frozen decode_secs + measured
scorepack_secs (0.553–25.049 s).

## Updated dev-probe totals

Degraded (9 scored, was 3): median F1 0.0, mean 0.0, median proxy-fixes 224
(max 224, 100% pages > 50), median secs/page 10.849 (was 23.302),
F1-zeroed 8/9, bridge-error pages 0, mscz packed 5/9.
Clean (9 scored, was 3): median F1 0.0, mean 0.00784, median proxy-fixes 461
(max 914, 100% > 50), median secs/page 8.601, zeroed 6/9, packed 9/9.

## Open gaps

- 6 encoding-blocked song pages need bekern gap-fill/tuplet typing work
  (rest-gap x5 + tuplet-stop x1); spans are right, refs must not be faked.
- Quartet score partition sums intentionally not covered (would touch
  sealed test pages sq7070319-3, sq7070781-2).
- EMPTY-page scoring is a frozen-scorer blind spot (empty ref ⇒ F1 CLI
  hard-fails); decide the EMPTY scoring rule before it gates anything.

## Provenance

`bulk-run.ps1` + `bulk-run.log` + `bulk-run-results.json` (28 MuseScore
launches, ~0.6–0.9 s each, first-attempt success after the exit-code fix);
`rescore.ps1` + `rescore/` rows. gate20 byte-untouched (manifest SHA
68A0B070…ed18 unchanged, zero gate20 writes). Tooling note: MuseScore4
exits with an unreadable exit code under Start-Process even on success —
artifact presence + downstream parse is the success signal (documented in
`bulk-run.ps1`).
