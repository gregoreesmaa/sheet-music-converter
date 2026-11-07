# gate20 — frozen 20-page held-out eval gate

20 pages x (clean PNG + degraded JPEG + params JSON), stratified
piano-song / quartet / sparse-song / dense-chords (5 each).
IDs, SHA-256, seeds, and splits are pinned in `gate_manifest.json`.

- `clean/` — frozen clean renders (big500 MuseScore exports + 3 new
  CC0 string-quartet MuseScore 4.7.5 renders).
- `degraded/` — per-page phone-photo JPEG + params (photo-degrade,
  strength 0.6, per-page `file_seed` in manifest).
- `ground-truth/` — per-score `.musicxml` + render `.json`.
- `exclusion.json` — do-not-train record (disjoint from mvd-data,
  4-page gate, 11 train-set probe pages; quarantine.txt present at
  `tmp-train/mvd-data/quarantine.txt`, 26 stems, honored by
  `train.list_pairs`).
- `probe_report_stub.json` — protocol + metric spec + empty results.

Splits: 12 dev-probe (open), 8 test-probe (SEALED: one
pre-registered run, no tuning, F1=0 on validation failure).
Fixes numbers are PROXY until the measure-atomic UI exists.

Open gaps: page-level bekern refs are derived at probe time (pin the
ref-derivation command in the filled report); ckpt-13000 baseline F1s
on these pages need one inference-only run; no chord-symbol lead
sheets or handwritten pages in this gate (see manifest strata notes).
