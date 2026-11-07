# License note — Verovio use in this spike

Verovio (v6.4.1, pip wheel) is **LGPL-3.0**. This spike keeps it behind a
process boundary under the same posture the project already uses for the
MuseScore binary backend (cf. `AGENTS.md`: no AGPL/GPL tools in the path;
MuseScore driven as a headless external binary, never linked):

- Verovio is contacted **ONLY as an offline subprocess**: the driver
  (`run_spike.py`, stdlib only) spawns `engrave_worker.py` in a separate
  Python process; `engrave_worker.py` is the **only** file that imports
  `verovio`. No Rust crate links it: no `verovio` dependency exists (or
  may be added) in `converter/`, and no spike file is imported by any
  crate. The worker exchanges **SVG + bbox/id dumps → JSON spans** only.
- Install was offline-clean: `pip install verovio` resolved from the
  **local pip cache** (`Using cached verovio-6.4.1-...-win_amd64.whl`,
  no network fetch), into a venv quarantined at
  `data-gen/score-corpus/verovio-align-spike/.venv/`.
- All work is quarantined to
  `data-gen/score-corpus/verovio-align-spike/` (beside `gate20/`, never
  inside it). Frozen `gate20/` manifest, reports, refs, and exclusion
  records are byte-untouched (verified by directory listing + timestamps).
- Inputs are CC0 scores (`OpenScore Lieder` mirror + `OpenScore-
  StringQuartets`; see `gate20/exclusion.json` provenance). Outputs (JSON
  maps, sliced MusicXML, layout JSONs, notes) are data artifacts.
- **This spike DERIVES REFS ONLY. No model training.** Gate IDs in
  `exclusion.json` (`do_not_train`) never train here — no training code
  or data path exists in this directory.

Downstream consequence: any production adoption must preserve the
subprocess-only boundary (or re-derive refs with a permissively-licensed
engraver). Linking libverovio (or its bindings) into a shipped crate
would extend LGPL obligations to the combined work's distribution terms;
that is out of scope for this spike and not recommended.
