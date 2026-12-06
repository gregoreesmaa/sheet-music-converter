"""CPU unit tests for tmp-train/mvd/build_v5wave_jazz_bigband.py (EXP-D23)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import build_v5wave_jazz_bigband as bjb  # noqa: E402


CSV_FIELDS = [
    "path", "license", "is_original", "is_draft", "subset:deduplicated",
    "n_tracks", "tracks", "n_notes", "song_length.bars", "has_lyrics",
    "genres", "groups", "tags", "title", "song_name", "composer_name", "artist_name",
]


def _write_pdmx_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            base = {k: "" for k in CSV_FIELDS}
            base.update(r)
            w.writerow(base)
    return path


def test_scan_pdmx_candidates_filters_license_original_blocklist_and_slices(tmp_path: Path):
    csv_p = _write_pdmx_csv(
        tmp_path / "pdmx.csv",
        [
            # Valid Big Band (14 tracks, sax+brass+rhythm, CC0, is_original=True)
            {
                "path": "data/bb1.mxl", "license": "cc-zero", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "14",
                "tracks": "[56, 57, 65, 66, 0, 32]", "n_notes": "800", "song_length.bars": "48",
                "genres": "jazz", "title": "Midnight Swing Original", "composer_name": "Jane Doe",
            },
            # Rejected: non-commercial license
            {
                "path": "data/nc_bad.mxl", "license": "cc-by-nc", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "14",
                "tracks": "[56, 57, 65, 66]", "n_notes": "800", "song_length.bars": "48",
                "genres": "jazz", "title": "NC Big Band",
            },
            # Rejected: cover / arrangement (is_original=False)
            {
                "path": "data/arr_bad.mxl", "license": "cc-zero", "is_original": "False",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "14",
                "tracks": "[56, 57, 65, 66]", "n_notes": "800", "song_length.bars": "48",
                "genres": "jazz", "title": "Cover Arr",
            },
            # Rejected: EvalBlocklist (mozart-k458)
            {
                "path": "data/mozart-k458-band.mxl", "license": "cc-zero", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "12",
                "tracks": "[56, 57, 65]", "n_notes": "600", "song_length.bars": "32",
                "title": "Mozart K.458",
            },
            # Valid Organ 3-staff (church organ GM 19, 3 tracks)
            {
                "path": "data/org1.mxl", "license": "cc-zero", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "3",
                "tracks": "[19, 19, 19]", "n_notes": "420", "song_length.bars": "36",
                "title": "Fugue for Organ",
            },
            # Valid Pop PVG (lyrics + piano + guitar, 3 tracks)
            {
                "path": "data/pvg1.mxl", "license": "cc-zero", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "3",
                "tracks": "[0, 24, 52]", "n_notes": "320", "song_length.bars": "32",
                "has_lyrics": "True", "genres": "pop", "title": "Original Ballad",
            },
        ],
    )

    res = bjb.scan_pdmx_candidates(csv_p)
    assert res["stats"]["cc0_original_clean"] == 3
    assert res["stats"]["blocked_eval_or_vault60"] == 1
    assert len(res["slices"]["v5wave_jazz_bigband"]) == 1
    assert len(res["slices"]["organ_3staff_pedal_xstaff"]) == 1
    assert len(res["slices"]["pop_pvg_nav_volta"]) == 1


def test_tacet_squiggle_generator_zero_pitched_notes_and_valid_xml():
    s0 = bjb.generate_tacet_squiggle_work(0, seed=20261206)
    s0_dup = bjb.generate_tacet_squiggle_work(0, seed=20261206)
    assert s0 == s0_dup  # deterministic
    assert s0["n_pitched_notes"] == 0
    assert "<dir> TACET </text_span>" in s0["bekern_full"]
    assert "bar-rest bar" in s0["bekern_full"]
    # Zero pitched note tokens (no step+octave pairs in bekern_full)
    toks = s0["bekern_full"].split()
    assert not any(t in {"A", "B", "C", "D", "E", "F", "G"} for t in toks)

    # Parse generated MusicXML and confirm 0 <pitch> elements
    root = ET.fromstring(s0["musicxml"])
    assert root.tag == "score-partwise"
    assert len(root.findall(".//pitch")) == 0
    assert len(root.findall(".//rest")) == s0["n_bars"]


def test_job_plan_flags_and_cli_dry_run_and_write(tmp_path: Path):
    csv_p = _write_pdmx_csv(
        tmp_path / "pdmx.csv",
        [
            {
                "path": "data/bb1.mxl", "license": "cc-zero", "is_original": "True",
                "is_draft": "False", "subset:deduplicated": "True", "n_tracks": "12",
                "tracks": "[56, 57, 65, 66, 0, 32]", "n_notes": "500", "song_length.bars": "32",
                "genres": "jazz", "title": "Swing One",
            },
        ],
    )
    out_dir = tmp_path / "exp_d23_out"
    rc_dry = bjb.main([
        "--pdmx-csv", str(csv_p),
        "--out-dir", str(out_dir),
        "--tacet-works", "4",
        "--dry-run",
    ])
    assert rc_dry == 0
    assert not out_dir.exists()

    rc_real = bjb.main([
        "--pdmx-csv", str(csv_p),
        "--out-dir", str(out_dir),
        "--tacet-works", "4",
    ])
    assert rc_real == 0
    plan = json.loads((out_dir / "exp_d23_job_plan.json").read_text(encoding="utf-8"))
    assert plan["selected_counts"]["tacet_squiggle"] == 4
    assert len(list((out_dir / "tacet_squiggle_xml").glob("*.musicxml"))) == 4
    for job in plan["render_jobs"]:
        assert "--musescore-randomize-geometry" in job["score_render_args"]
        assert "--profile-mix" in job["photo_degrade_args"]
        assert "variance_v4" in job["photo_degrade_args"]
