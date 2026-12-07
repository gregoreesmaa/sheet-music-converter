#!/usr/bin/env python3
"""CPU unit tests for scripts/build_iter28_manifest.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_iter28_manifest as b28  # noqa: E402


def _make_bekern(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _make_dummy_img(path: Path) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


def test_build_iter28_dedup_quarantine_eval_and_gates(tmp_path: Path):
    bk_ok = _make_bekern(
        tmp_path / "ok_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 bar",
    )
    bk_bad_slash = _make_bekern(
        tmp_path / "bad_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 nh-slash bar",
    )

    # Base: 4 real_hw_gold rows (2 19c, 2 20c_21c; 3 photo, 1 clean -> 75% before wave) + 4 hw_sim
    base_rows = []
    for i, (era, cap) in enumerate([("19c", "photo"), ("19c", "photo"), ("20c_21c", "photo"), ("20c_21c", "clean")]):
        im = _make_dummy_img(tmp_path / f"base_rhw_{i}.png")
        base_rows.append({
            "image": str(im),
            "bekerns": [str(bk_ok)],
            "domain": "real_hw_gold",
            "era": era,
            "capture": cap,
            "license": "PDM-1.0",
            "source_id": f"base_rhw_{i}",
            "layer_mask": 14,
        })
    for i, era in enumerate(["<=18c", "19c", "20c_21c", "20c_21c"]):
        im = _make_dummy_img(tmp_path / f"base_shw_{i}.png")
        base_rows.append({
            "image": str(im),
            "bekerns": [str(bk_ok)],
            "domain": "hw_sim",
            "era": era,
            "capture": "photo",
            "license": "CC0-1.0",
            "source_id": f"base_shw_{i}",
            "layer_mask": 15,
        })
    im_base_pseudo = _make_dummy_img(tmp_path / "base_pseudo.png")
    base_rows.append({
        "image": str(im_base_pseudo),
        "bekerns": [str(bk_ok)],
        "domain": "real_hw_pseudo",
        "era": "19c",
        "capture": "photo",
        "license": "PDM-1.0",
        "source_id": "base_pseudo_0",
        "layer_mask": 14,
    })
    base_p = tmp_path / "base.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    # Wave with: 1 clean valid 19c GOLD, 1 duplicate image, 1 Gallica quarantine, 1 DCML quarantine,
    # 1 EvalBlocklist (mozart-k458), 1 pitched nh-slash leak
    im_good = _make_dummy_img(tmp_path / "wave_good.png")
    im_gal = _make_dummy_img(tmp_path / "wave_gallica.png")
    im_dcml = _make_dummy_img(tmp_path / "wave_dcml.png")
    im_ev = _make_dummy_img(tmp_path / "hw-mozart-k458-p1.png")
    im_sl = _make_dummy_img(tmp_path / "wave_slash.png")
    im_w_pseudo = _make_dummy_img(tmp_path / "wave_pseudo.png")
    wave_rows = [
        {"image": str(im_good), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "CC-BY-4.0", "source_id": "w_good"},
        {"image": str(tmp_path / "base_rhw_0.png"), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_dup"},
        {"image": str(im_gal), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_url": "https://gallica.bnf.fr/ark:/123", "source_id": "w_gal"},
        {"image": str(im_dcml), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "CC-BY-4.0", "xml_ref": {"digital_source": "dcml_bach_chorales"}, "source_id": "w_dcml"},
        {"image": str(im_ev), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_ev"},
        {"image": str(im_sl), "bekerns": [str(bk_bad_slash)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_sl"},
    ]
    wave_p = tmp_path / "wave.jsonl"
    wave_p.write_text("\n".join(json.dumps(r) for r in wave_rows) + "\n", encoding="utf-8")

    pseudo_wave_p = tmp_path / "wave15b.jsonl"
    pseudo_wave_p.write_text(
        json.dumps({"image": str(im_w_pseudo), "bekerns": [str(bk_ok)], "domain": "real_hw_pseudo", "era": "20c_21c", "capture": "photo", "license": "PDM-1.0", "source_id": "w_pseudo"}) + "\n",
        encoding="utf-8",
    )

    # Optional synth wave with 10 extra 20c_21c rows -> must be capped to <= 64.5% of hw_sim!
    synth_rows = []
    for i in range(10):
        im = _make_dummy_img(tmp_path / f"synth_20c_{i}.png")
        synth_rows.append({"image": str(im), "bekerns": [str(bk_ok)], "domain": "hw_sim", "era": "20c_21c", "capture": "photo", "license": "CC0-1.0", "source_id": f"s20_{i}"})
    synth_p = tmp_path / "synth.jsonl"
    synth_p.write_text("\n".join(json.dumps(r) for r in synth_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(
        base_manifest=base_p,
        wave_specs=[
            ("test_wave", wave_p, "real_hw_gold", None, False),
            ("wave15b", pseudo_wave_p, "real_hw_pseudo", 14, False),
            ("missing_opt", tmp_path / "does_not_exist.jsonl", "pre_engraved", None, False),
            ("test_synth", synth_p, "hw_sim", None, True),
        ],
        include_if_exists=True,
        validate_gt=True,
    )
    st = summary["stats"]
    assert st["real_hw_pseudo_dropped"] == 2
    assert all(r["domain"] != "real_hw_pseudo" for r in rows)
    assert st["dedup_image"] == 1
    assert st["quarantine_blocked"] == 2
    assert st["eval_blocklist_blocked"] == 1
    assert st["nh_slash_pitched_blocked"] == 1
    assert st["synth_20c_cap_trimmed"] >= 8
    assert len(st["missing_optional_waves"]) == 1
    assert summary["synth_hw_20c_21c_pct"] <= 65.0
    assert summary["real_hw_photo_pct"] == 60.0  # 3 photo / 5 real_hw
    assert summary["gates"]["all_gates_pass"] is True
    assert len(rows) == 8 + 1 + (10 - st["synth_20c_cap_trimmed"])
