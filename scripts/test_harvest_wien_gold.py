#!/usr/bin/env python3
"""Unit tests for scripts/harvest_wien_gold.py (offline, CPU-only, ZERO C:\\ writes)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TEMP", r"D:\tmp\wien_gold_w2\tmp")
os.environ.setdefault("TMP", r"D:\tmp\wien_gold_w2\tmp")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import harvest_wien_gold as hwg  # noqa: E402


def test_extract_d_and_op_numbers_and_hex_guards() -> None:
    assert hwg.extract_d_numbers("4_Gesänge_aus_Wilhelm_Meister,_D.877") == {"877"}
    assert hwg.extract_d_numbers("Lieder, D 957/14 (=D.2 965 A)") == {"957"}
    assert hwg.extract_op_numbers("An die Nachtigall ; op. 46, N° 4") == {"46"}
    assert hwg.extract_op_numbers("Variationen op. 56b") == {"56b"}
    assert hwg.is_hex_filename("d844d7983d5708b8.mxl") is True
    assert hwg.is_hex_filename("lc5084966.mxl") is False
    assert hwg.HEX_SHARD_RE.match("d8") is not None
    assert hwg.HEX_SHARD_RE.match("Op.46") is None


def test_exclusions_block_winterreise_and_eval_leaks() -> None:
    # Already harvested Winterreise MHc-5391 must always be excluded
    assert hwg.is_blocked_work(
        vlid="435712",
        composer="schubert",
        titles=["Winterreise", "Lieder, D 911, op. 89"],
        descriptions=[],
        vault_bl=None,
    ) is not None
    assert hwg.is_blocked_work(
        vlid="999999",
        composer="schubert",
        titles=["Some copy"],
        descriptions=["Signatur: MHc-5391"],
        vault_bl=None,
    ) is not None
    # Legitimate 19c work passes
    assert hwg.is_blocked_work(
        vlid="431883",
        composer="schubert",
        titles=["Gretchen am Spinnrade", "Lieder, D 118"],
        descriptions=[],
        vault_bl=None,
    ) is None


def test_pairing_and_cycle_narrowing_and_arrangement_filter() -> None:
    digital_idx = {
        "schubert": [
            {
                "source": "openscore_lieder",
                "license": "CC0-1.0",
                "title": "Schwanengesang,_D.957 / 14_Die_Taubenpost",
                "path": r"D:\tmp\openscore-lieder\scores\Schubert,_Franz\Schwanengesang,_D.957\14_Die_Taubenpost\lc1.mxl",
                "parent": "14_Die_Taubenpost",
                "grandparent": "Schwanengesang,_D.957",
                "d_nums": {"957"},
                "op_nums": set(),
                "norm_title": "schwanengesang 14 die taubenpost",
                "song_folder": "die taubenpost",
                "song_folder_clean": "die taubenpost",
                "norm_meta": "schwanengesang d 957 14 die taubenpost",
            },
            {
                "source": "openscore_lieder",
                "license": "CC0-1.0",
                "title": "Schwanengesang,_D.957 / 04_Ständchen",
                "path": r"D:\tmp\openscore-lieder\scores\Schubert,_Franz\Schwanengesang,_D.957\04_Ständchen\lc2.mxl",
                "parent": "04_Ständchen",
                "grandparent": "Schwanengesang,_D.957",
                "d_nums": {"957"},
                "op_nums": set(),
                "norm_title": "schwanengesang 04 standchen",
                "song_folder": "standchen",
                "song_folder_clean": "standchen",
                "norm_meta": "schwanengesang d 957 04 standchen",
            },
            {
                "source": "openscore_lieder",
                "license": "CC0-1.0",
                "title": "_ / Erlkönig,_D.328",
                "path": r"D:\tmp\openscore-lieder\scores\Schubert,_Franz\_\Erlkönig,_D.328\lc3.mxl",
                "parent": "Erlkönig,_D.328",
                "grandparent": "_",
                "d_nums": {"328"},
                "op_nums": set(),
                "norm_title": "erlkonig",
                "song_folder": "erlkonig d 328",
                "song_folder_clean": "erlkonig",
                "norm_meta": "erlkonig d 328",
            },
        ],
        "wolf": [
            {
                "source": "openscore_lieder",
                "license": "CC0-1.0",
                "title": "Eichendorff-Lieder / 13_Der_Scholar",
                "path": r"D:\tmp\openscore-lieder\scores\Wolf,_Hugo\Eichendorff-Lieder\13_Der_Scholar\lc4.mxl",
                "parent": "13_Der_Scholar",
                "grandparent": "Eichendorff-Lieder",
                "d_nums": set(),
                "op_nums": set(),
                "norm_title": "eichendorff lieder 13 der scholar",
                "song_folder": "der scholar",
                "song_folder_clean": "der scholar",
                "norm_meta": "eichendorff lieder 13 der scholar",
            }
        ],
        "brahms": [
            {
                "source": "zenodo_hauptstimme",
                "license": "MIT",
                "title": "Symphony No.2",
                "path": r"D:\tmp\fake\Brahms_Op.73_1.mxl",
                "parent": "1",
                "grandparent": "Symphony_No.2,_Op.73",
                "d_nums": set(),
                "op_nums": {"73"},
                "norm_title": "symphony no 2",
                "song_folder": "1",
                "song_folder_clean": "1",
                "norm_meta": "symphony no 2 op 73",
            }
        ],
    }

    # Schubert D 957/14 narrows cleanly to Die Taubenpost (not Ständchen)
    cands, reason = hwg.match_wien_record(
        {"titles": ["[Die Taubenpost]", "Lieder, D 957/14 (=D.2 965 A)"]},
        "schubert",
        digital_idx,
    )
    assert len(cands) == 1
    assert "Taubenpost" in cands[0]["parent"]
    assert reason == "D.957"

    # Solo cello arrangement of Erlkönig is rejected
    cands_arr, _ = hwg.match_wien_record(
        {"titles": ["Übertrag des Erlkönig von Franz Schubert [D 328] : für Cello alleine"]},
        "schubert",
        digital_idx,
    )
    assert cands_arr == []

    # Hugo Wolf title match
    cands_w, reason_w = hwg.match_wien_record(
        {"titles": ["Der Scholar : No. 16", "Gedichte von Joseph von Eichendorff <Der Scholar>"]},
        "wolf",
        digital_idx,
    )
    assert len(cands_w) == 1
    assert "Scholar" in cands_w[0]["parent"]
    assert reason_w.startswith("title:")

    # Brahms Symphony No. 2 match
    cands_b, reason_b = hwg.match_wien_record(
        {"titles": ["2. Symphonie : D-Dur"]},
        "brahms",
        digital_idx,
    )
    assert len(cands_b) == 1
    assert reason_b == "symphony:Op.73"


def test_extract_iiif_canvases_clamps_width_without_upscaling() -> None:
    manifest = {
        "sequences": [
            {
                "canvases": [
                    {
                        "label": "1r",
                        "width": 3200,
                        "height": 2400,
                        "images": [
                            {"resource": {"service": {"@id": "https://example.org/i3f/100"}}}
                        ],
                    },
                    {
                        "label": "1v",
                        "width": 1200,
                        "height": 900,
                        "images": [
                            {"resource": {"service": {"@id": "https://example.org/i3f/101"}}}
                        ],
                    },
                ]
            }
        ]
    }
    cvs = hwg.extract_iiif_canvases(manifest, target_width=1800)
    assert len(cvs) == 2
    assert cvs[0]["image_url"] == "https://example.org/i3f/100/full/1800,/0/default.jpg"
    assert cvs[1]["image_url"] == "https://example.org/i3f/101/full/full/0/default.jpg"
