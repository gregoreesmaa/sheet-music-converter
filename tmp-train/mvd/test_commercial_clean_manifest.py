"""Unit tests for build_commercial_clean_manifest.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import build_commercial_clean_manifest as bcm


@pytest.mark.parametrize(
    ("row", "expected_cat"),
    [
        (
            {
                "source": "debussy_train_pages_7sys",
                "image": "D:/tmp/debussy-omr/train_pages/page1.jpg",
                "domain": "real_hw_archival",
            },
            "bnf_gallica_nc",
        ),
        (
            {
                "source": "rism_hw",
                "image": "D:/tmp/archive/gallica_bnf_ms01.jpg",
            },
            "bnf_gallica_nc",
        ),
        (
            {
                "source": "real_hw",
                "image": "D:/tmp/iter16b_ready_data/pages/12148_btv1b10860171f_f43.jpg",
            },
            "bnf_gallica_nc",
        ),
        (
            {
                "source": "openewld_jazz",
                "image": "D:/tmp/corpus10x/openewld/scores/autumn_leaves.png",
            },
            "openewld_eu_life70",
        ),
        (
            {
                "source": "muscima_hw",
                "image": "D:/tmp/corpus10x-NC/cvc-muscima/w-01/p001.png",
            },
            "cvc_muscima_nc",
        ),
        (
            {
                "source": "third_party",
                "image": "D:/tmp/scores/piece01.png",
                "license": "CC-BY-NC-4.0",
            },
            "nc_nd_inc_license",
        ),
        (
            {
                "source": "third_party",
                "image": "D:/tmp/scores/piece02.png",
                "license": "NC",
            },
            "nc_nd_inc_license",
        ),
        (
            {
                "source": "third_party",
                "image": "D:/tmp/scores/piece03.png",
                "license": "CC-BY-ND-4.0",
            },
            "nc_nd_inc_license",
        ),
        (
            {
                "source": "third_party",
                "image": "D:/tmp/scores/piece04.png",
                "license": "InC",
            },
            "nc_nd_inc_license",
        ),
    ],
)
def test_classify_banned_row_catches_non_commercial_and_risky(row: dict, expected_cat: str) -> None:
    assert bcm.classify_banned_row(row) == expected_cat


@pytest.mark.parametrize(
    "row",
    [
        {
            "source": "iter14_base",
            "image": "D:/tmp/iter15_local_data/pages/shard_00/p_000000.jpg",
            "domain": "legacy_printed",
            "license": "CC0-1.0",
        },
        {
            "source": "hwsim_v09",
            "image": "D:/tmp/hw-score-sim/pages/sim_001.jpg",
            "domain": "hw_sim",
            "license": "Public Domain",
        },
        {
            "source": "rism_gold_modelfree_v2.4",
            "image": "D:/tmp/rism-gold/D-B_467301226_c01.jpg",
            "domain": "real_hw_archival",
            "license": "PDM 1.0",
        },
        {
            "source": "nifc_polish_scores",
            "image": "D:/tmp/nifc/chopin_op10_p01.jpg",
            "license": "CC-BY-4.0",
        },
        {
            "source": "nifc_hw",
            "image": "D:/tmp/nifc_hw/ms_01.jpg",
            "license": "EU-2019/1024-Art14 / POPC-2.3.2-PD",
        },
    ],
)
def test_classify_banned_row_preserves_commercial_clean(row: dict) -> None:
    assert bcm.classify_banned_row(row) is None


def test_filter_manifest_end_to_end(tmp_path: Path) -> None:
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    sum_path = tmp_path / "summary.json"
    rows = [
        {"source": "iter14_base", "image": "p1.jpg", "license": "CC0-1.0"},
        {"source": "hwsim_v09", "image": "p2.jpg", "license": "Public Domain"},
        {"source": "debussy_train_pages_7sys", "image": "debussy_12148_btv1b10860171f_f43.jpg"},
        {"source": "openewld_jazz", "image": "D:/tmp/corpus10x/openewld/a.jpg"},
        {"source": "muscima", "image": "D:/tmp/corpus10x-NC/cvc-muscima/a.jpg"},
        {"source": "other", "image": "x.jpg", "license": "CC-BY-NC-SA-4.0"},
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = bcm.filter_manifest(in_path, out_path, sum_path)
    assert summary["total_input_rows"] == 6
    assert summary["total_kept_rows"] == 2
    assert summary["total_removed_rows"] == 4
    assert summary["banned_rows_in_output"] == 0
    assert summary["removed_by_category"] == {
        "bnf_gallica_nc": 1,
        "openewld_eu_life70": 1,
        "cvc_muscima_nc": 1,
        "nc_nd_inc_license": 1,
    }
    kept = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["source"] for r in kept] == ["iter14_base", "hwsim_v09"]

    # Guard against accidental in-place overwrite
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        bcm.filter_manifest(in_path, in_path, sum_path)
