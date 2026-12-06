"""CPU unit tests for tmp-train/mvd/build_iter27_manifest.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import build_iter27_manifest as b27  # noqa: E402


VALID_BK = "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
VALID_UNPITCHED_SLASH_BK = (
    "<schema:full> <staff-def> clef-perc-2 key+0 time-4-4 "
    "unpitched quarter B 4 nh-slash unpitched quarter B 4 nh-slash "
    "unpitched half B 4 nh-slash bar"
)
LEAKED_PITCHED_SLASH_BK = (
    "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 nh-slash quarter D 4 quarter E 4 quarter F 4 bar"
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_merge_dedup_layer_mask_blocklist_and_nh_slash_gate(tmp_path: Path):
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            {
                "image": "D:/data/p1.png",
                "sha256": "aaa111",
                "bekerns": [VALID_BK],
                "domain": "printed",
                "era": "19c",
                "capture": "clean",
                "width": 1654,
                "height": 2338,
                "layer_mask": 15,
            },
            {
                "image": "D:/data/p2_perc.png",
                "sha256": "bbb222",
                "bekerns": [VALID_UNPITCHED_SLASH_BK],
                "domain": "printed",
                "era": "20c_21c",
                "capture": "photo",
                "width": 1654,
                "height": 2338,
                "layer_mask": 15,
            },
            # Pure-pitched nh-slash leak MUST be blocked
            {
                "image": "D:/data/p3_bad_slash.png",
                "sha256": "ccc333",
                "bekerns": [LEAKED_PITCHED_SLASH_BK],
                "domain": "printed",
                "era": "20c_21c",
                "capture": "clean",
                "layer_mask": 15,
            },
            # Negative control row with empty bekerns MUST be preserved
            {
                "image": "D:/data/nc_blank.png",
                "sha256": "ddd444",
                "bekerns": [],
                "domain": "neg_control",
                "capture": "photo",
                "layer_mask": 15,
            },
        ],
    )
    wave13 = _write_jsonl(
        tmp_path / "wave13.jsonl",
        [
            # layer_mask=15 on wave13 MUST be forced to 14!
            {
                "image": "D:/data/hw_w13_01.png",
                "sha256": "eee555",
                "bekerns": [VALID_BK],
                "domain": "real_hw_pseudo",
                "era": "19c",
                "capture": "photo",
                "width": 1600,
                "height": 2200,
                "layer_mask": 15,
            },
            # Duplicate sha256 of base p1 MUST be dropped
            {
                "image": "D:/data/hw_w13_dup_sha.png",
                "sha256": "aaa111",
                "bekerns": [VALID_BK],
                "domain": "real_hw_pseudo",
                "era": "19c",
                "capture": "photo",
                "layer_mask": 15,
            },
            # EvalBlocklist leak (mozart-k458) MUST be dropped
            {
                "image": "D:/data/hw-mozart-k458-p1.png",
                "sha256": "fff666",
                "bekerns": [VALID_BK],
                "domain": "real_hw_pseudo",
                "era": "<=18c",
                "capture": "photo",
                "layer_mask": 14,
            },
        ],
    )
    wave14a = _write_jsonl(
        tmp_path / "wave14a.jsonl",
        [
            {
                "image": "D:/data/hw_w14a_01.png",
                "sha256": "ggg777",
                "bekerns": [VALID_BK],
                "domain": "real_hw_pseudo",
                "era": "20c_21c",
                "capture": "photo",
                "width": 1600,
                "height": 2200,
                "layer_mask": 14,
            },
        ],
    )
    wave15b = _write_jsonl(
        tmp_path / "wave15b.jsonl",
        [
            {
                "image": "D:/data/hw_w15b_land.png",
                "sha256": "hhh888",
                "bekerns": [VALID_BK],
                "domain": "real_hw_pseudo",
                "era": "20c_21c",
                "capture": "photo",
                "width": 2400,
                "height": 1600,
                "layer_mask": 15,  # must be forced to 14
            },
        ],
    )

    rows, summary = b27.build_iter27_manifest(
        base_manifest=base,
        wave13_manifest=wave13,
        wave14a_manifest=wave14a,
        wave15b_manifest=wave15b,
        validate_gt=True,
    )

    assert len(rows) == 6  # 3 valid base + 1 w13 + 1 w14a + 1 w15b
    st = summary["stats"]
    assert st["nh_slash_pitched_blocked"] == 1
    assert st["dedup_sha256"] == 1
    assert st["eval_blocklist_blocked"] == 1
    assert st["vault60_blocked"] == 0
    assert st["layer_mask_forced_14"] == 2  # wave13 + wave15b

    by_img = {r["image"]: r for r in rows}
    assert by_img["D:/data/hw_w13_01.png"]["layer_mask"] == 14
    assert by_img["D:/data/hw_w14a_01.png"]["layer_mask"] == 14
    assert by_img["D:/data/hw_w15b_land.png"]["layer_mask"] == 14
    assert by_img["D:/data/p1.png"]["layer_mask"] == 15

    v5 = summary["variance_v5"]
    assert v5["real_hw_total"] == 3
    assert v5["real_hw_era_gates_pass"] is True
    assert v5["orientation_counts"]["landscape"] == 1


def test_synth_extra_cap_and_cli_dry_run_and_write(tmp_path: Path):
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            {
                "image": "D:/data/base0.png",
                "bekerns": [VALID_BK],
                "domain": "printed",
                "era": "19c",
                "capture": "clean",
                "layer_mask": 15,
            }
        ],
    )
    w13 = _write_jsonl(tmp_path / "w13.jsonl", [])
    w14 = _write_jsonl(tmp_path / "w14.jsonl", [])
    d17 = _write_jsonl(
        tmp_path / "d17.jsonl",
        [
            {
                "image": f"D:/data/d17_{i}.png",
                "bekerns": [VALID_BK],
                "domain": "synth_hw",
                "era": "20c_21c",
                "capture": "photo",
                "layer_mask": 15,
            }
            for i in range(10)
        ],
    )

    out_path = tmp_path / "iter27_out.jsonl"
    rc_dry = b27.main([
        "--base-manifest", str(base),
        "--wave13-manifest", str(w13),
        "--wave14a-manifest", str(w14),
        "--exp-d17-d20-manifests", str(d17),
        "--max-synth-hw-extra", "4",
        "--out", str(out_path),
        "--dry-run",
    ])
    assert rc_dry == 0
    assert not out_path.exists()

    rc_real = b27.main([
        "--base-manifest", str(base),
        "--wave13-manifest", str(w13),
        "--wave14a-manifest", str(w14),
        "--exp-d17-d20-manifests", str(d17),
        "--max-synth-hw-extra", "4",
        "--out", str(out_path),
    ])
    assert rc_real == 0
    assert out_path.is_file()
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5  # 1 base + 4 capped synth_hw
