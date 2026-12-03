#!/usr/bin/env python3
"""CPU-only unit tests for ``system_strip_fallback.py``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from system_strip_fallback import (
    SYS_TOKEN,
    decode_with_strip_fallback,
    extract_system_bands,
    should_trigger_strip_fallback,
    stitch_strip_bekerns,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_multisystem_page(
    n_systems: int = 4,
    width: int = 1000,
    height: int = 1400,
    staff_space: int = 10,
) -> Image.Image:
    """Render a crisp synthetic multi-system 5-line staff page on white paper."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    margin_x = int(width * 0.08)
    x0, x1 = margin_x, width - margin_x
    margin_y = int(height * 0.08)
    usable_h = height - 2 * margin_y
    pitch = usable_h / float(max(1, n_systems))

    for s in range(n_systems):
        y_center = margin_y + (s + 0.5) * pitch
        y_top = int(round(y_center - 2.0 * staff_space))
        for line_idx in range(5):
            y = y_top + line_idx * staff_space
            draw.line([(x0, y), (x1, y)], fill=(15, 15, 15), width=2)
        # Left & right barlines + a few noteheads so vertical ink also exists
        y_bot = y_top + 4 * staff_space
        draw.line([(x0, y_top), (x0, y_bot)], fill=(15, 15, 15), width=2)
        draw.line([(x1, y_top), (x1, y_bot)], fill=(15, 15, 15), width=2)
        for nx in range(x0 + 80, x1 - 40, 120):
            draw.ellipse(
                [nx - 5, y_top + staff_space - 4, nx + 5, y_top + staff_space + 4],
                fill=(15, 15, 15),
            )
    return img


def _make_soft_band_page(
    n_bands: int = 3,
    width: int = 600,
    height: int = 900,
) -> Image.Image:
    """Render soft gray horizontal bands (no 5-line staves) to exercise horiz_proj fallback."""
    arr = np.full((height, width, 3), 245, dtype=np.uint8)
    centers = [int(height * (i + 0.5) / n_bands) for i in range(n_bands)]
    for c in centers:
        arr[c - 18 : c + 18, 40 : width - 40, :] = 60
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1. Trigger Logic Tests
# ---------------------------------------------------------------------------


def test_should_trigger_on_not_hit_eos() -> None:
    assert should_trigger_strip_fallback(False, 4, 4.0, ["clef-G-2"]) is True
    assert should_trigger_strip_fallback(False, 6, 4.0, ["clef-G-2"]) is True
    assert should_trigger_strip_fallback(False, 1, None, []) is True


def test_should_trigger_on_under_emitted_sys() -> None:
    # sys_pred=5.0 -> round=5 -> threshold=4; < 4 triggers, >= 4 does not
    assert should_trigger_strip_fallback(True, 3, 5.0, ["clef-G-2"]) is True
    assert should_trigger_strip_fallback(True, 4, 5.0, ["clef-G-2"]) is False
    assert should_trigger_strip_fallback(True, 5, 5.0, ["clef-G-2"]) is False

    # Rounding boundary: sys_pred=4.6 -> round=5 -> threshold=4
    assert should_trigger_strip_fallback(True, 3, 4.6, ["clef-G-2"]) is True
    assert should_trigger_strip_fallback(True, 4, 4.6, ["clef-G-2"]) is False

    # sys_pred=4.4 -> round=4 -> threshold=3
    assert should_trigger_strip_fallback(True, 2, 4.4, ["clef-G-2"]) is True
    assert should_trigger_strip_fallback(True, 3, 4.4, ["clef-G-2"]) is False


def test_should_not_trigger_when_ok_or_invalid_sys_pred() -> None:
    assert should_trigger_strip_fallback(True, 3, None, ["clef-G-2"]) is False
    assert should_trigger_strip_fallback(True, 0, float("nan"), []) is False
    assert should_trigger_strip_fallback(True, 0, float("inf"), []) is False
    assert should_trigger_strip_fallback(True, 0, 0.0, []) is False
    assert should_trigger_strip_fallback(True, 0, -2.0, []) is False


def test_should_trigger_infers_emitted_sys_from_toks_when_none() -> None:
    # 2 systems emitted (1 <sys>), sys_pred=4.0 -> threshold=3 -> 2 < 3 -> True
    toks_2sys = ["clef-G-2", "quarter", "C", "4", SYS_TOKEN, "quarter", "D", "4"]
    assert should_trigger_strip_fallback(True, None, 4.0, toks_2sys) is True

    # 3 systems emitted (2 <sys>), sys_pred=4.0 -> threshold=3 -> 3 < 3 is False
    toks_3sys = toks_2sys + [SYS_TOKEN, "quarter", "E", "4"]
    assert should_trigger_strip_fallback(True, None, 4.0, toks_3sys) is False


# ---------------------------------------------------------------------------
# 2. Band Extraction Tests
# ---------------------------------------------------------------------------


def test_extract_system_bands_visual_multisystem() -> None:
    img = _make_synthetic_multisystem_page(n_systems=4, width=1000, height=1400, staff_space=10)
    bands = extract_system_bands(img, sys_y_centers=None, pad_sp_mult=2.5)
    assert len(bands) == 4
    w, h = img.size
    prev_center = -1.0
    for b in bands:
        y0, y1 = b["box"]
        assert 0 <= y0 < y1 <= h
        assert b["y0"] == y0 and b["y1"] == y1
        assert b["source"] in ("visual_topo", "horiz_proj")
        crop = b["crop"]
        assert isinstance(crop, Image.Image)
        assert crop.mode == "RGB"
        assert crop.size == (w, y1 - y0)
        # Band must contain actual dark staff ink
        assert np.asarray(crop).min() < 100
        center = 0.5 * (y0 + y1)
        assert center > prev_center
        prev_center = center


def test_extract_system_bands_horiz_proj_fallback() -> None:
    img = _make_soft_band_page(n_bands=3, width=600, height=900)
    bands = extract_system_bands(img, sys_y_centers=None, pad_sp_mult=2.5)
    assert len(bands) == 3
    for b in bands:
        assert b["source"] == "horiz_proj"
        assert b["crop"].mode == "RGB"
        assert 0 <= b["y0"] < b["y1"] <= 900


def test_extract_system_bands_from_sys_y_centers_norm_and_px() -> None:
    img = _make_synthetic_multisystem_page(n_systems=4, width=800, height=1200)
    norm_centers = [0.125, 0.375, 0.625, 0.875]
    px_centers = [c * 1200.0 for c in norm_centers]

    bands_norm = extract_system_bands(img, sys_y_centers=norm_centers, pad_sp_mult=2.5)
    bands_px = extract_system_bands(img, sys_y_centers=px_centers, pad_sp_mult=2.5)

    assert len(bands_norm) == 4
    assert len(bands_px) == 4
    assert [b["box"] for b in bands_norm] == [b["box"] for b in bands_px]
    for b in bands_norm:
        assert b["source"] == "sys_y_centers"
        assert b["crop"].mode == "RGB"
        assert 0 <= b["y0"] < b["y1"] <= 1200

    # Zero padding must be strictly non-overlapping
    bands_nopad = extract_system_bands(img, sys_y_centers=norm_centers, pad_sp_mult=0.0)
    for i in range(len(bands_nopad) - 1):
        assert bands_nopad[i]["y1"] <= bands_nopad[i + 1]["y0"]


def test_extract_system_bands_blank_page_fallback() -> None:
    blank = Image.new("L", (400, 600), 255)
    bands = extract_system_bands(blank, sys_y_centers=None, pad_sp_mult=2.5)
    assert len(bands) == 1
    assert bands[0]["box"] == (0, 600)
    assert bands[0]["source"] == "full_page_fallback"
    assert bands[0]["crop"].mode == "RGB"
    assert bands[0]["crop"].size == (400, 600)


# ---------------------------------------------------------------------------
# 3. Stitching, Header Carry-Forward & <schema:full> Tests
# ---------------------------------------------------------------------------


def test_stitch_preserves_schema_full_on_sys0_only() -> None:
    strips = [
        ["<bos>", "<schema:full>", "clef-G-2", "key-1", "time-4-4", "quarter", "C", "4", "bar", "<eos>"],
        ["<bos>", "<schema:full>", "clef-G-2", "key-1", "time-4-4", "quarter", "D", "4", "bar", "<eos>"],
        ["<schema:full>", "clef-G-2", "key-1", "time-4-4", "quarter", "E", "4", "bar"],
    ]
    out = stitch_strip_bekerns(strips)
    assert out[0] == "<schema:full>"
    assert out.count("<schema:full>") == 1
    assert out.count(SYS_TOKEN) == 2
    assert "<bos>" not in out and "<eos>" not in out and "<pad>" not in out


def test_stitch_carries_forward_omitted_headers() -> None:
    strips = [
        ["<schema:full>", "clef-G-2", "key+2", "time-3-4", "voice-1", "quarter", "D", "4", "bar"],
        # Continuation omits time-3-4 (classic notation: clef + key printed, meter omitted)
        ["clef-G-2", "key+2", "voice-1", "quarter", "E", "4", "bar"],
        # Continuation omits ALL headers
        ["voice-1", "quarter", "F", "4", "bar"],
        # Continuation omits key & time, keeps only clef
        ["clef-G-2", "voice-1", "quarter", "G", "4", "bar"],
    ]
    out = stitch_strip_bekerns(strips)
    # Split back by <sys> to inspect each system cleanly
    systems: List[List[str]] = [[]]
    for t in out:
        if t == SYS_TOKEN:
            systems.append([])
        else:
            systems[-1].append(t)

    assert len(systems) == 4
    assert systems[0][:5] == ["<schema:full>", "clef-G-2", "key+2", "time-3-4", "voice-1"]
    assert systems[1][:4] == ["clef-G-2", "key+2", "time-3-4", "voice-1"]
    assert systems[2][:4] == ["clef-G-2", "key+2", "time-3-4", "voice-1"]
    assert systems[3][:4] == ["clef-G-2", "key+2", "time-3-4", "voice-1"]


def test_stitch_tracks_mid_page_key_time_change_and_multistaff() -> None:
    strips = [
        [
            "<schema:full>",
            "clef-G-2", "key-2", "time-4-4",
            "clef-F-4", "key-2", "time-4-4",
            "voice-1", "quarter", "B", "4", "bar",
            "key+1", "time-6-8", "eighth", "G", "4", "bar",
        ],
        # Next strip omits all headers -> should carry forward updated key+1 and time-6-8
        ["voice-1", "eighth", "A", "4", "bar"],
        # Empty strip should be ignored cleanly
        [],
        ["<bos>", "<eos>"],
    ]
    out = stitch_strip_bekerns(strips)
    assert out.count(SYS_TOKEN) == 1
    sys1 = out[out.index(SYS_TOKEN) + 1 :]
    assert "clef-G-2" in sys1[:6]
    assert "clef-F-4" in sys1[:6]
    assert "key+1" in sys1[:6]
    assert "time-6-8" in sys1[:6]
    assert "key-2" not in sys1
    assert "time-4-4" not in sys1


# ---------------------------------------------------------------------------
# 4. End-to-End Mock Decode Tests
# ---------------------------------------------------------------------------


def test_decode_with_strip_fallback_skips_when_gate_closed() -> None:
    img = _make_synthetic_multisystem_page(n_systems=3, width=900, height=1100)
    calls = 0

    def _mock_decode(_crop: Image.Image) -> List[str]:
        nonlocal calls
        calls += 1
        return ["quarter", "C", "4"]

    full_toks = ["<schema:full>", "clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    res = decode_with_strip_fallback(
        img,
        _mock_decode,
        hit_eos=True,
        emitted_sys=3,
        sys_pred=3.2,
        full_page_toks=full_toks,
    )
    assert res["used_strip_fallback"] is False
    assert res["n_bands"] == 0
    assert res["band_boxes"] == []
    assert res["stitched_toks"] == full_toks
    assert calls == 0


def test_decode_with_strip_fallback_end_to_end_triggered() -> None:
    img = _make_synthetic_multisystem_page(n_systems=3, width=1000, height=1200, staff_space=10)
    seen_sizes: List[tuple] = []
    notes = ["C", "D", "E", "F", "G"]

    def _mock_decode(crop: Image.Image) -> List[str]:
        idx = len(seen_sizes)
        seen_sizes.append(crop.size)
        if idx == 0:
            return ["<schema:full>", "clef-G-2", "key-1", "time-4-4", "quarter", notes[idx], "4", "bar"]
        # Continuation strips omit time-4-4 and redundantly emit <schema:full>
        return ["<schema:full>", "clef-G-2", "key-1", "quarter", notes[idx], "4", "bar"]

    res = decode_with_strip_fallback(
        img,
        _mock_decode,
        sys_y_centers=None,
        hit_eos=False,
        emitted_sys=1,
        sys_pred=3.0,
        full_page_toks=["clef-G-2", "quarter", "C", "4"],
    )
    assert res["used_strip_fallback"] is True
    assert res["n_bands"] == 3
    assert len(res["band_boxes"]) == 3
    assert len(seen_sizes) == 3
    stitched = res["stitched_toks"]
    assert stitched[0] == "<schema:full>"
    assert stitched.count("<schema:full>") == 1
    assert stitched.count(SYS_TOKEN) == 2
    assert stitched.count("time-4-4") == 3
    assert "C" in stitched and "D" in stitched and "E" in stitched


def test_decode_with_strip_fallback_empty_reverts_to_full_page() -> None:
    img = _make_soft_band_page(n_bands=2, width=500, height=700)
    full_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"]
    res = decode_with_strip_fallback(
        img,
        lambda _crop: [],
        sys_y_centers=[0.25, 0.75],
        hit_eos=False,
        emitted_sys=1,
        sys_pred=2.0,
        full_page_toks=full_toks,
    )
    assert res["used_strip_fallback"] is False
    assert res["stitched_toks"] == full_toks
    assert res["n_bands"] == 2


def test_decode_with_strip_fallback_rejects_under_segmented_bands() -> None:
    """Probe C guard: 2-band under-segmentation on a dense page must revert with 0 strip decode calls."""
    img = _make_soft_band_page(n_bands=2, width=500, height=700)
    full_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    calls = 0

    def _should_not_run(_crop: Image.Image) -> List[str]:
        nonlocal calls
        calls += 1
        return ["quarter", "D", "4"]

    res = decode_with_strip_fallback(
        img,
        _should_not_run,
        sys_y_centers=[0.25, 0.75],
        hit_eos=False,
        emitted_sys=2,
        sys_pred=6.0,
        full_page_toks=full_toks,
    )
    assert res["used_strip_fallback"] is False
    assert res["n_bands"] == 2
    assert res["stitched_toks"] == full_toks
    assert res["trigger_reason"] == "under_segmented_bands(2_lt_5)"
    assert calls == 0
