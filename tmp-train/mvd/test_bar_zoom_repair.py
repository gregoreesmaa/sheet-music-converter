"""CPU unit tests for Step 1 zero-retrain high-res broken-bar repair (bar_zoom_repair.py)."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bar_zoom_repair as bzr
import eval_uni_northstar_infer as nsi


def _make_blank_score_rgb(w: int = 1200, h: int = 1600) -> np.ndarray:
    rng = np.random.default_rng(7)
    arr = np.full((h, w, 3), 248, dtype=np.uint8)
    # Draw crisp dark horizontal staff bands for 3 systems
    for frac in (0.16, 0.48, 0.80):
        sy = int(round(frac * h))
        if sy + 45 >= h:
            continue
        for line_i in range(5):
            y = sy + line_i * 10
            arr[y : y + 2, 80 : w - 80, :] = 20
        # Add minor note ink blobs so image isn't uniform
        arr[sy : sy + 40, 200:220, :] = rng.integers(10, 40, size=(40, 20, 3), dtype=np.uint8)
    return arr


def test_find_broken_meter_bars_exempts_valid_pickup_multirest_and_final():
    tokens = [
        "<schema:full>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        # Bar 0: opening anacrusis (1 beat in 4/4) -> exempt
        "quarter",
        "C",
        "4",
        "bar",
        # Bar 1: exact 4/4
        "whole",
        "D",
        "4",
        "bar",
        # Bar 2: <multirest> 4 -> exempt
        "<multirest>",
        "multirest-4",
        "bar",
        # Bar 3: explicit <pickup> -> exempt
        "<pickup>",
        "half",
        "E",
        "4",
        "bar",
        # Bar 4: bar-rest -> exact 4/4
        "bar-rest",
        "bar",
        "<sys>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        # Bar 0 of sys 1: exact 4/4 with triplet (1.0) + dotted quarter (1.5) + quarter (1.0) + eighth (0.5) = 4.0
        "tup-open-3:2",
        "eighth",
        "C",
        "4",
        "eighth",
        "D",
        "4",
        "eighth",
        "E",
        "4",
        "tup-close",
        "quarter",
        "F",
        "4",
        "dot",
        "quarter",
        "G",
        "4",
        "eighth",
        "A",
        "4",
        "bar",
        # Bar 1 of sys 1: partial final bar (3 beats before bar-light-heavy) -> exempt
        "half",
        "B",
        "4",
        "quarter",
        "C",
        "5",
        "bar-light-heavy",
    ]
    assert bzr.find_broken_meter_bars(tokens) == []

    # Zero broken bars -> repair_broken_bars_highres is an instant no-op with 0 decode calls
    calls = 0

    def _never_called(*_a, **_kw):
        nonlocal calls
        calls += 1
        raise AssertionError("decode_band_fn must not be called when 0 bars are broken")

    rgb = _make_blank_score_rgb()
    out_toks, stats = bzr.repair_broken_bars_highres(
        tokens,
        rgb,
        [(0.12, 0.25), (0.42, 0.55)],
        _never_called,
    )
    assert calls == 0
    assert out_toks == tokens
    assert stats["n_broken_found"] == 0
    assert stats["n_decode_calls"] == 0
    assert stats["n_repaired"] == 0


def test_repair_single_broken_bar_highres_preserves_siblings_bit_for_bit():
    sys0 = [
        "<schema:full>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "4",
        "bar",
        "half",
        "D",
        "4",
        "half",
        "E",
        "4",
        "bar",
    ]
    # System 1 omits time-4-4 (inherited from System 0); bar 1 is broken (3/4 in 4/4)!
    sys1_hdr = ["<staff-def>", "lines-5", "clef-G2", "key0"]
    sys1_bar0 = ["quarter", "F", "4", "quarter", "G", "4", "half", "A", "4", "bar"]
    sys1_bar1_broken = ["half", "B", "4", "quarter", "C", "5", "bar"]  # 3.0 beats != 4.0
    sys1_bar2 = ["whole", "D", "5", "bar"]
    sys2 = [
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "whole",
        "E",
        "5",
        "bar-light-heavy",
    ]
    orig_tokens = sys0 + ["<sys>"] + sys1_hdr + sys1_bar0 + sys1_bar1_broken + sys1_bar2 + ["<sys>"] + sys2

    broken = bzr.find_broken_meter_bars(orig_tokens)
    assert len(broken) == 1
    assert broken[0]["sys_idx"] == 1
    assert broken[0]["bar_idx"] == 1
    assert broken[0]["actual_beats"] == pytest.approx(3.0)
    assert broken[0]["expected_beats"] == pytest.approx(4.0)
    assert broken[0]["reason"] == "underfill"
    assert orig_tokens[broken[0]["tok_start"] : broken[0]["tok_end"]] == sys1_bar1_broken

    rgb = _make_blank_score_rgb(w=1200, h=1600)
    sys_y_norms = [(0.14, 0.22), (0.45, 0.53), (0.76, 0.84)]
    recorded_calls = []

    def _mock_decode_band(band_rgb, *, y_range_norm, scale_id):
        recorded_calls.append(
            {
                "shape": band_rgb.shape,
                "dtype": band_rgb.dtype,
                "y_range_norm": list(y_range_norm),
                "scale_id": scale_id,
            }
        )
        # Deliberately change bar 0 & bar 2 pitches in the band decode to prove ONLY bar 1 is spliced!
        return (
            sys1_hdr
            + ["whole", "A", "3", "bar"]
            + ["half", "B", "4", "dot", "quarter", "C", "5", "bar"]  # 3.0 + 1.0 = 4.0 exact!
            + ["whole", "F", "5", "bar"]
        )

    repaired, stats = bzr.repair_broken_bars_highres(
        orig_tokens,
        rgb,
        sys_y_norms,
        _mock_decode_band,
        est_sp_px=10.0,
    )

    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert call["scale_id"] == 1
    assert call["dtype"] == np.uint8
    assert call["shape"][2] == 3
    # Native 1200px @ 10 px/sp upscaled toward 16 px/sp -> 1920px wide (within 2496x1024)
    assert call["shape"][1] == 1920
    assert call["shape"][0] <= 1024
    assert call["shape"][0] * call["shape"][1] <= 2496 * 1024
    # Padded strictly around [0.45, 0.53]
    assert call["y_range_norm"][0] < 0.45
    assert call["y_range_norm"][1] > 0.53

    expected_repaired_bar1 = ["half", "B", "4", "dot", "quarter", "C", "5", "bar"]
    expected_tokens = (
        sys0 + ["<sys>"] + sys1_hdr + sys1_bar0 + expected_repaired_bar1 + sys1_bar2 + ["<sys>"] + sys2
    )
    assert repaired == expected_tokens
    assert bzr.find_broken_meter_bars(repaired) == []
    assert stats["n_broken_found"] == 1
    assert stats["n_systems_cropped"] == 1
    assert stats["n_decode_calls"] == 1
    assert stats["n_repaired"] == 1
    assert stats["n_rejected"] == 0


def test_repair_groups_multiple_broken_bars_in_same_system():
    tokens = [
        "<schema:full>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "4",
        "bar",
        "half",
        "D",
        "4",
        "bar",  # bar 1: 2.0 != 4.0 (underfill)
        "whole",
        "E",
        "4",
        "bar",
        "whole",
        "F",
        "4",
        "quarter",
        "G",
        "4",
        "bar",  # bar 3: 5.0 != 4.0 (overfill)
        "whole",
        "A",
        "4",
        "bar",
    ]
    rgb = _make_blank_score_rgb(w=1000, h=800)
    decode_calls = 0

    def _mock_decode_band(_band_rgb, *, y_range_norm, scale_id):
        nonlocal decode_calls
        decode_calls += 1
        assert scale_id == 1
        assert 0.0 <= y_range_norm[0] < y_range_norm[1] <= 1.0
        return [
            "<staff-def>",
            "lines-5",
            "clef-G2",
            "key0",
            "time-4-4",
            "whole",
            "C",
            "4",
            "bar",
            "whole",
            "D",
            "4",
            "bar",
            "whole",
            "E",
            "4",
            "bar",
            "whole",
            "F",
            "4",
            "bar",
            "whole",
            "A",
            "4",
            "bar",
        ]

    repaired, stats = bzr.repair_broken_bars_highres(
        tokens,
        rgb,
        [0.45],  # scalar center sys_y_norm supported too
        _mock_decode_band,
        est_sp_px=10.0,
    )
    assert decode_calls == 1
    assert stats["n_broken_found"] == 2
    assert stats["n_systems_cropped"] == 1
    assert stats["n_repaired"] == 2
    assert bzr.find_broken_meter_bars(repaired) == []


def test_splice_rejects_wrong_beat_sum_or_mismatched_staff_count_or_time_corrupt():
    # 1. Two-staff grand staff score: bar 1 has 3/4 in staff 1 (4/4 in staff 0)
    orig_2staff = [
        "<schema:full>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "<staff-def>",
        "lines-5",
        "clef-F4",
        "key0",
        "time-4-4",
        # Bar 0 (valid 2 staves)
        "whole",
        "C",
        "5",
        "<staff>",
        "whole",
        "C",
        "3",
        "bar",
        # Bar 1 (broken staff 1: 3.0 beats in 4/4)
        "whole",
        "D",
        "5",
        "<staff>",
        "half",
        "D",
        "3",
        "quarter",
        "E",
        "3",
        "bar",
        # Bar 2 (valid 2 staves)
        "whole",
        "E",
        "5",
        "<staff>",
        "whole",
        "E",
        "3",
        "bar",
    ]
    broken = bzr.find_broken_meter_bars(orig_2staff)
    assert len(broken) == 1
    assert broken[0]["bar_idx"] == 1

    # Reject A: candidate bar STILL has wrong beat sum (3.5 beats instead of 4.0)
    still_broken = [
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "<staff-def>",
        "lines-5",
        "clef-F4",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "5",
        "<staff>",
        "whole",
        "C",
        "3",
        "bar",
        "whole",
        "D",
        "5",
        "<staff>",
        "half",
        "D",
        "3",
        "dot",
        "eighth",
        "E",
        "3",
        "bar",  # 3.5 != 4.0!
    ]
    res_a, acc_a = bzr.splice_repaired_bar(orig_2staff, 0, 1, still_broken)
    assert acc_a is False
    assert res_a == orig_2staff

    # Reject B: candidate bar dropped staff 1 (only 1 staff instead of 2, even though beat sum is 4.0!)
    wrong_staff_count = [
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "5",
        "bar",
        "whole",
        "D",
        "5",
        "bar",  # 1 staff != 2 staves!
    ]
    res_b, acc_b = bzr.splice_repaired_bar(orig_2staff, 0, 1, wrong_staff_count)
    assert acc_b is False
    assert res_b == orig_2staff

    # Reject C: candidate bar injects stray time-3-4 to look exact while breaking bar 2
    stray_tsig = [
        "clef-G2",
        "key0",
        "time-4-4",
        "clef-F4",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "5",
        "<staff>",
        "whole",
        "C",
        "3",
        "bar",
        "time-3-4",
        "half",
        "D",
        "5",
        "dot",
        "<staff>",
        "time-3-4",
        "half",
        "D",
        "3",
        "quarter",
        "E",
        "3",
        "bar",
    ]
    res_c, acc_c = bzr.splice_repaired_bar(orig_2staff, 0, 1, stray_tsig)
    assert acc_c is False
    assert res_c == orig_2staff

    # Accept D: exact 2-staff 4/4 repair
    good_2staff = [
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "<staff-def>",
        "lines-5",
        "clef-F4",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "5",
        "<staff>",
        "whole",
        "C",
        "3",
        "bar",
        "whole",
        "D",
        "5",
        "<staff>",
        "half",
        "D",
        "3",
        "dot",
        "quarter",
        "E",
        "3",
        "bar",
    ]
    res_d, acc_d = bzr.splice_repaired_bar(orig_2staff, 0, 1, good_2staff)
    assert acc_d is True
    assert bzr.find_broken_meter_bars(res_d) == []


def test_crop_system_band_highres_respects_budget_and_mult16():
    rgb = _make_blank_score_rgb(w=2600, h=3600)
    band, y_rng = bzr.crop_system_band_highres(
        rgb,
        (0.20, 0.30),
        target_sp_px=16.0,
        est_sp_px=10.0,
        max_band_w=2496,
        max_band_h=1024,
    )
    assert band.dtype == np.uint8
    assert band.ndim == 3 and band.shape[2] == 3
    bh, bw = band.shape[:2]
    assert bw <= 2496
    assert bh <= 1024
    assert bw * bh <= 2496 * 1024
    assert bw % 16 == 0 and bh % 16 == 0
    assert 0.0 <= y_rng[0] < 0.20
    assert 0.30 < y_rng[1] <= 1.0


def test_eval_uni_northstar_infer_bar_zoom_repair_cli_and_wiring(tmp_path, monkeypatch):
    base = ["--manifest", "m.json", "--pred-dir", "p"]
    args_def = nsi.build_args(base)
    assert args_def.bar_zoom_repair is False
    args_on = nsi.build_args(base + ["--bar-zoom-repair"])
    assert args_on.bar_zoom_repair is True

    # End-to-end mock inference wiring test on CPU
    img_path = tmp_path / "p01.png"
    Image.fromarray(_make_blank_score_rgb(w=960, h=1280), mode="RGB").save(img_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "page_id": "p01",
                        "work_id": "p01",
                        "domain": "CDR",
                        "complexity_tier": "T1",
                        "is_negative_control": False,
                        "image_path": str(img_path),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    class _DummyCfg:
        vocab_size = 746

    class _DummyModel:
        encoder = None

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: None)
    monkeypatch.setattr(
        nsi.E,
        "load_uni_checkpoint",
        lambda *_a, **_kw: (_DummyModel(), _DummyCfg(), {"arch": "dummy", "step": 1, "missing_keys": []}),
    )
    monkeypatch.setattr(nsi.E, "_get_model_router", lambda _m: None)
    monkeypatch.setattr(nsi.E, "_vocab_spec", lambda _v: (0, 1, 2, 3, {}, {}))

    orig_toks = [
        "<schema:full>",
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "4",
        "bar",
        "half",
        "D",
        "4",
        "quarter",
        "E",
        "4",
        "bar",  # broken bar 1 (3.0 in 4/4)
        "whole",
        "F",
        "4",
        "bar-light-heavy",
    ]
    repaired_band_toks = [
        "<staff-def>",
        "lines-5",
        "clef-G2",
        "key0",
        "time-4-4",
        "whole",
        "C",
        "4",
        "bar",
        "half",
        "D",
        "4",
        "dot",
        "quarter",
        "E",
        "4",
        "bar",  # repaired to 4.0 exact!
        "whole",
        "F",
        "4",
        "bar-light-heavy",
    ]

    decode_calls = []

    def _fake_decode_single_view(*, scale_id=None, y_range_norm=None, **_kw):
        decode_calls.append({"scale_id": scale_id, "y_range_norm": y_range_norm})
        # Return dummy seq tensor with EOS=2 at index 2
        import torch

        seq = torch.tensor([[1, 10, 2]], dtype=torch.long)
        return seq, None, 0.01, -0.1

    call_idx = 0

    def _fake_decode_uni_compat(*_a, **_kw):
        nonlocal call_idx
        call_idx += 1
        return list(orig_toks) if call_idx == 1 else list(repaired_band_toks)

    exported_toks_seen = []

    def _fake_bekern_to_musicxml(bekern_str, **_kw):
        exported_toks_seen.append(bekern_str)
        return "<score-partwise version='3.1'><part id='P1'><measure number='1'/></part></score-partwise>"

    monkeypatch.setattr(nsi.E, "_decode_single_view", _fake_decode_single_view)
    monkeypatch.setattr(nsi.E, "decode_uni_compat", _fake_decode_uni_compat)
    monkeypatch.setattr(nsi, "bekern_to_musicxml_fallback", _fake_bekern_to_musicxml)

    pred_dir = tmp_path / "preds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--device",
            "cpu",
            "--allow-py-fallback",
            "--bar-zoom-repair",
            "--no-eos-retry",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
        ],
    )
    rc = nsi.main()
    assert rc == 0
    assert len(decode_calls) == 2
    assert decode_calls[0]["scale_id"] is None
    assert decode_calls[1]["scale_id"] == 1
    assert decode_calls[1]["y_range_norm"] is not None

    flags = json.loads((pred_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags["bar_zoom_repair_enabled"] is True
    assert flags["bar_zoom_repaired_bars"] == 1
    assert flags["bar_zoom_decode_calls"] == 1
    assert flags["pages"]["p01"]["bar_zoom_repair"]["n_repaired"] == 1

    assert len(exported_toks_seen) == 1
    assert "half D 4 dot quarter E 4 bar" in " ".join(exported_toks_seen[0])
    xml_out = pred_dir / "p01.musicxml"
    assert xml_out.is_file()
    ET.fromstring(xml_out.read_text(encoding="utf-8"))
