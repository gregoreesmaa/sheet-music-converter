"""CPU unit tests for Fix-C-Infer-Dewarp-StaffCap:

1. ``preprocess_dewarp.oemer_staffline_vertical_dewarp`` & ``oemer_staffline_2d_bilinear_dewarp``:
   skip sub-1 deg rigid deskew resampling (``DEFAULT_DESKEW_MIN_ANGLE_DEG = 1.0``) so
   clean low-res manuscripts (e.g. ``hwm-clean-hw-mozart-k387``, 1191x853, +0.4 deg)
   return the original crisp un-resampled image, while genuine phone tilts (>= 1 deg)
   still deskew cleanly.
2. Header-derived per-measure ``<staff>`` cap (``DecodeGuardConfig.header_staff_cap_margin``):
   enabled by default (margin=1) in ``eval_uni_northstar_infer.py``, prevents unbounded
   ``<staff>`` explosion (parts=15..25 on 4-6 staff scores), preserves cutaway scores,
   expanding systems, and 18-49 staff orchestral pages, and disables cleanly under
   ``--header-staff-cap-margin -1`` or ``--raw-decode``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import decode_flags as DF
import eval_uni_northstar_infer as nsi
import eval_uni_suite31 as E
import preprocess_dewarp as pdw


def _make_staves_image(
    w: int = 1191,
    h: int = 853,
    angle_deg: float = 0.0,
    n_systems: int = 4,
) -> Image.Image:
    """Create a crisp synthetic manuscript-sized page with 5-line staves tilted by ``angle_deg``."""
    arr = np.full((h, w, 3), 248, dtype=np.uint8)
    ys = np.linspace(int(h * 0.14), int(h * 0.86), n_systems)
    for y0 in ys:
        for k in range(5):
            y = int(round(y0 + k * 8))
            if 0 <= y < h - 1:
                arr[y : y + 2, int(w * 0.06) : int(w * 0.94), :] = 20
    if angle_deg != 0.0:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(-angle_deg), 1.0)
        arr = cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Fix 1: Sub-1 deg deskew blur guard
# ---------------------------------------------------------------------------


def test_sub_1deg_deskew_skipped_returns_unresampled_image():
    assert pdw.DEFAULT_DESKEW_MIN_ANGLE_DEG == 1.0
    for deg in (0.4, -0.6):
        im = _make_staves_image(w=1191, h=853, angle_deg=deg)
        out1d, meta1d = pdw.oemer_staffline_vertical_dewarp(im)
        assert meta1d["deskew_applied"] is False, f"1D dewarp deskewed at {deg} deg: {meta1d}"
        assert meta1d["deskew_angle_deg"] == 0.0
        if meta1d["vertical_dewarp_skipped"]:
            assert meta1d["skipped"] is True
            assert out1d is im

        out2d, meta2d = pdw.oemer_staffline_2d_bilinear_dewarp(im)
        assert meta2d["deskew_applied"] is False, f"2D dewarp deskewed at {deg} deg: {meta2d}"
        assert meta2d["deskew_angle_deg"] == 0.0
        if meta2d.get("dewarp_2d_skipped"):
            assert meta2d["skipped"] is True
            assert out2d is im


def test_sub_1deg_deskew_belt_and_suspenders_when_vertical_dewarp_skipped():
    """Even with a custom low deskew_min_angle_deg=0.3, sub-1 deg deskew is discarded if vertical dewarp skips."""
    im = _make_staves_image(w=1191, h=853, angle_deg=0.5)
    out, meta = pdw.oemer_staffline_vertical_dewarp(
        im, auto_skip_px=10.0, deskew_min_angle_deg=0.3
    )
    assert meta["vertical_dewarp_skipped"] is True
    assert meta["deskew_applied"] is False
    assert meta["deskew_angle_deg"] == 0.0
    assert meta["skipped"] is True
    assert out is im


def test_genuine_phone_tilt_ge_1deg_still_deskews():
    for deg in (2.5, -3.5):
        im = _make_staves_image(w=1200, h=1600, angle_deg=deg)
        out, meta = pdw.oemer_staffline_vertical_dewarp(im)
        assert meta["deskew_applied"] is True, f"Failed to deskew {deg} deg: {meta}"
        assert abs(meta["deskew_angle_deg"] - deg) <= 0.4
        assert out is not im


# ---------------------------------------------------------------------------
# Fix 2: Header-derived per-measure <staff> cap
# ---------------------------------------------------------------------------


def _emit_full_header(st: DF.DecodeGuardState, n_staves: int) -> None:
    st.update("<schema:full>")
    for idx in range(n_staves):
        st.update("<part>")
        st.update("<part_name>")
        st.update("V")
        st.update("l")
        st.update("n")
        st.update("</text_span>")
        st.update("<staff-def>")
        st.update("clef-G-2" if idx < n_staves - 1 else "clef-F-4")
        st.update("key+0")
        st.update("time-4-4")


def test_header_staff_cap_stops_4staff_quartet_and_6staff_choral_explosion():
    # 4-staff string quartet (hwm-photo-hw-schubert-d810 pattern)
    cfg = DF.DecodeGuardConfig(header_staff_cap_margin=1)
    assert cfg.active is True
    st = DF.DecodeGuardState(cfg)
    _emit_full_header(st, 4)
    assert st.declared_header_staves == 4
    assert st.effective_max_staves_per_measure() == 5

    # Even in Bar 1 (before any barline), exploding past 5 staves is suppressed!
    for i in range(4):
        st.update("C")
        assert st.should_suppress_staff() is False, f"unexpected suppress at staff {i + 1}"
        st.update("<staff>")
    assert st.cur_measure_staves == 5
    assert st.should_suppress_staff() is True
    pens = st.logit_penalties(eos_id=2, staff_id=77)
    assert pens == {77: cfg.staff_overrun_penalty}
    assert st.staff_overrun_suppressions == 1

    # Barline ends Bar 1; capped-out Bar 1 must NOT drift Bar 2's cap above 5!
    st.update("bar")
    assert st.cur_measure_staves == 1
    assert st.effective_max_staves_per_measure() == 5

    # 6-staff choral/piano (als-aloha-oe / holy-holy-holy pattern)
    st6 = DF.DecodeGuardState(DF.DecodeGuardConfig(header_staff_cap_margin=1))
    _emit_full_header(st6, 6)
    assert st6.declared_header_staves == 6
    assert st6.effective_max_staves_per_measure() == 7
    for _ in range(6):
        assert st6.should_suppress_staff() is False
        st6.update("<staff>")
    assert st6.cur_measure_staves == 7
    assert st6.should_suppress_staff() is True


def test_header_staff_cap_preserves_cutaway_expanding_and_midbar_clef():
    cfg = DF.DecodeGuardConfig(header_staff_cap_margin=1)
    st = DF.DecodeGuardState(cfg)

    # Cutaway score: System 1 has 12 staves, System 2 has 4 staves, System 3 has 8 staves.
    _emit_full_header(st, 12)
    assert st.declared_header_staves == 12
    assert st.effective_max_staves_per_measure() == 13
    for _ in range(11):
        st.update("C")
        assert st.should_suppress_staff() is False
        st.update("<staff>")
    st.update("C")
    # Mid-bar clef change must NOT inflate declared_header_staves!
    st.update("clef-C-3")
    assert st.declared_header_staves == 12
    st.update("bar")
    assert st.sys1_staves == 12

    # System 2 cutaway: only 4 clefs declared -> cap stays at 13, 4 staves pass cleanly.
    st.update("<sys>")
    for _ in range(4):
        st.update("clef-G-2")
    assert st.declared_header_staves == 12
    assert st.effective_max_staves_per_measure() == 13
    for _ in range(3):
        st.update("C")
        assert st.should_suppress_staff() is False
        st.update("<staff>")
    st.update("bar")

    # System 3: 8 staves pass cleanly.
    st.update("<sys>")
    for _ in range(7):
        st.update("C")
        assert st.should_suppress_staff() is False
        st.update("<staff>")
    st.update("bar")

    # Expanding score (legacy inline-clef, no <staff-def>): System 1 = 2 staves, System 2 = 3 staves.
    # During Measure 1 of System 1 without <staff-def>, header_staff_cap_margin stays inactive
    # (so inline-clef 3+-staff scores never have Staff 3+ amputated before Bar 1 ends); once Bar 1
    # closes (sys1_staves=2), the cap engages cleanly.
    st_exp = DF.DecodeGuardState(cfg)
    for _ in range(2):
        st_exp.update("clef-G-2")
    assert st_exp.declared_header_staves == 2
    assert st_exp.effective_max_staves_per_measure() is None
    st_exp.update("C")
    st_exp.update("<staff>")
    st_exp.update("C")
    st_exp.update("bar")
    assert st_exp.sys1_staves == 2
    assert st_exp.effective_max_staves_per_measure() == 3
    st_exp.update("<sys>")
    for _ in range(3):
        st_exp.update("clef-G-2")
    assert st_exp.declared_header_staves == 3
    assert st_exp.effective_max_staves_per_measure() == 4
    for _ in range(2):
        st_exp.update("C")
        assert st_exp.should_suppress_staff() is False
        st_exp.update("<staff>")
    st_exp.update("C")
    assert st_exp.should_suppress_staff() is False


def test_header_staff_cap_preserves_large_orchestral_scores_18_to_49_staves():
    cfg = DF.DecodeGuardConfig(header_staff_cap_margin=1)
    for n_staves in (18, 24, 49):
        st = DF.DecodeGuardState(cfg)
        _emit_full_header(st, n_staves)
        assert st.declared_header_staves == n_staves
        assert st.effective_max_staves_per_measure() == n_staves + 1
        # All n_staves legitimate staves (n_staves - 1 <staff> separators) pass freely.
        for _ in range(n_staves - 1):
            st.update("C")
            assert st.should_suppress_staff() is False
            st.update("<staff>")
        st.update("C")
        assert st.cur_measure_staves == n_staves
        assert st.should_suppress_staff() is False
        # One margin staff allowed, then cap engages at n_staves + 1.
        st.update("<staff>")
        assert st.cur_measure_staves == n_staves + 1
        assert st.should_suppress_staff() is True


def test_eval_uni_northstar_infer_defaults_raw_decode_and_copy():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.header_staff_cap_margin == 1
    assert nsi.resolve_header_staff_cap_margin(args_def.header_staff_cap_margin) == 1
    cfg = E._build_decode_guard_cfg(args_def)
    assert cfg is not None
    assert cfg.header_staff_cap_margin == 1

    args_dis = nsi.build_args(base + ["--header-staff-cap-margin", "-1"])
    assert nsi.resolve_header_staff_cap_margin(args_dis.header_staff_cap_margin) is None

    args_raw = nsi.build_args(base + ["--raw-decode"])
    E.apply_raw_decode_overrides(args_raw)
    assert args_raw.header_staff_cap_margin is None
    assert E._build_decode_guard_cfg(args_raw) is None

    # copy() preserves header-cap tracking state independently.
    st = DF.DecodeGuardState(DF.DecodeGuardConfig(header_staff_cap_margin=1))
    _emit_full_header(st, 4)
    st.update("C")
    cl = st.copy()
    assert cl.declared_header_staves == 4
    assert cl.in_header is False
    assert cl.in_text_span is False
    cl.update("<sys>")
    assert cl.in_header is True
    assert st.in_header is False

    # build_ns_flags_summary records header_staff_cap_margin.
    f1 = DF.decode_flags(hit_eos=True, hyp_toks=["4c"])
    summ = nsi.build_ns_flags_summary(
        {"p1": f1},
        n_pages=1,
        n_ok_rust=1,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
        header_staff_cap_margin=1,
    )
    assert summ["header_staff_cap_margin"] == 1
