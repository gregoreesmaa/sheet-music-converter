"""CPU unit tests for Learn24-01..06 generalizable data, RLVR, and telemetry fixes."""
from __future__ import annotations

import pathlib
import sys
from unittest import mock

import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_iter24_orchestral_boost as orch  # type: ignore
import build_iter24_printed_tails as tails  # type: ignore
import dual_verifier as dv  # type: ignore
import eval_uni_northstar_infer as ns_infer  # type: ignore
import rlvr_clean_verifier as rcv  # type: ignore


def _make_bekern_page(n_staves: int, n_systems: int, bars_per_sys: int) -> list[str]:
    hdr = ["<schema:full>"]
    for _ in range(n_staves):
        hdr.extend(["<part>", "<staff-def>", "clef-G2", "key0", "time-4/4"])
    bar_unit = " <staff> ".join(["dur-1 C 4"] * n_staves)
    sys_body = " = ".join([bar_unit] * bars_per_sys)
    systems = []
    for s_idx in range(n_systems):
        if s_idx == 0:
            systems.append(" ".join(hdr) + " " + sys_body + " =")
        else:
            systems.append(sys_body + " =")
    return systems


# ---------------------------------------------------------------------------
# Fix 1: build_iter24_orchestral_boost.py
# ---------------------------------------------------------------------------

def test_orchestral_filters_enforce_staves_ge_8_and_allow_16_to_24():
    ok6, reason6 = orch.passes_orchestral_page_filters(_make_bekern_page(6, 2, 4))
    assert not ok6 and "staves_lt_8" in reason6

    ok7, reason7 = orch.passes_orchestral_page_filters(_make_bekern_page(7, 2, 4))
    assert not ok7 and "staves_lt_8" in reason7

    ok8, reason8 = orch.passes_orchestral_page_filters(_make_bekern_page(8, 2, 3))
    assert ok8 and reason8 == "ok"

    ok16, reason16 = orch.passes_orchestral_page_filters(_make_bekern_page(16, 1, 3))
    assert ok16 and reason16 == "ok"

    ok24, reason24 = orch.passes_orchestral_page_filters(_make_bekern_page(24, 1, 4))
    assert ok24 and reason24 == "ok"


def test_orchestral_filters_reject_1bar_pages_and_accept_3bars_per_sys_or_4_total():
    ok_1bar, reason_1bar = orch.passes_orchestral_page_filters(_make_bekern_page(10, 1, 1))
    assert not ok_1bar and "bars_too_few" in reason_1bar

    ok_2bar, reason_2bar = orch.passes_orchestral_page_filters(_make_bekern_page(10, 1, 2))
    assert not ok_2bar and "bars_too_few" in reason_2bar

    # 1 system with 3 bars passes (median_bars_per_sys == 3 >= 3)
    ok_3bar, _ = orch.passes_orchestral_page_filters(_make_bekern_page(10, 1, 3))
    assert ok_3bar

    # 2 systems x 2 bars = 4 total bars passes (total_bars == 4 >= 4)
    ok_4tot, _ = orch.passes_orchestral_page_filters(_make_bekern_page(10, 2, 2))
    assert ok_4tot


def test_xml_has_visible_part_names_and_strip_unrendered_metadata():
    xml_visible = """
    <score-partwise>
      <part-list>
        <score-part id="P1"><part-name>Violin I</part-name></score-part>
      </part-list>
    </score-partwise>
    """
    xml_hidden = """
    <score-partwise>
      <part-list>
        <score-part id="P1"><part-name print-object="no">Contrabass</part-name></score-part>
        <score-part id="P2"><part-name>   </part-name></score-part>
      </part-list>
    </score-partwise>
    """
    assert orch.xml_has_visible_part_names(xml_visible) is True
    assert orch.xml_has_visible_part_names(xml_hidden) is False

    raw = (
        "<schema:full> <part> <part_name> b67 b111 b110 </text_span> "
        "<staff-def> clef-F4 key0 <transpose> 0 -12 time-4/4 dur-1 C 3 ="
    )
    kept = orch.strip_unrendered_part_metadata(raw, has_visible_part_names=True)
    assert kept == raw

    stripped = orch.strip_unrendered_part_metadata(raw, has_visible_part_names=False)
    assert "<part_name>" not in stripped
    assert "</text_span>" not in stripped
    assert "<transpose>" not in stripped
    assert "-12" not in stripped
    assert stripped == "<schema:full> <part> <staff-def> clef-F4 key0 time-4/4 dur-1 C 3 ="


# ---------------------------------------------------------------------------
# Fix 2a: build_iter24_printed_tails.py (<multirest>)
# ---------------------------------------------------------------------------

def test_classify_tail_bucket_recognizes_multiple_rest_and_mrep_separately():
    xml_multirest = (
        "<score-partwise><part id='P1'><measure number='1'>"
        "<attributes><measure-style><multiple-rest>4</multiple-rest></measure-style></attributes>"
        "</measure></part></score-partwise>"
    )
    xml_mrep = (
        "<score-partwise><part id='P1'><measure number='1'>"
        "<attributes><measure-style><measure-repeat type='start'>1</measure-repeat></measure-style></attributes>"
        "</measure></part></score-partwise>"
    )
    rem_both = {"multirest": 5, "mrep": 5, "slash": 5, "percussion": 5, "T3_keyboard": 5}
    assert tails.classify_tail_bucket(xml_multirest, remaining=rem_both) == "multirest"
    assert tails.classify_tail_bucket(xml_mrep, remaining=rem_both) == "mrep"

    # Backward-compatible caller passing only "mrep" still admits <multiple-rest>
    rem_legacy = {"mrep": 5, "slash": 5, "percussion": 5, "T3_keyboard": 5}
    assert tails.classify_tail_bucket(xml_multirest, remaining=rem_legacy) == "mrep"


def test_multirest_bekern_roundtrips_to_musicxml_multiple_rest():
    exe = dv.find_assembly_serialize_bin()
    if exe is None or not exe.exists():
        pytest.skip("assembly-serialize binary not built in this environment")
    bek = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 <multirest> multirest-4 bar-rest bar "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    )
    xml_out = dv.bekern_to_musicxml(bek, aser_bin=exe, use_fallback=False, lenient=True)
    assert xml_out is not None
    assert "<multiple-rest>4</multiple-rest>" in xml_out


# ---------------------------------------------------------------------------
# Fix 2b: rlvr_clean_verifier.py (phantom all-rest extra staff guard)
# ---------------------------------------------------------------------------

def test_rlvr_phantom_all_rest_extra_staff_flags_4_to_5_and_1_to_3():
    ref_4 = (
        "<schema:full> "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-C3 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "dur-1 C 5 <staff> dur-1 G 4 <staff> dur-1 E 4 <staff> dur-1 C 3 = "
        "dur-1 D 5 <staff> dur-1 A 4 <staff> dur-1 F 4 <staff> dur-1 D 3 ="
    )
    # Hallucinated 5th all-rest part (beethoven-op135 style: 4 -> 5)
    pred_5_phantom = (
        "<schema:full> "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-C3 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "dur-1 C 5 <staff> dur-1 G 4 <staff> dur-1 E 4 <staff> dur-1 C 3 <staff> bar-rest = "
        "dur-1 D 5 <staff> dur-1 A 4 <staff> dur-1 F 4 <staff> dur-1 D 3 <staff> bar-rest ="
    )
    assert rcv.has_phantom_all_rest_extra_staff(pred_5_phantom.split(), ref_staves=4) is True
    res_5 = rcv.compute_clean_rlvr_reward(pred_5_phantom, ref_4)
    assert res_5["staff_consist_ok"] == 0.0

    # Hallucinated 1 -> 3 staves (lindaraja style)
    ref_1 = "<schema:full> <part> <staff-def> clef-G2 key0 time-4/4 dur-1 C 4 = dur-1 D 4 ="
    pred_3_phantom = (
        "<schema:full> "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "dur-1 C 4 <staff> bar-rest <staff> bar-rest = "
        "dur-1 D 4 <staff> bar-rest <staff> bar-rest ="
    )
    assert rcv.has_phantom_all_rest_extra_staff(pred_3_phantom.split(), ref_staves=1) is True
    res_3 = rcv.compute_clean_rlvr_reward(pred_3_phantom, ref_1)
    assert res_3["staff_consist_ok"] == 0.0

    # Legitimate 4 -> 4 with a tacet rest staff MUST remain staff_consist_ok == 1.0
    pred_4_tacet = (
        "<schema:full> "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-C3 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "dur-1 C 5 <staff> dur-1 G 4 <staff> dur-1 E 4 <staff> bar-rest = "
        "dur-1 D 5 <staff> dur-1 A 4 <staff> dur-1 F 4 <staff> bar-rest ="
    )
    assert rcv.has_phantom_all_rest_extra_staff(pred_4_tacet.split(), ref_staves=4) is False
    res_tacet = rcv.compute_clean_rlvr_reward(pred_4_tacet, ref_4)
    assert res_tacet["staff_consist_ok"] == 1.0

    # Extra staff with pitched notes is NOT a phantom all-rest hallucination
    pred_2_pitched = (
        "<schema:full> "
        "<part> <staff-def> clef-G2 key0 time-4/4 "
        "<part> <staff-def> clef-F4 key0 time-4/4 "
        "dur-1 C 4 <staff> dur-1 C 3 = dur-1 D 4 <staff> dur-1 D 3 ="
    )
    assert rcv.has_phantom_all_rest_extra_staff(pred_2_pitched.split(), ref_staves=1) is False


# ---------------------------------------------------------------------------
# Fix 3: dual_verifier.py + eval_uni_northstar_infer.py telemetry
# ---------------------------------------------------------------------------

def test_parse_decode_warnings_stderr():
    stderr = (
        "warning: pred.txt: lenient decode recovered 7 issue(s) "
        "(malformed_headers=1, unclosed_spans=2, orphan_closers=1, skipped_tokens=3)\n"
    )
    parsed = dv.parse_decode_warnings_stderr(stderr)
    assert parsed == {
        "malformed_headers": 1,
        "unclosed_spans": 2,
        "orphan_closers": 1,
        "skipped_tokens": 3,
    }
    assert dv.parse_decode_warnings_stderr("") == {
        "malformed_headers": 0,
        "unclosed_spans": 0,
        "orphan_closers": 0,
        "skipped_tokens": 0,
    }


def test_bekern_to_musicxml_surfaces_decode_warnings_and_empty_after_lenient(tmp_path):
    fake_exe = tmp_path / "assembly-serialize.exe"
    fake_exe.write_text("", encoding="utf-8")

    # Case 1: lenient decode emits warnings and empty/failed output -> rust_empty_after_lenient=True
    fake_proc = mock.MagicMock(
        returncode=1,
        stderr=(
            "warning: pred.txt: lenient decode recovered 4 issue(s) "
            "(malformed_headers=1, unclosed_spans=1, orphan_closers=0, skipped_tokens=2)\n"
        ),
    )
    w_out: dict = {}
    with mock.patch("dual_verifier.subprocess.run", return_value=fake_proc):
        xml = dv.bekern_to_musicxml(
            "<schema:full> <part> <staff-def> clef-G2 dur-4 C 4 =",
            aser_bin=fake_exe,
            use_fallback=False,
            lenient=True,
            warnings_out=w_out,
        )
    assert xml is None
    assert w_out["rust_empty_after_lenient"] is True
    assert w_out["decode_warnings"] == {
        "malformed_headers": 1,
        "unclosed_spans": 1,
        "orphan_closers": 0,
        "skipped_tokens": 2,
    }


def test_build_ns_flags_summary_aggregates_warnings_and_schema_counts():
    page_flags = {
        "p1": {
            "schema_v1": True,
            "schema_v2a": False,
            "rust_empty_after_lenient": True,
            "decode_warnings": {
                "malformed_headers": 2,
                "unclosed_spans": 1,
                "orphan_closers": 0,
                "skipped_tokens": 5,
            },
        },
        "p2": {
            "schema_v1": False,
            "schema_v2a": True,
            "rust_empty_after_lenient": False,
            "decode_warnings": {
                "malformed_headers": 0,
                "unclosed_spans": 0,
                "orphan_closers": 3,
                "skipped_tokens": 1,
            },
        },
        "p3": {
            "schema_v1": False,
            "schema_v2a": False,
            "rust_empty_after_lenient": False,
            "decode_warnings": {
                "malformed_headers": 0,
                "unclosed_spans": 0,
                "orphan_closers": 0,
                "skipped_tokens": 0,
            },
        },
    }
    summ = ns_infer.build_ns_flags_summary(
        page_flags,
        n_pages=3,
        n_ok_rust=2,
        n_ok_empty=0,
        n_ok_py=1,
        n_fail=0,
        max_len=4096,
    )
    assert summ["schema_v1_count"] == 1
    assert summ["schema_v2a_count"] == 1
    assert summ["rust_empty_after_lenient_count"] == 1
    assert summ["decode_warnings_pages_count"] == 2
    assert summ["decode_warnings_totals"] == {
        "malformed_headers": 2,
        "unclosed_spans": 1,
        "orphan_closers": 3,
        "skipped_tokens": 6,
    }
