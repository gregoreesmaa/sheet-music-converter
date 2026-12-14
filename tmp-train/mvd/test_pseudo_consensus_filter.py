#!/usr/bin/env python3
"""CPU unit tests for Multi-Teacher Consensus real_hw_pseudo Filter + Wave 14 Input Selector."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

_MVD_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _MVD_DIR.parent.parent / "scripts"
for _d in (_MVD_DIR, _SCRIPTS_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import audit_hw_variance as ahv  # noqa: E402
import pseudo_consensus_filter as pcf  # noqa: E402
import build_wave14_consensus_input as w14  # noqa: E402


def _make_clean_2staff_bekern(pitch_override: str | None = None) -> str:
    """Build a valid 2-staff, 4-bar 4/4 bekern-full page with 22 pitched notes and r_meter=1.0."""
    p = pitch_override or "C"
    hdr = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    b1 = f"voice-1 quarter {p} 4 quarter D 4 quarter E 4 quarter F 4 <staff> voice-1 half C 3 half G 3 bar"
    b2 = "voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 <staff> voice-1 half A 3 half F 3 bar"
    b3 = "voice-1 half C 5 quarter B 4 quarter A 4 <staff> voice-1 quarter G 3 quarter F 3 quarter E 3 quarter D 3 bar"
    b4 = "voice-1 half G 4 half E 4 <staff> voice-1 whole C 3 bar-light-heavy"
    return f"{hdr} {b1} {b2} <sys> {hdr} {b3} {b4}"


def _clean_meta() -> dict:
    return {
        "image": "D:/tmp/mega_corpus_200gb/unlabeled_hw/fleet_01_bsb/mus_ms_9999_p003.jpg",
        "work_id": "bsb_mus_ms_9999",
        "era": "20c_21c",
        "license": "PDM-1.0",
        "source_repo": "bsb_munich",
        "width": 1200,
        "height": 1600,
    }


def _ok_rust(_txt: str):
    return True, "ok"


def _fail_rust(_txt: str):
    return False, "syntax error at bar 2"


def test_happy_path_passes_all_5_gates_and_emits_v4_14_fields(tmp_path: Path):
    txt_a = _make_clean_2staff_bekern("C")
    txt_b = _make_clean_2staff_bekern("C")
    cfg = pcf.ConsensusConfig(require_rust_compile=True, min_staves=2)
    res = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_a, hit_eos=True, teacher_id="iter25_s2_4k"),
        pcf.TeacherPrediction(txt_b, hit_eos=True, teacher_id="exp_l5b_400"),
        cfg=cfg,
        rust_verifier=_ok_rust,
        bekern_out_dir=tmp_path / "bekerns",
        page_stem="bsb_9999_p003",
    )
    assert res.accepted, f"Expected accept, got reasons={res.reasons} metrics={res.metrics}"
    assert res.metrics["tok_lcs"] >= 0.99
    assert res.metrics["note_f1"] >= 0.99
    assert res.metrics["r_meter_a"] >= 0.95
    assert res.metrics["n_staves_a"] == 2
    assert res.row is not None
    # Verify ALL 14 VARIANCE.md v4 required fields exist
    for field_name in ahv.V3_REQUIRED_FIELDS:
        assert field_name in res.row, f"Missing VARIANCE v4 field: {field_name}"
    assert res.row["domain"] == "real_hw_pseudo"
    assert res.row["layer_mask"] == 14
    assert res.row["bekern_version"] == "full"
    assert len(res.row["bekerns"]) == 2
    for bp in res.row["bekerns"]:
        assert Path(bp).is_file()


def test_gate1_rejects_eos_truncated_oov_length_and_rust_fail():
    txt = _make_clean_2staff_bekern()
    cfg = pcf.ConsensusConfig(require_rust_compile=True, max_tokens=3950)

    # hit_eos=False
    r1 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=False),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
        rust_verifier=_ok_rust,
    )
    assert not r1.accepted and any("gate1_no_eos_a" in x for x in r1.reasons)

    # truncated=True
    r2 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True, truncated=True),
        cfg=cfg,
        rust_verifier=_ok_rust,
    )
    assert not r2.accepted and any("gate1_truncated_b" in x for x in r2.reasons)

    # U+26A0 warning char
    r3 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt + " \u26a0", hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
        rust_verifier=_ok_rust,
    )
    assert not r3.accepted and any("contains_u26a0" in x for x in r3.reasons)

    # token_count > 3950
    r4 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True, token_count=3951),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
        rust_verifier=_ok_rust,
    )
    assert not r4.accepted and any("gate1_too_long_a" in x for x in r4.reasons)

    # Rust compile fail
    r5 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
        rust_verifier=_fail_rust,
    )
    assert not r5.accepted and any("gate1_rust_fail" in x for x in r5.reasons)


def test_gate2_rejects_cross_teacher_disagreement():
    txt_a = _make_clean_2staff_bekern("C")
    hdr = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    # Teacher B hallucinates different pitches across bars -> low note_f1 & low tok_lcs
    txt_b = (
        f"{hdr} "
        "voice-1 quarter G 5 quarter F 5 quarter E 5 quarter D 5 <staff> voice-1 half G 2 half D 3 bar "
        "voice-1 quarter C 5 quarter B 4 quarter A 4 quarter G 4 <staff> voice-1 half E 3 half C 3 bar "
        f"<sys> {hdr} "
        "voice-1 half D 5 quarter E 5 quarter F 5 <staff> voice-1 quarter D 3 quarter E 3 quarter F 3 quarter G 3 bar "
        "voice-1 half A 4 half B 4 <staff> voice-1 whole G 2 bar-light-heavy"
    )
    res = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_a, hit_eos=True),
        pcf.TeacherPrediction(txt_b, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=True),
        rust_verifier=_ok_rust,
    )
    assert not res.accepted
    assert any("gate2_low_note_f1" in x for x in res.reasons)
    assert any("gate2_low_tok_lcs" in x for x in res.reasons)


def test_gate3_rejects_bad_meter_repetition_loop_and_single_staff():
    hdr2 = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    # 1. Bad meter (time-4-4 with only 1 quarter note per bar)
    bad_meter = (
        f"{hdr2} "
        "voice-1 quarter C 4 <staff> voice-1 quarter C 3 bar "
        "voice-1 quarter D 4 <staff> voice-1 quarter D 3 bar "
        "voice-1 quarter E 4 <staff> voice-1 quarter E 3 bar "
        "voice-1 quarter F 4 <staff> voice-1 quarter F 3 bar "
        "voice-1 quarter G 4 <staff> voice-1 quarter G 3 bar "
        "voice-1 quarter A 4 <staff> voice-1 quarter A 3 bar-light-heavy"
    )
    r_m = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(bad_meter, hit_eos=True),
        pcf.TeacherPrediction(bad_meter, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_r_meter=0.95),
    )
    assert not r_m.accepted and any("gate3_low_r_meter" in x for x in r_m.reasons)

    # 2. Repetition loop (>= 4 identical bars in a row)
    rep_bar = "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 <staff> voice-1 half C 3 half G 3"
    loop_txt = f"{hdr2} {rep_bar} bar {rep_bar} bar {rep_bar} bar {rep_bar} bar {rep_bar} bar-light-heavy"
    r_l = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(loop_txt, hit_eos=True),
        pcf.TeacherPrediction(loop_txt, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False),
    )
    assert not r_l.accepted and any("gate3_rep_loop" in x for x in r_l.reasons)

    # 3. Single staff rejected when min_staves=2
    hdr1 = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4"
    one_staff = (
        f"{hdr1} "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar "
        "voice-1 half C 5 quarter B 4 quarter A 4 bar "
        "voice-1 half G 4 half E 4 bar-light-heavy"
    )
    r_s = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(one_staff, hit_eos=True),
        pcf.TeacherPrediction(one_staff, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2),
    )
    assert not r_s.accepted and any("gate3_low_staves" in x for x in r_s.reasons)


def test_gate4_optional_harmonic_outlier_hooks():
    txt = _make_clean_2staff_bekern()
    # EXP-RM-01 max_bar_nll cap rejection
    r_lm = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, max_bar_nll_cap=3.5),
        music_lm_scorer=lambda _t: 4.8,
    )
    assert not r_lm.accepted and any("gate4_high_max_bar_nll" in x for x in r_lm.reasons)

    # EXP-RM-02 DiscriminativeMusicRM floor rejection
    r_rm = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, rm_score_min=0.0),
        disc_rm_scorer=lambda _t: -0.75,
    )
    assert not r_rm.accepted and any("gate4_low_rm_score" in x for x in r_rm.reasons)


def test_gate5_rejects_eval_leakage_and_quarantine(tmp_path: Path):
    txt = _make_clean_2staff_bekern()
    cfg = pcf.ConsensusConfig(require_rust_compile=False)

    # 1. EvalBlocklist hit (mozart-k458)
    m_eval = dict(_clean_meta(), image="D:/tmp/hw-mozart-k458-p01.jpg")
    r_eval = pcf.evaluate_consensus_pair(
        m_eval,
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
    )
    assert not r_eval.accepted and any("eval_blocklist" in x for x in r_eval.reasons)

    # 2. v03_eval_blocklist.json hit
    v03_path = tmp_path / "v03_eval_blocklist.json"
    v03_path.write_text(json.dumps({"stems": ["mus_ms_9999_p003"]}), encoding="utf-8")
    v03_bl = pcf.load_v03_eval_blocklist(v03_path)
    r_v03 = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
        v03_bl=v03_bl,
    )
    assert not r_v03.accepted and any("v03_stem" in x for x in r_v03.reasons)

    # 3. Commercial quarantine hit (gallica / cvc-muscima)
    m_q = dict(_clean_meta(), image="D:/tmp/gallica_btv1b12345_p01.jpg")
    r_q = pcf.evaluate_consensus_pair(
        m_q,
        pcf.TeacherPrediction(txt, hit_eos=True),
        pcf.TeacherPrediction(txt, hit_eos=True),
        cfg=cfg,
    )
    assert not r_q.accepted and any("quarantine" in x for x in r_q.reasons)


def test_wave14_selector_filters_pure_hw_era_staves_and_exclusions():
    rows = [
        # Valid 20c_21c 4-staff pure-HW
        {"image": "D:/tmp/fleet_01_bsb/w1_p01.jpg", "work_id": "w1", "era": "20c_21c", "n_staves": 4, "title": "Autograph MS"},
        # Valid 19c 2-staff pure-HW
        {"image": "D:/tmp/fleet_02_slub/w2_p01.jpg", "work_id": "w2", "era": "19c", "n_staves": 2, "title": "Mus.Ms. 12"},
        # Excluded: already in Wave 10
        {"image": "D:/tmp/fleet_01_bsb/used_w10_p01.jpg", "work_id": "w3", "era": "20c_21c", "n_staves": 4, "title": "Autograph"},
        # Excluded: <=18c era
        {"image": "D:/tmp/fleet_01_bsb/old18c_p01.jpg", "work_id": "w4", "era": "<=18c", "n_staves": 4, "title": "Autograph"},
        # Excluded: single staff
        {"image": "D:/tmp/fleet_01_bsb/mono_p01.jpg", "work_id": "w5", "era": "20c_21c", "n_staves": 1, "title": "Autograph"},
        # Excluded: printed edition
        {"image": "D:/tmp/fleet_07_wikimedia/peters_p01.jpg", "work_id": "w6", "era": "20c_21c", "n_staves": 4, "title": "Edition Peters"},
        # Excluded: eval blocklist
        {"image": "D:/tmp/fleet_01_bsb/hw-mozart-k458_p01.jpg", "work_id": "w7", "era": "19c", "n_staves": 4, "title": "Autograph"},
    ]
    selected, summary = w14.select_wave14_pool(
        rows,
        excluded_keys={"used_w10_p01"},
        target_total=10,
        frac_20c21c=0.50,
        min_staves=2,
    )
    assert len(selected) == 2
    assert {r["work_id"] for r in selected} == {"w1", "w2"}
    assert summary["filter_stats"]["skip_prev_wave_or_iter26"] == 1
    assert summary["filter_stats"]["skip_era_<=18c"] == 1
    assert summary["filter_stats"]["skip_low_staves"] == 1
    assert summary["filter_stats"]["skip_not_pure_hw"] == 1
    assert summary["filter_stats"]["skip_eval_or_quarantine"] == 1


# ---------------------------------------------------------------------------
# Items #3 & #10: Standalone Page-Split Ignorance (NO <prev_state>)
# ---------------------------------------------------------------------------


def test_boundary_split_bars_pickup_and_partial_bar_pass_when_interior_agrees():
    """Mid-piece page with split m=0 (anacrusis) and split m=-1 (<partial_bar>) PASSES cleanly."""
    hdr = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    # m=0: 1-beat split-start / pickup; m=1,2: full 4/4 interior bars; m=3: 2-beat split-end <partial_bar>
    b0 = "<pickup> voice-1 quarter C 4 <staff> voice-1 quarter C 3 bar"
    b1 = "voice-1 quarter D 4 quarter E 4 quarter F 4 quarter G 4 <staff> voice-1 half D 3 half G 3 bar"
    b2 = "voice-1 half A 4 quarter G 4 quarter F 4 <staff> voice-1 half F 3 half C 3 bar"
    b3 = "voice-1 quarter E 4 quarter D 4 <staff> voice-1 half G 3 <partial_bar>"
    txt_a = f"{hdr} {b0} {b1} <sys> {hdr} {b2} {b3}"
    # Teacher B omits <partial_bar> marker on the split final bar
    b3_b = "voice-1 quarter E 4 quarter D 4 <staff> voice-1 half G 3 bar"
    txt_b = f"{hdr} {b0} {b1} <sys> {hdr} {b2} {b3_b}"

    res = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_a, hit_eos=True),
        pcf.TeacherPrediction(txt_b, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=True, min_staves=2, min_r_meter=0.95),
        rust_verifier=_ok_rust,
    )
    assert res.accepted, f"Expected mid-piece split-boundary page to pass, got {res.reasons} {res.metrics}"
    assert res.metrics["r_meter_interior_a"] == 1.0
    assert res.metrics["r_meter_interior_b"] == 1.0
    assert res.metrics["boundary_partial_start_a"] is True
    assert res.metrics["boundary_partial_end_a"] is True
    assert res.metrics["standalone_page_only"] is True
    assert "<prev_state>" not in (res.chosen_bekern or "")


def test_implicit_meter_midpiece_page_passes_without_printed_time_signature():
    """Mid-piece page with absent printed `time-*` on sys 1 passes when interior bars are consistent."""
    hdr_no_time = "<schema:full> <part> <staff-def> clef-G-2 key-0 <part> <staff-def> clef-F-4 key-0"
    hdr_with_time = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-3-4 <part> <staff-def> clef-F-4 key-0 time-3-4"
    # m=0: 1-beat split start; m=1,2,3: consistent 3-beat interior bars; m=4: 2-beat split end
    b0 = "voice-1 quarter E 4 <staff> voice-1 quarter C 3 bar"
    b1 = "voice-1 quarter C 4 quarter D 4 quarter E 4 <staff> voice-1 half C 3 quarter G 3 bar"
    b2 = "voice-1 quarter F 4 quarter E 4 quarter D 4 <staff> voice-1 half D 3 quarter G 3 bar"
    b3 = "voice-1 half G 4 quarter F 4 <staff> voice-1 half E 3 quarter C 3 bar"
    b4 = "voice-1 quarter E 4 quarter D 4 <staff> voice-1 half G 3 <partial_bar>"

    # Both teachers omit time-* (true mid-piece page)
    txt_no_time = f"{hdr_no_time} {b0} {b1} {b2} <sys> {hdr_no_time} {b3} {b4}"
    res_both = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_no_time, hit_eos=True),
        pcf.TeacherPrediction(txt_no_time, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_r_meter=0.95),
    )
    assert res_both.accepted, f"Expected implicit-meter page to pass, got {res_both.reasons} {res_both.metrics}"
    assert res_both.metrics["implicit_meter_a"] is True
    assert res_both.metrics["inferred_bar_beats_a"] == 3.0
    assert res_both.metrics["r_meter_interior_a"] == 1.0

    # Teacher A omits time-*, Teacher B guesses time-3-4 -> still passes cleanly!
    txt_with_time = f"{hdr_with_time} {b0} {b1} {b2} <sys> {hdr_with_time} {b3} {b4}"
    res_mixed = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_no_time, hit_eos=True),
        pcf.TeacherPrediction(txt_with_time, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_r_meter=0.95),
    )
    assert res_mixed.accepted, f"Expected mixed implicit/explicit mid-piece page to pass, got {res_mixed.reasons}"
    assert res_mixed.metrics["tok_lcs"] >= 0.99


def test_dangling_boundary_ties_slurs_hairpins_do_not_cause_false_rejection():
    """Dangling tie-stop/slur-stop/hairpin-stop on m=0 and tie-start/slur-start/hairpin-cresc-start on m=-1 pass."""
    hdr = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    # Teacher A emits dangling boundary continuations on m=0 and m=-1; Teacher B omits them
    b0_a = "voice-1 quarter C 4 tie-stop slur-stop hairpin-stop quarter D 4 <staff> voice-1 half C 3 tie-stop bar"
    b0_b = "voice-1 quarter C 4 quarter D 4 <staff> voice-1 half C 3 bar"
    b1 = "voice-1 quarter E 4 quarter F 4 quarter G 4 quarter A 4 <staff> voice-1 half E 3 half A 3 bar"
    b2 = "voice-1 half B 4 quarter A 4 quarter G 4 <staff> voice-1 half G 3 half D 3 bar"
    b3_a = "voice-1 half F 4 hairpin-cresc-start quarter E 4 slur-start tie-start <staff> voice-1 half C 3 quarter C 3 tie-start <partial_bar>"
    b3_b = "voice-1 half F 4 quarter E 4 <staff> voice-1 half C 3 quarter C 3 bar"

    txt_a = f"{hdr} {b0_a} {b1} <sys> {hdr} {b2} {b3_a}"
    txt_b = f"{hdr} {b0_b} {b1} <sys> {hdr} {b2} {b3_b}"

    res = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_a, hit_eos=True),
        pcf.TeacherPrediction(txt_b, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_tok_lcs=0.95),
    )
    assert res.accepted, f"Dangling boundary ties/slurs/hairpins caused false reject: {res.reasons} {res.metrics}"
    assert res.metrics["tok_lcs"] >= 0.95
    assert res.metrics["r_meter_interior_a"] == 1.0


def test_prev_state_prefix_stripped_for_standalone_decoding():
    """Item #10: any accidental `<prev_state>...</prev_state>` prefix is stripped so output is 100% standalone."""
    base = _make_clean_2staff_bekern("C")
    with_ps = f"<prev_state> clef-G-2 key-0 time-4-4 <staff> clef-F-4 key-0 time-4-4 </prev_state> {base}"
    res = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(with_ps, hit_eos=True),
        pcf.TeacherPrediction(base, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2),
    )
    assert res.accepted, f"Expected standalone strip to pass, got {res.reasons}"
    assert "<prev_state>" not in (res.chosen_bekern or "")
    assert "</prev_state>" not in (res.chosen_bekern or "")
    assert res.metrics["standalone_page_only"] is True


def test_interior_rhythmic_corruption_still_strictly_rejected_explicit_and_implicit():
    """Genuine rhythmic corruption on interior bars MUST still be strictly rejected (both explicit & implicit meter)."""
    # 1. Explicit 4/4: boundary bars m=0, m=4 are valid, but interior bar m=2 is corrupted (only 1 beat!)
    hdr_exp = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
    b0 = "voice-1 quarter C 4 <staff> voice-1 quarter C 3 bar"
    b1 = "voice-1 quarter D 4 quarter E 4 quarter F 4 quarter G 4 <staff> voice-1 half D 3 half G 3 bar"
    b2_bad = "voice-1 quarter A 4 <staff> voice-1 quarter A 3 bar"
    b3 = "voice-1 half G 4 half F 4 <staff> voice-1 whole C 3 bar"
    b4 = "voice-1 half E 4 <staff> voice-1 half G 3 <partial_bar>"
    txt_exp_bad = f"{hdr_exp} {b0} {b1} {b2_bad} <sys> {hdr_exp} {b3} {b4}"

    r_exp = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_exp_bad, hit_eos=True),
        pcf.TeacherPrediction(txt_exp_bad, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_r_meter=0.95),
    )
    assert not r_exp.accepted
    assert any("gate3_low_r_meter" in x for x in r_exp.reasons)
    assert r_exp.metrics["r_meter_interior_a"] < 0.70

    # 2. Implicit meter (NO time-* header): interior bars have 4, 1 (corrupt!), 4 beats -> MUST reject!
    hdr_imp = "<schema:full> <part> <staff-def> clef-G-2 key-0 <part> <staff-def> clef-F-4 key-0"
    txt_imp_bad = f"{hdr_imp} {b0} {b1} {b2_bad} <sys> {hdr_imp} {b3} {b4}"
    r_imp = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_imp_bad, hit_eos=True),
        pcf.TeacherPrediction(txt_imp_bad, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_r_meter=0.95),
    )
    assert not r_imp.accepted
    assert any("gate3_low_r_meter" in x for x in r_imp.reasons)
    assert r_imp.metrics["implicit_meter_a"] is True
    assert r_imp.metrics["r_meter_interior_a"] < 0.70

    # 3. Cross-voice mismatch inside an interior bar (staff 1 = 4 beats, staff 2 = 2 beats) -> MUST reject!
    b2_mismatch = "voice-1 quarter A 4 quarter B 4 quarter C 5 quarter D 5 <staff> voice-1 half A 3 bar"
    txt_mis = f"{hdr_imp} {b0} {b1} {b2_mismatch} <sys> {hdr_imp} {b3} {b4}"
    r_mis = pcf.evaluate_consensus_pair(
        _clean_meta(),
        pcf.TeacherPrediction(txt_mis, hit_eos=True),
        pcf.TeacherPrediction(txt_mis, hit_eos=True),
        cfg=pcf.ConsensusConfig(require_rust_compile=False, min_staves=2, min_r_meter=0.95),
    )
    assert not r_mis.accepted
    assert any("gate3_low_r_meter" in x for x in r_mis.reasons)
