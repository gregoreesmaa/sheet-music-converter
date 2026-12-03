#!/usr/bin/env python3
"""Unit tests for Pillar 1 (`align_gold_via_bekern.py`) — 100% CPU, zero C: temp writes."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TEMP", r"D:\tmp\rerender_full\tmp")
os.environ.setdefault("TMP", r"D:\tmp\rerender_full\tmp")

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import pytest  # noqa: E402
import align_gold_via_bekern as agb  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: synthetic MusicXML & v2a bekern builders
# ---------------------------------------------------------------------------


def _make_musicxml(
    measures_notes: list[list[tuple[str, int, int, int]]],
    n_staves: int = 1,
    work_title: str = "Synthetic Test Piece",
) -> bytes:
    """Build a minimal valid MusicXML partwise document.

    Each measure is a list of `(step, octave, alter, duration_quarters)` tuples.
    """
    parts_xml = []
    for p_idx in range(n_staves):
        meas_xml = []
        for m_i, notes in enumerate(measures_notes, 1):
            attr = ""
            if m_i == 1:
                attr = (
                    "<attributes><divisions>4</divisions>"
                    "<key><fifths>0</fifths></key>"
                    "<time><beats>4</beats><beat-type>4</beat-type></time>"
                    "<clef><sign>G</sign><line>2</line></clef></attributes>"
                )
            note_els = []
            for step, octv, alter, dur_q in notes:
                alt_xml = f"<alter>{alter}</alter>" if alter != 0 else ""
                dur_ticks = max(1, int(round(dur_q * 4)))
                note_els.append(
                    f"<note><pitch><step>{step}</step>{alt_xml}<octave>{octv}</octave></pitch>"
                    f"<duration>{dur_ticks}</duration><voice>1</voice><staff>1</staff></note>"
                )
            meas_xml.append(f'<measure number="{m_i}">{attr}{"".join(note_els)}</measure>')
        parts_xml.append(f'<part id="P{p_idx + 1}">{"".join(meas_xml)}</part>')

    part_list = "".join(
        f'<score-part id="P{i + 1}"><part-name>Part {i + 1}</part-name></score-part>'
        for i in range(n_staves)
    )
    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<score-partwise version=\"3.1\">"
        f"<work><work-title>{work_title}</work-title></work>"
        f"<part-list>{part_list}</part-list>"
        f'{"".join(parts_xml)}'
        "</score-partwise>"
    )
    return xml_str.encode("utf-8")


def _notes_to_bekern_v2a(
    measures_notes: list[list[tuple[str, int, int, int]]],
    n_staves: int = 1,
) -> str:
    """Convert synthetic `(step, octave, alter, dur_q)` measures into a `v2a` bekern string."""
    dur_map = {4: "whole", 2: "half", 1: "quarter", 0.5: "eighth", 0.25: "16th"}
    hdr = " ".join("clef-G-2 key+0 time-4-4" for _ in range(n_staves))
    toks = [hdr]
    for notes in measures_notes:
        toks.append("voice-1")
        for step, octv, alter, dur_q in notes:
            d_tok = dur_map.get(dur_q, "quarter")
            toks.extend([d_tok, step, str(octv)])
            if alter == 1:
                toks.append("a1")
            elif alter == -1:
                toks.append("a-1")
        toks.append("bar")
    return " ".join(toks)


# Distinct melodic measures (non-trivial signed intervals)
SAMPLE_MEASURES = [
    [("C", 4, 0, 1), ("E", 4, 0, 1), ("G", 4, 0, 1), ("F", 4, 1, 1)],  # m1
    [("G", 4, 0, 1), ("B", 4, -1, 1), ("A", 4, 0, 1), ("D", 4, 0, 1)],  # m2
    [("E", 4, 0, 1), ("C", 5, 0, 1), ("B", 4, 0, 1), ("G", 4, 1, 1)],  # m3
    [("A", 4, 0, 1), ("F", 4, 0, 1), ("D", 4, 0, 1), ("G", 4, 0, 1)],  # m4
    [("C", 5, 0, 1), ("A", 4, 0, 1), ("F", 4, 1, 1), ("B", 4, 0, 1)],  # m5
    [("E", 5, -1, 1), ("D", 5, 0, 1), ("G", 4, 0, 1), ("C", 5, 0, 1)],  # m6
    [("A", 4, -1, 1), ("F", 4, 0, 1), ("B", 4, -1, 1), ("E", 4, 0, 1)],  # m7
    [("G", 4, 0, 1), ("D", 5, 0, 1), ("C", 5, 1, 1), ("A", 4, 0, 1)],  # m8
]


# ---------------------------------------------------------------------------
# 1. Pitch-interval & rhythm extraction
# ---------------------------------------------------------------------------


def test_extract_mxl_and_bekern_signatures(tmp_path: pathlib.Path) -> None:
    xml_bytes = _make_musicxml(SAMPLE_MEASURES[:4], n_staves=2)
    mxl_path = tmp_path / "sample.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("score.musicxml", xml_bytes)

    read_bytes = agb.read_mxl_xml_bytes(mxl_path)
    measures, meta = agb.extract_mxl_measures(read_bytes)
    assert meta["n_measures"] == 4
    assert meta["n_staves"] == 2
    assert len(measures) == 4
    # m1 pitches: C4=60, E4=64, G4=67, F#4=66
    assert measures[0].melody_pitches == (60, 64, 67, 66)

    sys_txt = _notes_to_bekern_v2a(SAMPLE_MEASURES[:2], n_staves=2)
    sig = agb.parse_bekern_system_signature(sys_txt, sys_idx=0)
    assert sig.n_measures == 2
    assert sig.n_staves == 2
    assert sig.melody_pitches[:4] == (60, 64, 67, 66)
    assert sig.melody_intervals[:3] == (4, 3, -1)


# ---------------------------------------------------------------------------
# 2. Monotonic DP alignment (start=1, interior canvas, mismatch rejection)
# ---------------------------------------------------------------------------


def test_monotonic_dp_exact_start_and_interior() -> None:
    xml_bytes = _make_musicxml(SAMPLE_MEASURES, n_staves=1)
    measures, _ = agb.extract_mxl_measures(xml_bytes)

    # Interior canvas covering bars 3..8 across 3 systems: [3..4], [5..6], [7..8]
    sys0 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(SAMPLE_MEASURES[2:4]), 0)
    sys1 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(SAMPLE_MEASURES[4:6]), 1)
    sys2 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(SAMPLE_MEASURES[6:8]), 2)

    aln = agb.align_systems_to_measures([sys0, sys1, sys2], measures)
    assert aln is not None
    assert aln.measure_ranges == [[3, 4], [5, 6], [7, 8]]
    # Contiguous non-overlapping check
    for i in range(1, len(aln.measure_ranges)):
        assert aln.measure_ranges[i][0] == aln.measure_ranges[i - 1][1] + 1
    assert aln.min_sys_score >= 0.99
    assert aln.min_pitch_score >= 0.99


def test_monotonic_dp_rejects_unrelated_melody() -> None:
    xml_bytes = _make_musicxml(SAMPLE_MEASURES, n_staves=1)
    measures, _ = agb.extract_mxl_measures(xml_bytes)

    # Completely unrelated chromatic zigzag
    wrong_m = [
        [("C", 4, 0, 1), ("C", 4, 1, 1), ("C", 4, 0, 1), ("C", 4, 1, 1)],
        [("D", 4, 0, 1), ("D", 4, 1, 1), ("D", 4, 0, 1), ("D", 4, 1, 1)],
    ]
    sys0 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(wrong_m), 0)
    sys1 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(wrong_m), 1)
    aln = agb.align_systems_to_measures([sys0, sys1], measures)
    assert aln is not None
    assert aln.min_pitch_score < 0.72


# ---------------------------------------------------------------------------
# 3. Staff-count parity veto
# ---------------------------------------------------------------------------


def test_staff_count_parity_veto(tmp_path: pathlib.Path) -> None:
    # 5-staff digital score vs 2-staff manuscript pseudolabel -> MUST reject as staff_count_mismatch
    xml_bytes = _make_musicxml(SAMPLE_MEASURES[:4], n_staves=5, work_title="Quartet 5-staff")
    mxl_p = tmp_path / "quartet5.mxl"
    with zipfile.ZipFile(mxl_p, "w") as zf:
        zf.writestr("score.musicxml", xml_bytes)

    img_p = tmp_path / "slub_test_c01.jpg"
    img_p.write_bytes(b"\xff\xd8\xff\xd9")

    s0 = tmp_path / "s00.txt"
    s1 = tmp_path / "s01.txt"
    s0.write_text(_notes_to_bekern_v2a(SAMPLE_MEASURES[0:2], n_staves=2), encoding="utf-8")
    s1.write_text(_notes_to_bekern_v2a(SAMPLE_MEASURES[2:4], n_staves=2), encoding="utf-8")

    pseudo_m = tmp_path / "pseudo.jsonl"
    pseudo_m.write_text(
        json.dumps(
            {
                "image": str(img_p),
                "bekerns": [str(s0), str(s1)],
                "archive": "slub-dresden",
                "license": "creativecommons.org/publicdomain/mark/1.0",
                "composer": "Mozart",
                "title": "Arrangement",
                "ckpt_step": 4000,
                "mtp_acc": 0.96,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ranked_c = tmp_path / "ranked.jsonl"
    ranked_c.write_text(
        json.dumps(
            {
                "manuscript_page_path": str(img_p),
                "matched_digital_score_path": str(mxl_p),
                "priority_tier": "T4_string_quartet",
                "priority_rank": 1,
                "work_n_staves": 5,
                "is_file_on_disk": True,
                "archive_source": "slub-dresden",
                "manuscript_license": "Public Domain Mark 1.0",
                "digital_license": "CC0-1.0",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = agb.run_ranked_pipeline(
        ranked_candidates_path=ranked_c,
        pseudo_manifests=[pseudo_m],
        out_dir=tmp_path / "out",
        eyeball_path=tmp_path / "eyeball.png",
        load_eval_fingerprints=False,
    )
    assert summary["promoted_count"] == 0
    assert summary["rejection_histogram"].get("staff_count_mismatch") == 1


# ---------------------------------------------------------------------------
# 4. Global EvalBlocklist & Commercial-Clean Hygiene
# ---------------------------------------------------------------------------


def test_eval_blocklist_metadata_and_fingerprint() -> None:
    bl = agb.EvalBlocklist()
    assert bl.check_metadata("slub_mozart-k458_c01", "Mozart", "Quartet KV 458") is not None
    assert bl.check_metadata("schubert_d810_c01", "Schubert", "Death and the Maiden") is not None
    assert bl.check_metadata("slub_brahms_op49_c01", "Brahms", "An ein Veilchen") is None

    # Melodic n-gram fingerprint check
    long_melody = SAMPLE_MEASURES[:5]  # 20 notes -> 19 intervals -> >= 8 ng12 windows
    xml_eval = _make_musicxml(long_melody, n_staves=1, work_title="Eval Piece")
    ng12, ng10 = agb.extract_melodic_ngrams(xml_eval)
    assert len(ng12) > 0
    bl.eval_ng12.update(ng12)
    bl.eval_ng10.update(ng10)
    assert bl.check_xml_fingerprint(xml_eval) is not None

    # Clean distinct piece passes
    clean_m = [
        [("C", 4, 0, 2), ("G", 4, 0, 2)],
        [("C", 5, 0, 2), ("G", 4, 0, 2)],
    ]
    assert bl.check_xml_fingerprint(_make_musicxml(clean_m, n_staves=1)) is None


def test_commercial_clean_allowlist_and_blocks() -> None:
    assert agb.is_commercial_clean("slub-dresden", "creativecommons.org/publicdomain/mark/1.0")
    assert agb.is_commercial_clean("hw_gold_v2:digitale-sammlungen", "PDM 1.0", "CC0-1.0")
    assert agb.is_commercial_clean("pdm_openscore_hw", "Public Domain Mark 1.0", "CC0-1.0")
    assert not agb.is_commercial_clean("gallica", "Public Domain Mark 1.0")
    assert not agb.is_commercial_clean("slub-dresden", "CC-BY-NC 4.0")
    assert not agb.is_commercial_clean("slub-dresden", "Public Domain Mark 1.0", "CC-BY-NC 4.0")
    assert not agb.is_commercial_clean("polona", "PDM 1.0")


# ---------------------------------------------------------------------------
# 5. `<schema:full>` stripping on s01+ & Gate 5.3 validation
# ---------------------------------------------------------------------------


def test_gate_5_3_schema_full_contract_and_oov() -> None:
    s0 = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    s1_clean = "clef-G-2 key+0 time-4-4 voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar"
    s1_bad = "<schema:full> " + s1_clean

    ok, meta, err = agb.validate_gate_5_3([s0, s1_clean])
    assert ok, f"Expected pass, got {err}"
    assert 0 < meta["n_music_ids"] <= agb.MAX_DUAL_HEAD_TOKENS
    assert meta["n_text_bytes"] == 0

    ok_bad_s1, _, err_s1 = agb.validate_gate_5_3([s0, s1_bad])
    assert not ok_bad_s1 and "has_schema_full" in (err_s1 or "")

    ok_bad_s0, _, err_s0 = agb.validate_gate_5_3([s1_clean, s1_clean])
    assert not ok_bad_s0 and "s00_missing_schema_full" in (err_s0 or "")

    ok_oov, _, err_oov = agb.validate_gate_5_3([s0 + " NOT_A_REAL_TOKEN_XYZ"])
    assert not ok_oov and "oov_or_encode_err" in (err_oov or "")


# ---------------------------------------------------------------------------
# 6. Ranked candidates loading, priority tier order & pooled pseudo dedup
# ---------------------------------------------------------------------------


def test_ranked_candidates_and_pooled_pseudo_dedup(tmp_path: pathlib.Path) -> None:
    mxl_f = tmp_path / "a.mxl"
    mxl_f.write_bytes(b"PK")
    krn_f = tmp_path / "b.krn"
    krn_f.write_text("**kern\n", encoding="utf-8")
    mscx_f = tmp_path / "c.mscx"
    mscx_f.write_text("<museScore/>", encoding="utf-8")
    json_f = tmp_path / "d.json"
    json_f.write_text("{}", encoding="utf-8")

    ranked_p = tmp_path / "ranked.jsonl"
    rows = [
        {
            "manuscript_page_path": str(tmp_path / "p1.jpg"),
            "matched_digital_score_path": str(json_f),
            "priority_tier": "T_single_or_unknown",
            "priority_rank": 9,
            "is_file_on_disk": True,
        },
        {
            "manuscript_page_path": str(tmp_path / "p1.jpg"),
            "matched_digital_score_path": str(krn_f),
            "priority_tier": "T_other_multistaff",
            "priority_rank": 5,
            "is_file_on_disk": True,
        },
        {
            "manuscript_page_path": str(tmp_path / "p1.jpg"),
            "matched_digital_score_path": str(mscx_f),
            "priority_tier": "T3_keyboard_piano",
            "priority_rank": 3,
            "is_file_on_disk": True,
        },
        {
            "manuscript_page_path": str(tmp_path / "p1.jpg"),
            "matched_digital_score_path": str(mxl_f),
            "priority_tier": "T4_string_quartet",
            "priority_rank": 1,
            "is_file_on_disk": True,
        },
    ]
    ranked_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    by_img, all_rows = agb.load_ranked_candidates(ranked_p)
    assert len(all_rows) == 4
    img_key = os.path.normpath(str(tmp_path / "p1.jpg")).lower()
    assert len(by_img[img_key]) == 4
    # T4 -> T3 -> T_other -> T_single
    assert by_img[img_key][0]["priority_tier"] == "T4_string_quartet"
    assert by_img[img_key][0]["is_xml_parseable"] is True
    assert by_img[img_key][1]["is_xml_parseable"] is True  # .mscx
    assert by_img[img_key][2]["is_xml_parseable"] is True  # .krn
    assert by_img[img_key][3]["is_xml_parseable"] is False  # .json

    # Pooled pseudolabels keep highest (ckpt_step, mtp_acc)
    m1 = tmp_path / "m1.jsonl"
    m2 = tmp_path / "m2.jsonl"
    m1.write_text(
        json.dumps({"image": str(tmp_path / "p1.jpg"), "ckpt_step": 2000, "mtp_acc": 0.99, "bekerns": ["old"]}) + "\n",
        encoding="utf-8",
    )
    m2.write_text(
        json.dumps({"image": str(tmp_path / "p1.jpg"), "ckpt_step": 4000, "mtp_acc": 0.95, "bekerns": ["new"]}) + "\n",
        encoding="utf-8",
    )
    pooled = agb.load_pooled_pseudo_manifests([m1, m2])
    assert pooled[img_key]["bekerns"] == ["new"]
    assert pooled[img_key]["ckpt_step"] == 4000


# ---------------------------------------------------------------------------
# 7. VARIANCE.md Provenance Tags, Diversity Caps & 65/35 Photo-Variant Parity
# ---------------------------------------------------------------------------


def test_variance_provenance_tags_and_orientation(tmp_path: pathlib.Path) -> None:
    from PIL import Image

    assert agb.classify_era_bucket("Bach, Johann Sebastian (1685-1750)") == "18c"
    assert agb.classify_era_bucket("Brahms, Johannes (1833-1897)") == "19c"
    assert agb.classify_era_bucket("Ravel, Maurice (1875-1937)") == "20c"
    assert agb.classify_era_bucket("", "schumann-o-lust-o-lust-d-b") == "19c"

    style, purpose = agb.classify_style_and_purpose(
        "T5_vocal_piano_lieder", "Brahms", "An ein Veilchen; Autograph manuscript", 3
    )
    assert style == "romantic_art_song"
    assert purpose == "composer_draft"

    style_sq, purpose_sq = agb.classify_style_and_purpose(
        "T4_string_quartet", "Haydn", "Quartets G major", 4
    )
    assert style_sq == "classical_chamber"
    assert purpose_sq == "conductor_score"

    p_land = tmp_path / "land.jpg"
    p_port = tmp_path / "port.jpg"
    Image.new("RGB", (400, 200), (255, 255, 255)).save(p_land)
    Image.new("RGB", (200, 400), (255, 255, 255)).save(p_port)
    assert agb.detect_orientation(p_land) == ("landscape", 400, 200)
    assert agb.detect_orientation(p_port) == ("portrait", 200, 400)


def test_variance_diversity_caps_and_photo_parity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    # Verify generate_photo_variants_for_gold invokes --cpu, never double-degrades, and hits ~65/35 parity
    called_cmds: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        called_cmds.append(list(cmd))
        # Parse --input, --out-dir, --suffix to create synthetic *_photo.jpg
        inp = pathlib.Path(cmd[cmd.index("--input") + 1])
        od = pathlib.Path(cmd[cmd.index("--out-dir") + 1])
        suf = cmd[cmd.index("--suffix") + 1]
        out_jpg = od / f"{inp.stem}{suf}.jpg"
        Image.new("RGB", (300, 200), (240, 240, 240)).save(out_jpg)

        class _Res:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Res()

    fake_bin = tmp_path / "photo-degrade.exe"
    fake_bin.write_bytes(b"stub")
    monkeypatch.setattr(agb.subprocess, "run", _fake_run)

    clean_rows = []
    for i in range(4):
        im_p = tmp_path / f"scan_{i}.jpg"
        Image.new("RGB", (300, 200), (255, 255, 255)).save(im_p)
        clean_rows.append(
            {
                "page_stem": f"gold_dp_scan_{i}",
                "image": str(im_p),
                "bekerns": [str(tmp_path / f"s{i}.txt")],
                "degraded": False,
                "photo_ready": False,
            }
        )

    combined, stats = agb.generate_photo_variants_for_gold(
        clean_rows,
        out_dir=tmp_path / "out",
        photo_degrade_bin=fake_bin,
        target_photo_ratio=0.65,
    )
    assert stats["n_clean"] == 4
    assert stats["n_photo"] >= 7  # round(4 * 0.65 / 0.35) = 7 -> 7/11 = 63.6%
    assert 0.58 <= stats["photo_frac"] <= 0.72
    assert all("--cpu" in c for c in called_cmds)
    assert all("--gpu" not in c for c in called_cmds)
    photo_rows = [r for r in combined if r["degraded"]]
    clean_out = [r for r in combined if not r["degraded"]]
    assert len(photo_rows) == stats["n_photo"]
    assert all(r["image"].endswith("_photo.jpg") for r in photo_rows)
    assert all(r["photo_ready"] is True for r in clean_out)

    # Already-degraded row must NEVER be double-degraded
    n_before = len(called_cmds)
    already_deg = [{"page_stem": "x", "image": str(tmp_path / "scan_0_photo.jpg"), "degraded": True}]
    agb.generate_photo_variants_for_gold(already_deg, out_dir=tmp_path / "out2", photo_degrade_bin=fake_bin)
    assert len(called_cmds) == n_before


def test_max_composer_frac_cap_15pct() -> None:
    # Small pool (< min_pool_for_frac_cap=20) must NOT be starved
    small_rows = [{"composer": "Bach", "image": f"b_{i}.jpg"} for i in range(8)]
    kept_small, stats_small = agb.cap_rows_by_composer_frac(
        small_rows, max_composer_frac=0.15, min_pool_for_frac_cap=20
    )
    assert len(kept_small) == 8
    assert stats_small["cap_applied"] is False

    # Large pool with Bach at 50% (50 Bach + 50 across 10 other composers) -> MUST cap Bach <= 15%
    large_rows = [{"composer": "Bach, J.S.", "image": f"bach_{i}.jpg"} for i in range(50)]
    others = ["Mozart", "Haydn", "Brahms", "Schumann", "Chopin", "Beethoven", "Schubert", "Handel", "Cornelius", "Liszt"]
    for i in range(50):
        large_rows.append({"composer": others[i % len(others)], "image": f"o_{i}.jpg"})

    kept, stats = agb.cap_rows_by_composer_frac(
        large_rows, max_composer_frac=0.15, min_pool_for_frac_cap=20
    )
    assert stats["cap_applied"] is True
    assert stats["dropped_count"] > 0
    assert stats["top_composer_frac"] <= 0.15
    # Verify exact share of every named composer in final kept list
    from collections import Counter
    counts = Counter(agb.canonical_composer_key(r["composer"]) for r in kept)
    for comp, cnt in counts.items():
        assert cnt / len(kept) <= 0.15 + 1e-9, f"{comp} exceeded 15%: {cnt}/{len(kept)}"


# ---------------------------------------------------------------------------
# 8. Pillar 2 (`harvest_hw_scale_100x.py`) Commercial License & VARIANCE.md Tags
# ---------------------------------------------------------------------------


def test_harvest_commercial_clean_license_gate() -> None:
    import harvest_hw_scale_100x as hh

    ok_pdm, lic_pdm = hh.verify_commercial_clean_license(
        {"rights": "https://creativecommons.org/publicdomain/mark/1.0/"},
        "https://iiif.slub-dresden.de/iiif/2/1234/manifest.json",
    )
    assert ok_pdm is True
    assert "publicdomain/mark/1.0" in lic_pdm

    ok_nc, _ = hh.verify_commercial_clean_license(
        {"rights": "https://creativecommons.org/licenses/by-nc/4.0/"},
        "https://iiif.slub-dresden.de/iiif/2/1234/manifest.json",
    )
    assert ok_nc is False

    ok_gallica, _ = hh.verify_commercial_clean_license(
        {"rights": "https://creativecommons.org/publicdomain/mark/1.0/"},
        "https://gallica.bnf.fr/iiif/ark:/12148/btv1b123/manifest.json",
    )
    assert ok_gallica is False


def test_harvest_variance_provenance_and_extractors() -> None:
    import harvest_hw_scale_100x as hh

    assert hh.extract_composer_extended("Vivaldi, Antonio (1678-1741)") == "vivaldi"
    assert hh.extract_composer_extended("Rachmaninoff, Sergei (1873-1943)") == "rachmaninoff"
    assert "rv:728" in hh.extract_catalog_keys_extended("Orlando furioso RV 728")
    assert "kv:588" in hh.extract_catalog_keys_extended("Cosi fan tutte KV 588")

    row = hh.tag_variance_provenance(
        {
            "composer": "Rachmaninoff, Sergei (1873-1943)",
            "title": "Preludes Op. 23; Autograph manuscript; pf",
            "archive": "slub-dresden",
            "license": "creativecommons.org/publicdomain/mark/1.0",
            "width": 1200,
            "height": 900,
        }
    )
    assert row["era_bucket"] == "20c"
    assert row["orientation"] == "landscape"
    assert row["photo_ready"] is True
    assert row["style_bucket"]
    assert row["purpose_bucket"]
    assert row["instrumentation_tier"]


# ---------------------------------------------------------------------------
# 9. Humdrum `.krn` & MuseScore `.mscx`/`.mscz` Digital Score Conversion
# ---------------------------------------------------------------------------


def test_read_krn_score_and_dp_alignment(tmp_path: pathlib.Path) -> None:
    krn_content = "\n".join(
        [
            "!!!OTL: Synthetic Kern Test",
            "**kern",
            "*clefG2",
            "*k[]",
            "*M4/4",
            "=1",
            "4c",
            "4e",
            "4g",
            "4f#",
            "=2",
            "4g",
            "4b-",
            "4a",
            "4d",
            "=3",
            "4e",
            "4cc",
            "4b",
            "4g#",
            "=4",
            "4a",
            "4f",
            "4d",
            "4g",
            "==",
            "*-",
        ]
    )
    krn_path = tmp_path / "synthetic.krn"
    krn_path.write_text(krn_content + "\n", encoding="utf-8")
    cache_dir = tmp_path / "xml_cache"

    xml_b1 = agb.read_mxl_xml_bytes(krn_path, cache_dir=cache_dir)
    cached_files = list(cache_dir.glob("krn_*.musicxml"))
    assert len(cached_files) == 1
    # Deterministic cache hit returns identical bytes
    xml_b2 = agb.read_mxl_xml_bytes(krn_path, cache_dir=cache_dir)
    assert xml_b1 == xml_b2

    measures, meta = agb.extract_mxl_measures(xml_b1)
    assert meta["n_staves"] == 1
    assert meta["n_measures"] == 4
    assert measures[0].melody_pitches == (60, 64, 67, 66)

    sys0 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(SAMPLE_MEASURES[0:2]), 0)
    sys1 = agb.parse_bekern_system_signature(_notes_to_bekern_v2a(SAMPLE_MEASURES[2:4]), 1)
    aln = agb.align_systems_to_measures([sys0, sys1], measures)
    assert aln is not None
    assert aln.measure_ranges == [[1, 2], [3, 4]]
    assert aln.min_sys_score >= 0.99
    assert aln.min_pitch_score >= 0.99


def test_read_mscx_score_isolated_env_and_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mscx_path = tmp_path / "chorale.mscx"
    mscx_path.write_text("<museScore version='4.0'></museScore>", encoding="utf-8")
    fake_ms = tmp_path / "MuseScore4.exe"
    fake_ms.write_bytes(b"stub")
    cache_dir = tmp_path / "xml_cache"
    expected_xml = _make_musicxml(SAMPLE_MEASURES[:2], n_staves=2, work_title="Chorale MSCX")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    calls: list[dict[str, object]] = []

    def _fake_run(cmd, env=None, **kwargs):
        calls.append({"cmd": list(cmd), "env": dict(env or {})})
        out_xml = pathlib.Path(cmd[cmd.index("-o") + 1])
        out_xml.parent.mkdir(parents=True, exist_ok=True)
        out_xml.write_bytes(expected_xml)

        class _Res:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Res()

    monkeypatch.setattr(agb.subprocess, "run", _fake_run)

    xml_b1 = agb.read_mxl_xml_bytes(mscx_path, cache_dir=cache_dir, musescore_bin=fake_ms)
    assert xml_b1 == expected_xml
    assert len(calls) == 1
    env_used = calls[0]["env"]
    assert "QT_QPA_PLATFORM" not in env_used
    assert str(env_used["TEMP"]).lower().startswith(r"d:\tmp\rerender_full\tmp")
    assert str(env_used["LOCALAPPDATA"]).lower().startswith(r"d:\tmp\rerender_full")

    # Second call MUST hit cache_dir without invoking MuseScore again
    xml_b2 = agb.read_mxl_xml_bytes(mscx_path, cache_dir=cache_dir, musescore_bin=fake_ms)
    assert xml_b2 == expected_xml
    assert len(calls) == 1


def test_read_unsupported_extension_raises(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "score.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported digital score extension"):
        agb.read_mxl_xml_bytes(bad)




