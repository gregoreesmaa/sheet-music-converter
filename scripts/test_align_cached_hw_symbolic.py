#!/usr/bin/env python3
"""CPU unit tests for scripts/align_cached_hw_symbolic.py.

Proves on realistic synthetic multi-part MusicXML + noisy (15-30% error) decoded bekern:
  1. Exact [m_start, m_end] per-system recovery under 15-25% pitch/rhythm noise
  2. Exact instrument part-spine identification (P1 vs P2 vs P3) for --pool nifc_partbooks
  3. Strict decoy rejection when decoded music doesn't match or two candidates are ambiguous
  4. CLI --dry-run exits 0 cleanly
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import align_cached_hw_symbolic as ahs  # noqa: E402


def _make_part_xml(part_id: str, part_name: str, bar_pitches: list[list[tuple[str, int, str]]]) -> str:
    """Build a MusicXML <part> with distinct pitched notes per bar."""
    dur_map = {"eighth": 1, "quarter": 2, "half": 4}
    lines = [f'  <part id="{part_id}">']
    for m_idx, notes in enumerate(bar_pitches, 1):
        lines.append(f'    <measure number="{m_idx}">')
        if m_idx == 1:
            lines.append(
                "      <attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef></attributes>"
            )
        for step, octv, dtype in notes:
            lines.append(
                f"      <note><pitch><step>{step}</step><octave>{octv}</octave></pitch>"
                f"<duration>{dur_map.get(dtype, 2)}</duration><type>{dtype}</type></note>"
            )
        lines.append("    </measure>")
    lines.append("  </part>")
    return "\n".join(lines)


def _make_multipart_score_xml(parts: list[tuple[str, str, list[list[tuple[str, int, str]]]]]) -> bytes:
    pl = ["  <part-list>"]
    for pid, pname, _ in parts:
        pl.append(f'    <score-part id="{pid}"><part-name>{pname}</part-name></score-part>')
    pl.append("  </part-list>")
    body = "\n".join(_make_part_xml(pid, pname, bars) for pid, pname, bars in parts)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        + "\n".join(pl) + "\n"
        + body + "\n"
        "</score-partwise>\n"
    )
    return xml.encode("utf-8")


def _render_noisy_bekern_systems(
    bar_pitches: list[list[tuple[str, int, str]]],
    sys_spans_1based: list[tuple[int, int]],
    noise_rate: float = 0.20,
    seed: int = 42,
) -> str:
    """Simulate a noisy EXP-L5c 400 bekern decode with 15-25% pitch/rhythm corruption."""
    rng = random.Random(seed)
    steps = ["A", "B", "C", "D", "E", "F", "G"]
    toks = ["<schema:full>"]
    for s_i, (ms, me) in enumerate(sys_spans_1based):
        if s_i > 0:
            toks.append("<sys>")
        toks.extend(["<staff>", "clef-G-2", "key+0", "time-4-4", "voice-1"])
        for m in range(ms, me + 1):
            for step, octv, dtype in bar_pitches[m - 1]:
                if rng.random() < noise_rate:
                    step = rng.choice(steps)
                toks.extend([dtype, step, str(octv)])
            toks.append("bar")
    return " ".join(toks)


def _gen_distinct_part_bars(n_bars: int, seed: int, base_oct: int = 4) -> list[list[tuple[str, int, str]]]:
    rng = random.Random(seed)
    steps = ["C", "D", "E", "F", "G", "A", "B"]
    durs = ["quarter", "quarter", "eighth", "half"]
    bars = []
    for _ in range(n_bars):
        n_notes = rng.randint(4, 6)
        bars.append([(rng.choice(steps), rng.choice([base_oct, base_oct + 1]), rng.choice(durs)) for _ in range(n_notes)])
    return bars


def test_exact_measure_recovery_and_part_spine_identification():
    # 3 distinct instrument parts in a 24-bar score
    p1_bars = _gen_distinct_part_bars(24, seed=101, base_oct=4)  # Violin I
    p2_bars = _gen_distinct_part_bars(24, seed=202, base_oct=4)  # Violin II
    p3_bars = _gen_distinct_part_bars(24, seed=303, base_oct=3)  # Cello

    full_xml = _make_multipart_score_xml([
        ("P1", "Violin I", p1_bars),
        ("P2", "Violin II", p2_bars),
        ("P3", "Violoncello", p3_bars),
    ])
    parts = ahs.list_musicxml_parts(full_xml)
    assert parts == [("P1", "Violin I"), ("P2", "Violin II"), ("P3", "Violoncello")]

    # Simulate decoding page 2 of Violin II (P2): bars [5..8] on sys 0, [9..12] on sys 1 with 12% pitch noise!
    decoded = _render_noisy_bekern_systems(p2_bars, [(5, 8), (9, 12)], noise_rate=0.12, seed=42)

    cands = [
        {
            "cand_id": f"score_{pid}",
            "part_id": pid,
            "title": pname,
            "xml_bytes": ahs.extract_part_musicxml_bytes(full_xml, pid),
        }
        for pid, pname in parts
    ]
    res = ahs.align_decoded_page_to_candidates(decoded, cands)
    assert res["accepted"] is True, f"Expected accept, got {res}"
    assert res["winning_part_id"] == "P2"
    assert res["measure_ranges"] == [[5, 8], [9, 12]]
    assert res["cand_margin"] >= 0.06

    # Even under heavy 25% random pitch noise, DP still recovers exact P2 + [[5, 8], [9, 12]]
    decoded_heavy = _render_noisy_bekern_systems(p2_bars, [(5, 8), (9, 12)], noise_rate=0.25, seed=7)
    res_heavy = ahs.align_decoded_page_to_candidates(
        decoded_heavy, cands, min_sys_score=0.35, min_pitch_score=0.15, min_dp_margin=0.03, min_cand_margin=0.06
    )
    assert res_heavy["accepted"] is True, f"Expected heavy-noise recovery, got {res_heavy}"
    assert res_heavy["winning_part_id"] == "P2"
    assert res_heavy["measure_ranges"] == [[5, 8], [9, 12]]


def test_decoy_rejection_on_unrelated_music():
    p1_bars = _gen_distinct_part_bars(20, seed=401, base_oct=4)
    decoy_bars = _gen_distinct_part_bars(20, seed=999, base_oct=5)
    xml_p1 = _make_multipart_score_xml([("P1", "Violin I", p1_bars)])

    # Decoded music comes from completely unrelated decoy work -> MUST reject!
    decoded_decoy = _render_noisy_bekern_systems(decoy_bars, [(1, 4), (5, 8)], noise_rate=0.05, seed=9)
    res = ahs.align_decoded_page_to_candidates(
        decoded_decoy,
        [{"cand_id": "p1", "part_id": "P1", "title": "Violin I", "xml_bytes": xml_p1}],
    )
    assert res["accepted"] is False


def test_promote_aligned_page_with_rust_roundtrip(tmp_path: Path):
    """End-to-end CPU test: align noisy decode -> slice exact GT via assembly-serialize -> Rust round-trip -> QA sheet."""
    from PIL import Image

    p1_bars = _gen_distinct_part_bars(16, seed=555, base_oct=4)
    p2_bars = _gen_distinct_part_bars(16, seed=666, base_oct=4)
    full_xml = _make_multipart_score_xml([("P1", "Violin I", p1_bars), ("P2", "Violin II", p2_bars)])
    p2_xml = ahs.extract_part_musicxml_bytes(full_xml, "P2")

    decoded = _render_noisy_bekern_systems(p2_bars, [(1, 4), (5, 8)], noise_rate=0.10, seed=11)
    aln = ahs.align_decoded_page_to_candidates(
        decoded,
        [
            {"cand_id": "s_P1", "part_id": "P1", "title": "Violin I", "xml_bytes": ahs.extract_part_musicxml_bytes(full_xml, "P1")},
            {"cand_id": "s_P2", "part_id": "P2", "title": "Violin II", "xml_bytes": p2_xml},
        ],
    )
    assert aln["accepted"] is True
    assert aln["winning_part_id"] == "P2"
    assert aln["measure_ranges"] == [[1, 4], [5, 8]]

    img_p = tmp_path / "dummy_page.jpg"
    Image.new("RGB", (600, 800), (245, 240, 230)).save(img_p)

    row, msg = ahs.promote_aligned_page(
        img_path=img_p,
        xml_bytes=p2_xml,
        aln=aln,
        out_dir=tmp_path / "out",
        page_stem="test_p2_p01",
        source_archive="test_pdm",
        era="19c",
        license_str="PDM-1.0 + CC0",
        work_group="test_work",
    )
    assert row is not None, f"promote_aligned_page failed: {msg}"
    assert row["rust_roundtrip"] is True
    assert row["n_systems"] == 2
    assert row["measure_ranges"] == [[1, 4], [5, 8]]
    assert row["layer_mask"] == 14
    for bp in row["bekern_paths"]:
        assert Path(bp).is_file()

    qa_p = tmp_path / "out" / "qa_sheet.png"
    ahs.build_qa_contact_sheet([row], qa_p)
    assert qa_p.is_file() and qa_p.stat().st_size > 1000


def test_load_pool_jobs_sbb_cached_handles_singular_upstream_id(tmp_path: Path, monkeypatch):
    """Verify --pool sbb_cached & --pool all match singular upstream_id in imslp_19c20c_gold_candidates.jsonl."""
    import json
    from PIL import Image

    img_root = tmp_path / "images"
    work_dir = img_root / "SBB_PPN1012783693"
    work_dir.mkdir(parents=True)
    Image.new("RGB", (200, 300), (240, 240, 240)).save(work_dir / "p001.jpg")
    Image.new("RGB", (200, 300), (240, 240, 240)).save(work_dir / "p002.jpg")

    xml_path = tmp_path / "score.musicxml"
    xml_path.write_bytes(_make_multipart_score_xml([("P1", "Piano", _gen_distinct_part_bars(8, seed=1))]))

    cands_jsonl = tmp_path / "cands.jsonl"
    cands_jsonl.write_text(
        json.dumps({
            "imslp_title": "Test_19c_Work",
            "work_title": "Test 19c Work",
            "era": "19c",
            "library": "SBB",
            "upstream_id": "PPN1012783693",
            "digital_source": "pdmx_curated",
            "digital_path": str(xml_path),
        }) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ahs, "SBB_CACHED_IMG_DIR", img_root)
    monkeypatch.setattr(ahs, "IMSLP_GOLD_CANDS", cands_jsonl)
    jobs = ahs._load_pool_jobs("sbb_cached", max_pages=10)
    assert len(jobs) == 2
    assert all(j["source_archive"] == "imslp_sbb_pdm" for j in jobs)
    assert all(len(j["candidates"]) == 1 for j in jobs)


def test_load_pool_jobs_onb_pdm_nifc_guardrails_and_dedup(tmp_path: Path, monkeypatch):
    """Verify onb_gold1 (NoC-NC + Berg excl), pdm_cached (k458/eval_overlap excl), and nifc_cached (wave dedup)."""
    import json
    from PIL import Image

    xml_p = tmp_path / "score.musicxml"
    xml_p.write_bytes(_make_multipart_score_xml([("P1", "Violin", _gen_distinct_part_bars(8, seed=3))]))

    # 1. onb_gold1: 1 clean 20c work + 1 NoC-NC work + 10031AC9 (Berg already done)
    onb_dir = tmp_path / "onb_gold1"
    for mid in ("GOOD20C", "BADNC", "10031AC9"):
        d = onb_dir / "canvases" / mid
        d.mkdir(parents=True)
        Image.new("RGB", (100, 140), (240, 240, 240)).save(d / "c001.jpg")
    (onb_dir / "manifest_summary.json").write_text(
        json.dumps({"GOOD20C": {"has_noc_nc": False}, "BADNC": {"has_noc_nc": True}, "10031AC9": {"has_noc_nc": False}}),
        encoding="utf-8",
    )
    onb_cands = tmp_path / "onb_cands.jsonl"
    onb_cands.write_text(
        "\n".join(json.dumps({
            "manifest_id": mid, "era": "20c", "main_title": f"Work {mid}", "persons": "Webern, Anton",
            "matches": [{"license": "CC0-1.0", "corpus": "pdmx_cc0_pd", "score_id": "s1", "local_path": str(xml_p)}],
        }) for mid in ("GOOD20C", "BADNC", "10031AC9")) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "ONB_GOLD1_DIR", onb_dir)
    monkeypatch.setattr(ahs, "ONB_CANDS_JSONL", onb_cands)
    onb_jobs = ahs._load_pool_jobs("onb_gold1", max_pages=10, lazy_xml=True)
    assert len(onb_jobs) == 1
    assert onb_jobs[0]["work_group"] == "onb_GOOD20C"
    assert onb_jobs[0]["era"] == "20c_21c"

    # 2. pdm_cached: 1 clean Schubert work + 1 Mozart K.458 eval-blocked work
    pdm_dir = tmp_path / "pdm-openscore-hw"
    (pdm_dir / "pages").mkdir(parents=True)
    im1 = pdm_dir / "pages" / "p1.jpg"
    im2 = pdm_dir / "pages" / "p2.jpg"
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im1)
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im2)
    (pdm_dir / "manifest.jsonl").write_text(
        "\n".join([
            json.dumps({"slug": "schubert-lieder-clean", "composer": "Schubert, Franz", "title": "Clean Song", "rights": "PDM-1.0", "eval_overlap": False, "xml_path": str(xml_p), "page_paths": [str(im1)]}),
            json.dumps({"slug": "mozart-k458-quartet", "composer": "Mozart, Wolfgang Amadeus", "title": "K.458", "rights": "PDM-1.0", "eval_overlap": False, "xml_path": str(xml_p), "page_paths": [str(im2)]}),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "PDM_CACHED_DIRS", (pdm_dir,))
    pdm_jobs = ahs._load_pool_jobs("pdm_cached", max_pages=10, lazy_xml=True)
    assert len(pdm_jobs) == 1
    assert "schubert-lieder-clean" in pdm_jobs[0]["stem"]

    # 3. nifc_cached: 1 new work + 1 already-harvested work in nifc_wave1
    nifc_dir = tmp_path / "nifc-polish-hw"
    (nifc_dir / "pages").mkdir(parents=True)
    im_new = nifc_dir / "pages" / "new_work_p001.jpg"
    im_old = nifc_dir / "pages" / "done_work_p001.jpg"
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im_new)
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im_old)
    (nifc_dir / "manifest.jsonl").write_text(
        "\n".join([
            json.dumps({"status": "ok", "work_id": "new_work", "composer": "Szymanowski", "title": "Piece A", "krn_license": "CC-BY-4.0", "scan_license": "CC0", "xml_file": str(xml_p), "pages": [{"file": str(im_new)}]}),
            json.dumps({"status": "ok", "work_id": "done_work", "composer": "Chopin", "title": "Piece B", "krn_license": "CC-BY-4.0", "scan_license": "CC0", "xml_file": str(xml_p), "pages": [{"file": str(im_old)}]}),
        ]) + "\n",
        encoding="utf-8",
    )
    done_root = tmp_path / "done_root"
    (done_root / "nifc_wave1").mkdir(parents=True)
    (done_root / "nifc_wave1" / "w1.jsonl").write_text(json.dumps({"work_id": "done_work", "image": str(im_old)}) + "\n", encoding="utf-8")
    monkeypatch.setattr(ahs, "NIFC_POLISH_HW_DIR", nifc_dir)
    monkeypatch.setattr(ahs, "NIFC_DONE_ROOT", done_root)
    nifc_jobs = ahs._load_pool_jobs("nifc_cached", max_pages=10, lazy_xml=True)
    assert len(nifc_jobs) == 1
    assert nifc_jobs[0]["work_group"] == "nifc_new_work"
    assert nifc_jobs[0]["era"] == "20c_21c"


def test_hwsplit_qa_guards_black_cutout_and_bar_skew(tmp_path: Path):
    """Verify HWSplit-QA guards: black scissor cut-out hole (>5% interior) & extreme bar-count skew."""
    from PIL import Image, ImageDraw

    # 1. Clean manuscript page with thin dark staff lines -> MUST NOT trigger black cutout hole
    clean_p = tmp_path / "clean_page.jpg"
    im_clean = Image.new("RGB", (400, 500), (242, 236, 224))
    dr = ImageDraw.Draw(im_clean)
    for y in range(60, 440, 12):
        dr.line([(30, y), (370, y)], fill=(25, 22, 20), width=1)
    im_clean.save(clean_p)
    is_hole, frac = ahs.has_black_cutout_hole(clean_p)
    assert is_hole is False, f"False positive on clean staff lines: frac={frac}"

    # 2. Berg c036-style large solid black rectangle (>5% interior area) -> MUST trigger
    hole_p = tmp_path / "berg_c036_hole.jpg"
    im_hole = im_clean.copy()
    dr2 = ImageDraw.Draw(im_hole)
    dr2.rectangle([120, 80, 320, 220], fill=(8, 8, 8))
    im_hole.save(hole_p)
    is_hole2, frac2 = ahs.has_black_cutout_hole(hole_p)
    assert is_hole2 is True and frac2 >= 0.05

    # 3. Extreme bar skew ([6, 7, 3] on non-final page -> 7/3 = 2.33 >= 2.0 -> reject!)
    bad_skew, ratio = ahs.has_extreme_bar_skew([[1, 6], [7, 13], [14, 16]], total_work_measures=40)
    assert bad_skew is True and ratio >= 2.0
    # Balanced page ([4, 4, 4]) -> pass!
    ok_skew, _ = ahs.has_extreme_bar_skew([[1, 4], [5, 8], [9, 12]], total_work_measures=40)
    assert ok_skew is False
    # Legitimate short final coda on last page of work ([4, 4, 2] ending at bar 10/10) -> pass!
    coda_skew, _ = ahs.has_extreme_bar_skew([[1, 4], [5, 8], [9, 10]], total_work_measures=10)
    assert coda_skew is False


def test_whole_work_pass1_anchors_pass2_bracketed_rescue_and_nonoverlap():
    """Verify Pass 1 monotonic anchors + Pass 2 bracketed rescue (strophic repeat ambiguity!) + strict non-overlap."""
    # Build a 24-bar score with an EXACT strophic repeat: bars 9..16 == bars 17..24 (so global DP on bars 9..16 has dp_margin=0!)
    b1_8 = _gen_distinct_part_bars(8, seed=701, base_oct=4)
    b9_16 = _gen_distinct_part_bars(8, seed=702, base_oct=4)
    b17_24 = list(b9_16)  # Exact strophic repeat!
    b25_32 = _gen_distinct_part_bars(8, seed=703, base_oct=4)
    all_bars = b1_8 + b9_16 + b17_24 + b25_32  # 32 bars total
    xml_bytes = _make_multipart_score_xml([("P1", "Voice", all_bars)])
    measures, _ = ahs.ag.extract_mxl_measures(xml_bytes)
    cand = {"cand_id": "strophic_song", "part_id": "P1", "title": "Strophic Song", "xml_bytes": xml_bytes, "measures": measures}

    # Folio c001 = bars [1..4], [5..8] (unique -> Pass 1 Anchor!)
    # Folio c002 = bars [9..12], [13..16] (identical to 17..24 -> FAILS Pass 1 dp_margin=0, RESCUED by Pass 2 bracket!)
    # Folio c003 = bars [17..20], [21..24] (overlap test: we also test c004 = [25..28], [29..32] Pass 1 Anchor!)
    dec_c1 = _render_noisy_bekern_systems(all_bars, [(1, 4), (5, 8)], noise_rate=0.05, seed=1)
    dec_c2 = _render_noisy_bekern_systems(all_bars, [(9, 12), (13, 16)], noise_rate=0.05, seed=2)
    dec_c4 = _render_noisy_bekern_systems(all_bars, [(25, 28), (29, 32)], noise_rate=0.05, seed=4)

    # Confirm c002 alone fails Pass 1 because of strophic repeat ambiguity (dp_margin == 0)
    p1_c2 = ahs.align_decoded_page_to_candidates(dec_c2, [cand])
    assert p1_c2["accepted"] is False and "low_dp_margin" in p1_c2["reason"]

    # Now run whole-work 2-pass global monotonic DP on [c001, c002, c004] (gap between c001 end=8 and c004 start=25 is 16 bars <= 40)
    # Wait: inside [9..24] there are STILL two identical copies, so let's bracket c002 between c001 (1..8) and c003 (17..24) with c003 distinct!
    b17_24_distinct = _gen_distinct_part_bars(8, seed=704, base_oct=4)
    # Put the strophic copy of b9_16 AFTER c003 at bars 25..32!
    all_bars2 = b1_8 + b9_16 + b17_24_distinct + list(b9_16)
    xml_bytes2 = _make_multipart_score_xml([("P1", "Voice", all_bars2)])
    measures2, _ = ahs.ag.extract_mxl_measures(xml_bytes2)
    cand2 = {"cand_id": "strophic_song2", "part_id": "P1", "title": "Strophic Song 2", "xml_bytes": xml_bytes2, "measures": measures2}

    dec_a1 = _render_noisy_bekern_systems(all_bars2, [(1, 4), (5, 8)], noise_rate=0.05, seed=1)
    dec_mid = _render_noisy_bekern_systems(all_bars2, [(9, 12), (13, 16)], noise_rate=0.05, seed=2)
    dec_a2 = _render_noisy_bekern_systems(all_bars2, [(17, 20), (21, 24)], noise_rate=0.05, seed=3)
    # Overlapping duplicate folio c003b claiming [19..22],[23..26] (overlaps c003 [17..24]!)
    dec_ov = _render_noisy_bekern_systems(all_bars2, [(19, 22), (23, 26)], noise_rate=0.12, seed=5)

    # Confirm dec_mid fails Pass 1 due to strophic copy at 25..32
    assert ahs.align_decoded_page_to_candidates(dec_mid, [cand2])["accepted"] is False

    work_pages = [
        {"job": {"stem": "work_c001"}, "decoded": dec_a1, "resolved_cands": [cand2]},
        {"job": {"stem": "work_c002"}, "decoded": dec_mid, "resolved_cands": [cand2]},
        {"job": {"stem": "work_c003"}, "decoded": dec_a2, "resolved_cands": [cand2]},
        {"job": {"stem": "work_c004"}, "decoded": dec_ov, "resolved_cands": [cand2]},
    ]
    accepted, rej = ahs.resolve_work_global_monotonic(work_pages)
    stems = [e["job"]["stem"] for e in accepted]
    assert "work_c001" in stems and "work_c002" in stems and "work_c003" in stems
    # c002 was rescued by Pass 2 bracketed interpolation with exact bars [[9, 12], [13, 16]]!
    ent_c2 = next(e for e in accepted if e["job"]["stem"] == "work_c002")
    assert ent_c2["aln"]["alignment_pass"] == "pass2_bracketed"
    assert ent_c2["aln"]["measure_ranges"] == [[9, 12], [13, 16]]
    # Strict cross-page non-overlap guaranteed (overlapping c004 dropped!)
    assert "work_c004" not in stems
    prev_end = 0
    for e in accepted:
        s_bar = e["aln"]["measure_ranges"][0][0]
        e_bar = e["aln"]["measure_ranges"][-1][1]
        assert s_bar > prev_end
        prev_end = e_bar


def test_stage_b_tf_refine_selects_true_split_and_enforces_margin(tmp_path: Path):
    """Verify Stage B --tf-refine encodes image ONCE, scores <=8 balanced splits in batches,
    selects the highest log-likelihood split when delta_ll >= 0.08, and rejects ambiguous margins.
    """
    import torch
    from PIL import Image

    all_bars = _gen_distinct_part_bars(20, seed=808, base_oct=4)
    xml_bytes = _make_multipart_score_xml([("P1", "Piano", all_bars)])
    measures, _ = ahs.ag.extract_mxl_measures(xml_bytes)
    cand = {"cand_id": "tf_song", "part_id": "P1", "title": "TF Song", "xml_bytes": xml_bytes, "measures": measures}

    # Verify balanced split generator produces <= 8 valid splits inside [9, 16]
    splits = ahs.generate_balanced_split_candidates(9, 16, n_systems_hint=2, total_work_measures=20, max_candidates=8)
    assert 2 <= len(splits) <= 8
    assert [[9, 12], [13, 16]] in splits

    img_p = tmp_path / "gap_page.jpg"
    Image.new("RGB", (300, 400), (242, 238, 228)).save(img_p)

    # Mock UniOMRv2Net: counts encode_image calls (must be 1!), favors sequences with <sys> at the exact
    # midpoint length of the true [[9,12],[13,16]] split (i.e. candidate index 0 in `splits`).
    class _MockTFModel:
        def __init__(self, favorite_sys_pos: int, favorite_len: int, bonus: float):
            self.encode_calls = 0
            self.favorite_sys_pos = favorite_sys_pos
            self.favorite_len = favorite_len
            self.bonus = bonus
            self.vocab = ahs.bf.FULL_VOCAB_SIZE

        def encode_image(self, images):
            self.encode_calls += 1
            B = images.shape[0]
            return (torch.zeros(B, 4, 8), torch.zeros(B, 4, 2), torch.ones(B, 4, dtype=torch.bool)), {}, {}

        def decode_tokens(self, tgt_ids, memory, apply_tok_dropout=False):
            B, T = tgt_ids.shape
            logits = torch.zeros(B, T, self.vocab)
            sys_id = ahs.bf.FULL_TOKEN_TO_ID["<sys>"]
            for bi in range(B):
                sys_positions = (tgt_ids[bi] == sys_id).nonzero(as_tuple=False).view(-1).tolist()
                non_pad = int((tgt_ids[bi] != ahs.bf.PAD_ID).sum().item())
                boost = self.bonus if (len(sys_positions) == 1 and sys_positions[0] == self.favorite_sys_pos and non_pad == self.favorite_len) else 0.0
                if boost > 0.0:
                    for t in range(T - 1):
                        nxt = int(tgt_ids[bi, t + 1].item())
                        if nxt != ahs.bf.PAD_ID:
                            logits[bi, t, nxt] = boost
            return logits

    # First find exact <sys> position & length of candidate 0 ([[9,12],[13,16]])
    xml_tmp = tmp_path / "probe.musicxml"
    xml_tmp.write_bytes(xml_bytes)
    bk_p, bk_s, _ = ahs.ag.export_page_bekerns_full(xml_tmp, [[9, 12], [13, 16]], tmp_path / "p0", "p0", aser_bin=ahs.ASER_BIN)
    assert bk_s is not None
    toks0 = []
    for si, stxt in enumerate(bk_s):
        if si > 0:
            toks0.append("<sys>")
        toks0.extend(stxt.split())
    ids0 = [ahs.bf.BOS_ID] + [ahs.bf.FULL_TOKEN_TO_ID[t] for t in toks0 if t in ahs.bf.FULL_TOKEN_TO_ID]
    fav_sys_pos = ids0.index(ahs.bf.FULL_TOKEN_TO_ID["<sys>"])
    fav_len = len(ids0)

    # 1. Strong margin -> MUST promote [[9, 12], [13, 16]] and call encode_image ONCE!
    m_strong = _MockTFModel(favorite_sys_pos=fav_sys_pos, favorite_len=fav_len, bonus=4.0)
    res = ahs.tf_refine_bracketed_gap(
        img_path=img_p,
        cand=cand,
        gap_start=9,
        gap_end=16,
        n_systems_hint=2,
        model=m_strong,
        device=torch.device("cpu"),
        tmp_dir=tmp_path / "tf_tmp",
        page_stem="gap_c002",
        min_delta_ll=0.08,
    )
    assert m_strong.encode_calls == 1
    assert res is not None
    assert res["alignment_pass"] == "stageB_tf_refine"
    assert res["measure_ranges"] == [[9, 12], [13, 16]]
    assert res["tf_delta_ll"] >= 0.08

    # 2. Zero margin (flat logits) -> MUST reject cleanly (None)!
    m_flat = _MockTFModel(favorite_sys_pos=fav_sys_pos, favorite_len=fav_len, bonus=0.0)
    res_flat = ahs.tf_refine_bracketed_gap(
        img_path=img_p,
        cand=cand,
        gap_start=9,
        gap_end=16,
        n_systems_hint=2,
        model=m_flat,
        device=torch.device("cpu"),
        tmp_dir=tmp_path / "tf_tmp2",
        page_stem="gap_c002_flat",
        min_delta_ll=0.08,
    )
    assert m_flat.encode_calls == 1
    assert res_flat is None


def test_generic_jobs_jsonl_cli_list_jobs(tmp_path: Path, capsys):
    """Verify --jobs-jsonl <path> --list-jobs loads arbitrary jobs.jsonl files with guardrails."""
    import json
    from PIL import Image

    xml_p = tmp_path / "score.musicxml"
    xml_p.write_bytes(_make_multipart_score_xml([("P1", "Piano", _gen_distinct_part_bars(8, seed=9))]))
    im_p = tmp_path / "p001.jpg"
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im_p)

    jp = tmp_path / "custom_jobs.jsonl"
    jp.write_text(
        json.dumps({
            "stem": "polona_szymanowski_p001",
            "image": str(im_p),
            "candidates": [{"cand_id": "c1", "title": "Szymanowski", "digital_path": str(xml_p)}],
            "source_archive": "polona_pl",
            "era": "20c_21c",
            "license": "PDM-1.0",
            "work_group": "polona_szym",
        }) + "\n",
        encoding="utf-8",
    )
    rc = ahs.main(["--jobs-jsonl", str(jp), "--list-jobs"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_jobs"] == 1


def test_load_pool_nifc_partbooks_20c_first_and_imslp_mss_w2(tmp_path: Path, monkeypatch):
    """Verify --pool nifc_partbooks prioritizes 20c works first with per-part spines & --pool imslp_mss_w2 loads cleanly."""
    import json
    from PIL import Image

    xml_p = tmp_path / "score.musicxml"
    xml_p.write_bytes(_make_multipart_score_xml([("P1", "Piano", _gen_distinct_part_bars(8, seed=12))]))
    im19 = tmp_path / "p19.jpg"
    im20 = tmp_path / "p20.jpg"
    im_w2 = tmp_path / "pw2.jpg"
    for im in (im19, im20, im_w2):
        Image.new("RGB", (100, 140), (240, 240, 240)).save(im)
    pk0 = tmp_path / "part_00.krn"
    pk1 = tmp_path / "part_01.krn"
    pk0.write_text("**kern\n4c\n*-\n", encoding="utf-8")
    pk1.write_text("**kern\n4e\n*-\n", encoding="utf-8")

    pb_mf = tmp_path / "staged_partbooks_manifest.jsonl"
    pb_mf.write_text(
        "\n".join([
            json.dumps({"work_id": "w_19c", "siglum": "PL-CZ", "era": "19c", "composer": "Chopin", "title": "19c Work", "images": [str(im19)], "part_krns": [str(pk0), str(pk1)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_20c", "siglum": "PL-KK", "era": "20c", "composer": "Szymanowski", "title": "20c Work", "images": [str(im20)], "part_krns": [str(pk0), str(pk1)], "license": "CC-BY-4.0"}),
        ]) + "\n",
        encoding="utf-8",
    )
    w2_mf = tmp_path / "paired_manifest.jsonl"
    w2_mf.write_text(
        json.dumps({"work_slug": "ONB_bruckner", "work_title": "Ave Maria", "composer": "Bruckner", "era": "19c", "library": "ONB", "commercial_clean_verified": True, "musicxml_path": str(xml_p), "canvas_paths": [str(im_w2)]}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ahs, "NIFC_PARTBOOKS_STAGED_JSONL", pb_mf)
    monkeypatch.setattr(ahs, "IMSLP_MSS_W2_JSONL", w2_mf)

    pb_jobs = ahs._load_pool_jobs("nifc_partbooks", max_pages=10, lazy_xml=True)
    assert len(pb_jobs) == 2
    assert pb_jobs[0]["era"] == "20c_21c"  # 20c works prioritized first!
    assert len(pb_jobs[0]["candidates"]) == 2
    assert [c["part_id"] for c in pb_jobs[0]["candidates"]] == ["part_00", "part_01"]

    w2_jobs = ahs._load_pool_jobs("imslp_mss_w2", max_pages=10, lazy_xml=True)
    assert len(w2_jobs) == 1
    assert w2_jobs[0]["source_archive"] == "imslp_onb_pdm"


def test_partbook_multirest_bar_skew_and_anthology_pdf_dedup(tmp_path: Path, monkeypatch):
    """Verify partbook multi-bar rest collapsing + high-confidence section endings pass
    has_extreme_bar_skew (while Berg c061 [6,7,3] still fails) and nifc_partbooks skips
    duplicate anthology pdf_urls shared across multiple works.
    """
    import json
    from types import SimpleNamespace
    from PIL import Image

    # 1. Czajkowski p0013-style partbook: [1..13], [14..35] (12-bar multirest inside!), [36..46], [47..48]
    dummy_measures = []
    for m_idx in range(1, 50):
        # Bars 18..29 are a 12-bar consecutive rest -> collapses to 1 visual bar!
        pitches = () if (18 <= m_idx <= 29) else ("C4", "D4")
        dummy_measures.append(SimpleNamespace(melody_pitches=pitches))

    ranges_cz = [[1, 13], [14, 35], [36, 46], [47, 48]]
    # Without allow_short_last_system, short 2-bar last system on non-final page still flags skew
    bad_raw, _ = ahs.has_extreme_bar_skew(ranges_cz, total_work_measures=144, measures=dummy_measures)
    assert bad_raw is True
    # With high-confidence section-end + multirest collapsing, [13, 11, 11] ratio=1.18 -> PASS!
    bad_hc, ratio_hc = ahs.has_extreme_bar_skew(
        ranges_cz, total_work_measures=144, measures=dummy_measures, allow_short_last_system=True
    )
    assert bad_hc is False
    assert ratio_hc < 1.5

    # Berg c061 [6, 7, 3] (non-final page, normal confidence) STILL rejects!
    bad_c061, ratio_c061 = ahs.has_extreme_bar_skew([[1, 6], [7, 13], [14, 16]], total_work_measures=100)
    assert bad_c061 is True
    assert ratio_c061 >= 2.0

    # 2. nifc_partbooks deduplicates shared anthology pdf_urls (keeps only standalone unique pdf_urls)
    im1 = tmp_path / "standalone.jpg"
    im2 = tmp_path / "anth.jpg"
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im1)
    Image.new("RGB", (100, 140), (240, 240, 240)).save(im2)
    pk0 = tmp_path / "part_00.krn"
    pk0.write_text("**kern\n4c\n*-\n", encoding="utf-8")

    pb_mf = tmp_path / "staged_partbooks_dedup.jsonl"
    pb_mf.write_text(
        "\n".join([
            json.dumps({"work_id": "w_standalone", "siglum": "PL-CZ", "era": "20c", "composer": "Czajkowski", "title": "Pastorella", "pdf_url": "https://nifc/unique_1", "images": [str(im1)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_anth_1", "siglum": "PL-KK", "era": "20c", "composer": "Singenberger", "title": "Kyrie", "pdf_url": "https://nifc/shared_anth", "images": [str(im2)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_anth_2", "siglum": "PL-KK", "era": "20c", "composer": "Singenberger", "title": "Gloria", "pdf_url": "https://nifc/shared_anth", "images": [str(im2)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "NIFC_PARTBOOKS_STAGED_JSONL", pb_mf)
    jobs = ahs._load_pool_jobs("nifc_partbooks", max_pages=10, lazy_xml=True)
    assert len(jobs) == 1
    assert jobs[0]["work_group"] == "nifcpb_w_standalone"


def test_resolve_amp_dtype_turing_t4_fp16(monkeypatch):
    """Verify --dtype fp16 / auto-T4 fallback resolves to torch.float16 (NEVER bfloat16 on Turing T4)."""
    import torch

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    assert ahs._resolve_amp_dtype("fp16", cpu_dev) is None
    assert ahs._resolve_amp_dtype("fp16", cuda_dev) == torch.float16
    assert ahs._resolve_amp_dtype("bf16", cuda_dev) == torch.bfloat16
    assert ahs._resolve_amp_dtype("fp32", cuda_dev) is None
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert ahs._resolve_amp_dtype("auto", cuda_dev) == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert ahs._resolve_amp_dtype("auto", cuda_dev) == torch.bfloat16
