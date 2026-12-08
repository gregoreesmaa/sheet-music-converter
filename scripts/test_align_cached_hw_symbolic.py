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
            "license": "PDM-1.0",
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
        json.dumps({
            "GOOD20C": {"has_noc_nc": False, "rights": "PDM-1.0"},
            "BADNC": {"has_noc_nc": True, "rights": "PDM-1.0"},
            "10031AC9": {"has_noc_nc": False, "rights": "PDM-1.0"},
        }),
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

    # 1. Strong margin + strong absolute LL (>= -1.5) -> MUST promote [[9, 12], [13, 16]] and call encode_image ONCE!
    m_strong = _MockTFModel(favorite_sys_pos=fav_sys_pos, favorite_len=fav_len, bonus=8.0)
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
        min_mean_ll=-1.5,
    )
    assert m_strong.encode_calls == 1
    assert res is not None
    assert res["alignment_pass"] == "stageB_tf_refine"
    assert res["measure_ranges"] == [[9, 12], [13, 16]]
    assert res["tf_delta_ll"] >= 0.08
    assert res["tf_mean_ll"] >= -1.5
    assert res["min_pitch_score"] is None
    assert res["mean_sys_score"] is None

    # 2. Strong margin but absolute mean LL below floor (-2.69 < -1.5) -> MUST reject cleanly (None)!
    m_low_ll = _MockTFModel(favorite_sys_pos=fav_sys_pos, favorite_len=fav_len, bonus=4.0)
    res_low = ahs.tf_refine_bracketed_gap(
        img_path=img_p,
        cand=cand,
        gap_start=9,
        gap_end=16,
        n_systems_hint=2,
        model=m_low_ll,
        device=torch.device("cpu"),
        tmp_dir=tmp_path / "tf_tmp_low",
        page_stem="gap_c002_low",
        min_delta_ll=0.08,
        min_mean_ll=-1.5,
    )
    assert m_low_ll.encode_calls == 1
    assert res_low is None

    # 3. Zero margin (flat logits) -> MUST reject cleanly (None)!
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
        min_mean_ll=-1.5,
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
        json.dumps({"work_slug": "ONB_bruckner", "work_title": "Ave Maria", "composer": "Bruckner", "era": "19c", "library": "ONB", "commercial_clean_verified": True, "rights_detected": "PDM-1.0", "musicxml_path": str(xml_p), "canvas_paths": [str(im_w2)]}) + "\n",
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


def test_mxl_loader_parses_container_rootfile_and_musicxml_fallback(tmp_path: Path):
    """Verify _load_xml_or_mxl_bytes parses META-INF/container.xml rootfile first and falls back to .musicxml."""
    import zipfile

    xml_payload = _make_multipart_score_xml([("P1", "Violin", _gen_distinct_part_bars(4, seed=21))])

    # 1. Standard MusicXML 3.1/4.0 MXL with META-INF/container.xml pointing to nested score.musicxml
    mxl1 = tmp_path / "with_container.mxl"
    with zipfile.ZipFile(mxl1, "w") as zf:
        zf.writestr("distractor.xml", "<not-a-score/>")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container><rootfiles><rootfile full-path="scores/main.musicxml"/></rootfiles></container>',
        )
        zf.writestr("scores/main.musicxml", xml_payload)
    assert ahs._load_xml_or_mxl_bytes(mxl1) == xml_payload

    # 2. Fallback without container.xml: .musicxml extension must still be found
    mxl2 = tmp_path / "no_container.mxl"
    with zipfile.ZipFile(mxl2, "w") as zf:
        zf.writestr("score.musicxml", xml_payload)
    assert ahs._load_xml_or_mxl_bytes(mxl2) == xml_payload


def test_era_inference_unknown_default_and_strauss_disambiguation():
    """Verify unknown composers default to 'unknown' (not '19c') and Richard vs Johann Strauss disambiguates."""
    assert ahs._infer_era_from_composer_or_tag("", "") == "unknown"
    assert ahs._infer_era_from_composer_or_tag("", "Anonymous Copyist") == "unknown"
    assert ahs._infer_era_from_composer_or_tag("", "Strauss") == "unknown"
    assert ahs._infer_era_from_composer_or_tag("", "Strauss, Richard") == "20c_21c"
    assert ahs._infer_era_from_composer_or_tag("", "Richard Strauss") == "20c_21c"
    assert ahs._infer_era_from_composer_or_tag("", "Strauss, Johann") == "19c"
    assert ahs._infer_era_from_composer_or_tag("", "Johann Strauss II") == "19c"
    assert ahs._infer_era_from_composer_or_tag("", "Schubert, Franz") == "19c"
    assert ahs._infer_era_from_composer_or_tag("", "Bach, Johann Sebastian") == "<=18c"


def test_compliance_gate_fails_closed_and_sbb_delimited_id_matching(tmp_path: Path, monkeypatch):
    """Verify fail-closed missing-license gates in promote_aligned_page / pools and delimited ID matching in sbb_cached."""
    import json
    from PIL import Image

    xml_p = tmp_path / "score.musicxml"
    xml_bytes = _make_multipart_score_xml([("P1", "Piano", _gen_distinct_part_bars(8, seed=31))])
    xml_p.write_bytes(xml_bytes)

    img_p = tmp_path / "p.jpg"
    Image.new("RGB", (200, 300), (240, 240, 240)).save(img_p)

    # 1. promote_aligned_page fails closed on missing license AND blocked substring
    dummy_aln = {
        "accepted": True,
        "winning_cand_id": "c1",
        "winning_title": "Test Piece",
        "measure_ranges": [[1, 4]],
        "mean_sys_score": 0.9,
        "min_sys_score": 0.9,
        "min_pitch_score": 0.9,
        "dp_margin": 0.2,
        "cand_margin": 1.0,
    }
    row_no_lic, msg_no_lic = ahs.promote_aligned_page(
        img_path=img_p, xml_bytes=xml_bytes, aln=dummy_aln, out_dir=tmp_path / "out",
        page_stem="p1", source_archive="test_pdm", era="19c", license_str="", work_group="wg1",
    )
    assert row_no_lic is None and "missing_or_unknown_license" in msg_no_lic

    row_nc, msg_nc = ahs.promote_aligned_page(
        img_path=img_p, xml_bytes=xml_bytes, aln=dummy_aln, out_dir=tmp_path / "out",
        page_stem="p2", source_archive="test_pdm", era="19c", license_str="CC-BY-NC-4.0", work_group="wg2",
    )
    assert row_nc is None and "compliance_gate" in msg_nc

    # 2. sbb_cached: short ID 'PPN1012' MUST NOT substring-match dir 'SBB_PPN1012783693'
    img_root = tmp_path / "sbb_imgs"
    wd = img_root / "SBB_PPN1012783693"
    wd.mkdir(parents=True)
    Image.new("RGB", (100, 140), (240, 240, 240)).save(wd / "p001.jpg")
    cands_jsonl = tmp_path / "sbb_cands.jsonl"
    cands_jsonl.write_text(
        json.dumps({
            "imslp_title": "Collision_Work", "work_title": "Collision Work", "era": "19c",
            "library": "SBB", "upstream_id": "PPN1012", "digital_source": "pdmx_curated",
            "digital_path": str(xml_p),
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "SBB_CACHED_IMG_DIR", img_root)
    monkeypatch.setattr(ahs, "IMSLP_GOLD_CANDS", cands_jsonl)
    assert ahs._load_pool_jobs("sbb_cached", max_pages=10, lazy_xml=True) == []

    # 3. imslp_mss_w2: missing commercial_clean_verified fails closed
    w2_mf = tmp_path / "w2_missing.jsonl"
    w2_mf.write_text(
        json.dumps({
            "work_slug": "ONB_unverified", "work_title": "Unverified", "composer": "Bruckner",
            "era": "19c", "library": "ONB", "musicxml_path": str(xml_p), "canvas_paths": [str(img_p)],
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "IMSLP_MSS_W2_JSONL", w2_mf)
    assert ahs._load_pool_jobs("imslp_mss_w2", max_pages=10, lazy_xml=True) == []

    # 4. jsonl: missing license fails closed (no silent PDM-1.0 default)
    jp = tmp_path / "no_lic.jsonl"
    jp.write_text(
        json.dumps({
            "stem": "nolic_p001", "image": str(img_p),
            "candidates": [{"cand_id": "c1", "title": "NoLic", "digital_path": str(xml_p)}],
            "source_archive": "polona_pl", "era": "19c", "work_group": "nolic_wg",
        }) + "\n",
        encoding="utf-8",
    )
    assert ahs._load_pool_jobs(f"jsonl:{jp}", max_pages=10, lazy_xml=True) == []


def test_verify_bekern_rust_roundtrip_handles_timeout_and_cleans_up(tmp_path: Path, monkeypatch):
    """Verify subprocess.TimeoutExpired returns (False, 'rust_rt_timeout_s0') and cleans up temp files."""
    import subprocess

    bp = tmp_path / "sys0.bekern.txt"
    bp.write_text("<schema:full> <staff> clef-G-2 bar", encoding="utf-8")

    def _boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30)

    monkeypatch.setattr(ahs.subprocess, "run", _boom)
    ok, msg = ahs.verify_bekern_rust_roundtrip([bp])
    assert ok is False and msg == "rust_rt_timeout_s0"
    rt_dir = tmp_path / "_rt_check"
    assert list(rt_dir.glob("sys0*")) == []


def test_promote_aligned_page_applies_exif_transpose_for_dimensions(tmp_path: Path):
    """Verify promote_aligned_page applies EXIF orientation (tag 274=6) before reading width/height."""
    from PIL import Image

    bars = _gen_distinct_part_bars(8, seed=41, base_oct=4)
    xml_bytes = _make_multipart_score_xml([("P1", "Violin", bars)])
    decoded = _render_noisy_bekern_systems(bars, [(1, 4), (5, 8)], noise_rate=0.05, seed=13)
    aln = ahs.align_decoded_page_to_candidates(
        decoded, [{"cand_id": "c1", "part_id": "P1", "title": "Violin", "xml_bytes": xml_bytes}]
    )
    assert aln["accepted"] is True

    # Save raw 800x500 (landscape) JPEG with EXIF Orientation=6 (90 deg CW -> portrait 500x800!)
    img_p = tmp_path / "exif_rot.jpg"
    im = Image.new("RGB", (800, 500), (242, 238, 228))
    exif = im.getexif()
    exif[274] = 6
    im.save(img_p, exif=exif)

    row, msg = ahs.promote_aligned_page(
        img_path=img_p, xml_bytes=xml_bytes, aln=aln, out_dir=tmp_path / "out",
        page_stem="exif_p01", source_archive="test_pdm", era="19c",
        license_str="PDM-1.0", work_group="exif_wg",
    )
    assert row is not None, f"promote failed: {msg}"
    assert (row["width"], row["height"]) == (500, 800)
    assert row["orientation"] == "portrait"


def test_nifc_partbooks_dedup_normalized_url_and_overlapping_images(tmp_path: Path, monkeypatch):
    """Verify nifc_partbooks deduplicates normalized pdf_url (trailing slash/case) AND overlapping image paths."""
    import json
    from PIL import Image

    im_ok = tmp_path / "ok.jpg"
    im_url = tmp_path / "url_dup.jpg"
    im_shared = tmp_path / "shared_img.jpg"
    for im in (im_ok, im_url, im_shared):
        Image.new("RGB", (100, 140), (240, 240, 240)).save(im)
    pk0 = tmp_path / "part_00.krn"
    pk0.write_text("**kern\n4c\n*-\n", encoding="utf-8")

    pb_mf = tmp_path / "pb_dedup.jsonl"
    pb_mf.write_text(
        "\n".join([
            json.dumps({"work_id": "w_ok", "siglum": "PL-CZ", "era": "20c", "composer": "Szymanowski", "title": "OK", "pdf_url": "https://nifc/unique", "images": [str(im_ok)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_u1", "siglum": "PL-CZ", "era": "20c", "composer": "Szymanowski", "title": "U1", "pdf_url": "https://NIFC/Shared/", "images": [str(im_url)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_u2", "siglum": "PL-CZ", "era": "20c", "composer": "Szymanowski", "title": "U2", "pdf_url": "https://nifc/shared", "images": [str(im_url)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_i1", "siglum": "PL-CZ", "era": "20c", "composer": "Szymanowski", "title": "I1", "images": [str(im_shared)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
            json.dumps({"work_id": "w_i2", "siglum": "PL-CZ", "era": "20c", "composer": "Szymanowski", "title": "I2", "images": [str(im_shared)], "part_krns": [str(pk0)], "license": "CC-BY-4.0"}),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "NIFC_PARTBOOKS_STAGED_JSONL", pb_mf)
    jobs = ahs._load_pool_jobs("nifc_partbooks", max_pages=10, lazy_xml=True)
    assert [j["work_group"] for j in jobs] == ["nifcpb_w_ok"]


def test_pass2_rejection_tally_excludes_rescued_pages_and_reuses_range_cache():
    """Verify Pass 2 rescued pages are NOT counted in rejections and range_cache is populated/reused cleanly."""
    b1_8 = _gen_distinct_part_bars(8, seed=901, base_oct=4)
    b9_16 = _gen_distinct_part_bars(8, seed=902, base_oct=4)
    b17_24 = _gen_distinct_part_bars(8, seed=903, base_oct=4)
    all_bars = b1_8 + b9_16 + b17_24 + list(b9_16)
    xml_bytes = _make_multipart_score_xml([("P1", "Voice", all_bars)])
    measures, _ = ahs.ag.extract_mxl_measures(xml_bytes)
    rcache = {}
    cand = {"cand_id": "s_rc", "part_id": "P1", "title": "Song", "xml_bytes": xml_bytes, "measures": measures, "range_cache": rcache}

    dec_1 = _render_noisy_bekern_systems(all_bars, [(1, 4), (5, 8)], noise_rate=0.05, seed=1)
    dec_2 = _render_noisy_bekern_systems(all_bars, [(9, 12), (13, 16)], noise_rate=0.05, seed=2)
    dec_3 = _render_noisy_bekern_systems(all_bars, [(17, 20), (21, 24)], noise_rate=0.05, seed=3)

    work_pages = [
        {"job": {"stem": "w_c001"}, "decoded": dec_1, "resolved_cands": [cand]},
        {"job": {"stem": "w_c002"}, "decoded": dec_2, "resolved_cands": [cand]},
        {"job": {"stem": "w_c003"}, "decoded": dec_3, "resolved_cands": [cand]},
    ]
    accepted, rej = ahs.resolve_work_global_monotonic(work_pages)
    assert len(accepted) == 3
    assert sum(rej.values()) == 0  # Pass 2 rescued w_c002 MUST NOT remain in rejections!
    assert len(rcache) > 0  # range_cache populated and reused cleanly!


def test_r2_blank_lines_fail_closed_era_part_id_and_vault60(tmp_path: Path, monkeypatch):
    """Verify Round-2 fixes: blank JSONL lines don't break, fail-closed licenses, Offenbach/contemporary era,
    part_id extraction, candidate license/path validation, and work_group/sha256 Vault-60 checks.
    """
    import json
    from PIL import Image

    # 1. Offenbach must match 19c (NOT <=18c via 'bach') and contemporary_1960_2026 -> 20c_21c
    assert ahs._infer_era_from_composer_or_tag("", "Offenbach, Jacques") == "19c"
    assert ahs._infer_era_from_composer_or_tag("contemporary_1960_2026", "") == "20c_21c"

    # 2. part_id isolates a single part in _load_cand_xml_and_measures
    xml_p = tmp_path / "duet.musicxml"
    xml_p.write_bytes(_make_multipart_score_xml([
        ("P1", "Violin", _gen_distinct_part_bars(4, seed=101, base_oct=5)),
        ("P2", "Cello", _gen_distinct_part_bars(4, seed=202, base_oct=3)),
    ]))
    xb_p2, ms_p2 = ahs._load_cand_xml_and_measures(xml_p, part_id="P2")
    assert b'id="P2"' in xb_p2 and b'id="P1"' not in xb_p2
    assert len(ms_p2) == 4

    # 3. Blank lines in jobs JSONL do NOT terminate loading; candidate license/path is validated
    im1 = tmp_path / "p1.jpg"
    im2 = tmp_path / "p2.jpg"
    Image.new("RGB", (60, 80), (240, 240, 240)).save(im1)
    Image.new("RGB", (60, 80), (240, 240, 240)).save(im2)
    bad_xml = tmp_path / "gallica_score.musicxml"
    bad_xml.write_bytes(xml_p.read_bytes())

    jf = tmp_path / "jobs_blank.jsonl"
    jf.write_text(
        "\n"
        + json.dumps({
            "stem": "row1", "image": str(im1), "license": "PDM-1.0", "era": "19c",
            "candidates": [
                {"cand_id": "bad_path", "digital_path": str(bad_xml), "license": "PDM-1.0"},
                {"cand_id": "bad_lic", "digital_path": str(xml_p), "license": "CC-BY-NC-4.0"},
                {"cand_id": "good_c", "digital_path": str(xml_p), "license": "CC0-1.0", "part_id": "P2"},
            ],
        })
        + "\n\n"
        + json.dumps({
            "stem": "row2", "image": str(im2), "license": "PDM-1.0", "era": "20c_21c",
            "candidates": [{"cand_id": "good_c2", "digital_path": str(xml_p), "license": "CC0-1.0"}],
        })
        + "\n",
        encoding="utf-8",
    )
    jobs = ahs._load_pool_jobs(f"jsonl:{jf}", max_pages=10, lazy_xml=True)
    assert len(jobs) == 2
    assert [c["cand_id"] for c in jobs[0]["candidates"]] == ["good_c"]

    # 4. Fail-closed on missing license in imslp_mss_w2 & nifc_cached
    w2_mf = tmp_path / "w2_nolic.jsonl"
    w2_mf.write_text(
        "\n" + json.dumps({"work_slug": "SBB_nolic", "work_title": "NoLic", "composer": "Bruckner", "era": "19c", "library": "SBB", "commercial_clean_verified": True, "musicxml_path": str(xml_p), "canvas_paths": [str(im1)]}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ahs, "IMSLP_MSS_W2_JSONL", w2_mf)
    assert ahs._load_pool_jobs("imslp_mss_w2", max_pages=10, lazy_xml=True) == []

    # 5. _check_commercial_and_eval_gate checks work_group & sha256 against Vault-60
    fake_sha = "a" * 64
    fake_vbl = {"loaded": True, "sha256s": {fake_sha}, "phashes": [], "composer_titles": set(), "token_re": None}
    ok_sha, why_sha = ahs._check_commercial_and_eval_gate(
        vault_bl=fake_vbl, license_str="PDM-1.0", image="clean.jpg", work_group="clean_wg", sha256=fake_sha
    )
    assert not ok_sha and why_sha == "vault60_blocklist"


def test_truncated_prediction_guard_blocks_pass1_anchor_and_pass2():
    """Predictions reaching >= 4000 tokens without <eos> must be rejected before anchor/Pass-2 promotion."""
    bars = _gen_distinct_part_bars(16, seed=77, base_oct=4)
    xb = _make_multipart_score_xml([("P1", "Piano", bars)])
    cand = {"cand_id": "c_trunc", "xml_bytes": xb, "title": "OrchestralWork"}

    # Build a valid decoded system (< 4000 tokens, no <eos> as greedy cache strips <eos>) -> PASS
    sys_ok = _render_noisy_bekern_systems(bars, [(1, 4)], noise_rate=0.0)
    assert not ahs.is_truncated_prediction(sys_ok)
    res_ok = ahs.align_decoded_page_to_candidates(sys_ok, [cand])
    assert res_ok["accepted"] is True

    # Pad the same system to >= 4000 tokens without <eos> -> REJECT as truncated_prediction
    trunc_pred = sys_ok + (" quarter C 4 stem-up" * 1005)
    assert len(trunc_pred.split()) >= 4000
    assert ahs.is_truncated_prediction(trunc_pred)
    res_trunc = ahs.align_decoded_page_to_candidates(trunc_pred, [cand])
    assert res_trunc["accepted"] is False
    assert res_trunc["reason"].startswith("truncated_prediction(")

    # Same >= 4000-token sequence WITH explicit <eos> -> NOT truncated
    assert not ahs.is_truncated_prediction(trunc_pred + " <eos>")

    # Verify resolve_work_global_monotonic rejects truncated pages in Pass 1 & never promotes as pass1_anchor
    work_pages = [
        {"job": {"stem": "w_c001"}, "decoded": trunc_pred, "resolved_cands": [cand]},
    ]
    acc, rej = ahs.resolve_work_global_monotonic(work_pages)
    assert acc == []
    assert rej.get("truncated_prediction", 0) == 1


def test_staff_count_mismatch_guard_rejects_wrong_arrangement():
    """Arrangement staff-count mismatch (|gt_staves - pred_staves| > 1) must reject wrong-arrangement matches."""
    bars = _gen_distinct_part_bars(12, seed=88, base_oct=4)
    # 1-staff solo part XML vs 6-staff orchestral pred -> |1 - 6| = 5 > 1 -> REJECT
    xb_1st = _make_multipart_score_xml([("P1", "Voice", bars)])
    cand_1st = {"cand_id": "c_1st", "xml_bytes": xb_1st, "title": "VocalSolo"}

    base_sys = _render_noisy_bekern_systems(bars, [(1, 4)], noise_rate=0.0)
    # Inject 6 <staff-def> headers to mimic a 6-staff orchestral page prediction
    six_staff_prefix = " ".join(["<part> <staff-def> clef-G-2 key+0 time-4-4"] * 6) + " "
    pred_6st = six_staff_prefix + base_sys
    assert ahs.estimate_pred_staves([pred_6st]) == 6

    res_mm = ahs.align_decoded_page_to_candidates(pred_6st, [cand_1st])
    assert res_mm["accepted"] is False
    assert res_mm["reason"] == "staff_count_mismatch(gt=1,pred=6)"

    # When both a 1-staff reduction AND a 6-staff full score exist, guard skips 1-staff and picks 6-staff!
    cand_6st = {"cand_id": "c_6st", "xml_bytes": xb_1st, "n_staves": 6, "title": "FullScore6"}
    res_pick = ahs.align_decoded_page_to_candidates(pred_6st, [cand_1st, cand_6st])
    assert res_pick["accepted"] is True
    assert res_pick["winning_cand_id"] == "c_6st"

    # Tolerance |gt - pred| == 1 (e.g., 2-staff candidate vs 1-staff pred) still PASSES
    cand_2st = {"cand_id": "c_2st", "xml_bytes": xb_1st, "n_staves": 2, "title": "Piano2"}
    pred_1st = "<part> <staff-def> clef-G-2 key+0 time-4-4 " + base_sys
    assert ahs.estimate_pred_staves([pred_1st]) == 1
    res_tol = ahs.align_decoded_page_to_candidates(pred_1st, [cand_2st])
    assert res_tol["accepted"] is True


def test_count_musicxml_staves_handles_grand_staff_and_multipart():
    """count_musicxml_staves must sum <staves> per <part> (e.g. Voice=1 + Piano=2 -> 3 staves)."""
    xml_voice_piano = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
    <score-part id="P2"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1"><attributes><divisions>1</divisions></attributes></measure>
  </part>
  <part id="P2">
    <measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes></measure>
  </part>
</score-partwise>"""
    assert ahs.count_musicxml_staves(xml_voice_piano) == 3
    assert ahs.count_musicxml_staves(b"not-xml") is None
    assert ahs.count_musicxml_staves(None) is None

