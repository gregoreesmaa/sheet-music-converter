#!/usr/bin/env python3
"""Unit tests for Fix-R1-8: <staff> tracking, XML namespaces/backup/mismatch, license gates, and slicer hygiene."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import align_gold_via_bekern as agb  # noqa: E402
import build_clean_strips_and_tails as bcst  # noqa: E402
import diagnose_real_hw_train as drht  # noqa: E402
import filter_pseudo_hw_topo as fpht  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402


def test_parse_bekern_tracks_staff_separator() -> None:
    """Multi-staff `voice-1` notes separated by `<staff>` MUST NOT interleave."""
    # 2-staff piano system, 2 bars:
    # Staff 0 voice-1: m1 C5 E5 G5 F#5 | m2 G5 Bb5 A5 D5
    # Staff 1 voice-1: m1 C3 G3 C3 G3  | m2 D3 A3 D3 A3
    bekern = (
        "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 "
        "voice-1 quarter C 5 quarter E 5 quarter G 5 quarter F 5 a1 "
        "<staff> "
        "voice-1 quarter C 3 quarter G 3 quarter C 3 quarter G 3 "
        "bar "
        "voice-1 quarter G 5 quarter B 5 a-1 quarter A 5 quarter D 5 "
        "<staff> "
        "voice-1 quarter D 3 quarter A 3 quarter D 3 quarter A 3 "
        "bar"
    )
    sig = agb.parse_bekern_system_signature(bekern, sys_idx=0)
    assert sig.n_staves == 2
    assert sig.n_measures == 2
    assert "s0_voice-1" in sig.voice_streams
    assert "s1_voice-1" in sig.voice_streams
    # Staff 0 pitches: C5=72, E5=76, G5=79, F#5=78, G5=79, Bb5=82, A5=81, D5=74
    assert sig.voice_streams["s0_voice-1"][0] == (72, 76, 79, 78, 79, 82, 81, 74)
    # Staff 1 pitches: C3=48, G3=55, C3=48, G3=55, D3=50, A3=57, D3=50, A3=57
    assert sig.voice_streams["s1_voice-1"][0] == (48, 55, 48, 55, 50, 57, 50, 57)
    # Primary melody is s0_voice-1 (not interleaved with bass!)
    assert sig.melody_pitches == (72, 76, 79, 78, 79, 82, 81, 74)


def test_allowed_archives_and_blocked_substrings() -> None:
    """All 6 formerly dead colon-prefixed archives work; doremi/deb_/btv1b blocked."""
    for arch in (
        "archive_bsb_sbb:sbb",
        "archive_bsb_sbb:bsb",
        "archive_onb_loc_bach:d-leb",
        "rism_iiif:d-b",
        "rism_iiif:d-dl",
        "rism_iiif:d-mbs",
    ):
        assert agb.is_commercial_clean(arch, "PDM 1.0", "CC0-1.0"), f"Should allow {arch}"

    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", image_path="/data/deb_001.jpg")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", image_path="/data/btv1b12345.jpg")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", score_path="/data/doremi/score.mxl")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", digital_license="CC-BY-3.0")


def test_xml_namespace_stripping_backup_and_part_measure_mismatch() -> None:
    """Namespaced MusicXML parses cleanly; <backup> keeps staves separate; mismatch detected."""
    ns_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise xmlns="http://www.musicxml.org/ns/score-partwise" version="3.1">'
        '<part id="P1">'
        '<measure number="1">'
        '<attributes><divisions>4</divisions><staves>2</staves></attributes>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>8</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>'
        '<note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>'
        '</measure>'
        '</part>'
        '<part id="P2">'
        '<measure number="1"><attributes><divisions>4</divisions></attributes>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note></measure>'
        '<measure number="2">'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note></measure>'
        '</part>'
        '</score-partwise>'
    ).encode("utf-8")

    measures, meta = agb.extract_mxl_measures(ns_xml)
    assert meta["n_parts"] == 2
    assert meta["n_staves"] == 3
    assert meta["part_measure_counts"] == [1, 2]
    assert meta["part_measure_mismatch"] is True
    assert len(measures) == 2

    # Ensure extract_melodic_ngrams works on namespaced XML without error
    ng12, ng10 = agb.extract_melodic_ngrams(ns_xml)
    assert isinstance(ng12, set) and isinstance(ng10, set)


def test_modelfree_slicer_quarantine_and_license_gate() -> None:
    assert mfs.check_quarantine_and_license({"image_path": r"D:\tmp\deb_001.jpg"})[0] is True
    assert mfs.check_quarantine_and_license({"work_source_path": r"D:\tmp\DoReMi\foo.mxl"})[0] is True
    assert mfs.check_quarantine_and_license({"archive": "gallica"})[0] is True
    assert mfs.check_quarantine_and_license({"digital_license": "CC-BY-NC 4.0"})[0] is True
    assert mfs.check_quarantine_and_license({"image_path": r"D:\tmp\slub_001.jpg", "license": "PDM 1.0"})[0] is False


def test_build_clean_strips_eval_blocklist_and_license_allowlist() -> None:
    assert bcst.normalize_allowlist_license("CC0-1.0") == "CC0 1.0"
    assert bcst.normalize_allowlist_license("PDM-1.0") == "PDM 1.0"
    assert bcst.normalize_allowlist_license("CC-BY-4.0") == "CC-BY 4.0"
    assert bcst.normalize_allowlist_license("MIT") == "MIT"
    assert bcst.normalize_allowlist_license("Apache-2.0") == "Apache-2.0"
    assert bcst.normalize_allowlist_license("PD") is None
    assert bcst.normalize_allowlist_license("CC-BY-3.0") is None
    assert bcst.normalize_allowlist_license("CC-BY-NC-4.0") is None

    slugs, hashes = bcst.load_eval_exclusion_sets()
    assert len(hashes) >= 45  # Suite31 clean + photo sha256s loaded from item["clean"]["sha256"]
    assert "mozart-k464" in slugs  # hw-mozart-k464 stripped of hw-
    assert "ds0072-3" in slugs  # gate20/exclusion.json loaded
    assert bcst.match_eval_slug(slugs, "Mozart_K464_quartet") is not None
    assert bcst.is_quarantined_name("hw-mozart-k458") is not None


def test_r2_url_licenses_and_rism_pdm_hw_intl_blocked() -> None:
    """R2: URL-form by-nc/by-nd/by/3.0, non-allowlisted digital_license, and rism-pdm-hw-intl are blocked."""
    assert not agb.is_commercial_clean("slub-dresden", "https://creativecommons.org/licenses/by-nc/4.0/")
    assert not agb.is_commercial_clean("slub-dresden", "https://creativecommons.org/licenses/by-nd/4.0/")
    assert not agb.is_commercial_clean("slub-dresden", "https://creativecommons.org/licenses/by/3.0/")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", digital_license="https://creativecommons.org/licenses/by/3.0/")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", digital_license="Custom Proprietary License")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", image_path=r"D:\tmp\rism-pdm-hw-intl\page01.jpg")
    assert agb.is_commercial_clean("slub-dresden", "PDM 1.0", digital_license="CC-BY-4.0")

    # modelfree_slicer: licenses/by/3.0 and bare bnf blocked
    assert mfs.check_quarantine_and_license({"license": "https://creativecommons.org/licenses/by/3.0/"})[0] is True
    assert mfs.check_quarantine_and_license({"archive": "bnf"})[0] is True


def test_r2_pre_engraved_full_field_quarantine_and_short_catalog_slugs() -> None:
    """R2: build_clean_strips_and_tails checks bnf, rism-pdm-hw-intl, paired_anchor_id, >=4-char catalog slugs, and full fields."""
    assert bcst.is_quarantined_name("bnf_archive") is not None
    assert bcst.is_quarantined_name(r"D:\tmp\rism-pdm-hw-intl\foo.jpg") is not None

    slugs, _ = bcst.load_eval_exclusion_sets()
    eval_tokens = {s for s in slugs if len(s) >= 4}
    # paired_anchor_id loaded & stripped of anchor-
    assert "repeats-melody" in slugs or "fiddle-strathspey" in slugs
    # >=4-char catalog slugs matched on combined composer+title
    assert bcst.match_eval_slug(eval_tokens, "Mozart String Quartet K. 464") is not None
    assert bcst.match_eval_slug(eval_tokens, "Beethoven Grosse Fuge Op. 133") is not None

    # _pre_engraved_v3_row rejects quarantined composer/title/source/work_id/engraver_family
    base = {
        "image": r"D:\tmp\fake_clean_page.jpg",
        "license": "PDM 1.0",
        "composer": "DebussyC",
        "title": "Clair de Lune",
    }
    assert bcst._pre_engraved_v3_row(base, "labelled_engravers", eval_tokens=eval_tokens) is None

    eval_row = {
        "image": r"D:\tmp\fake_clean_page.jpg",
        "license": "PDM 1.0",
        "composer": "Wolfgang Amadeus Mozart",
        "title": "String Quartet K. 464",
    }
    assert bcst._pre_engraved_v3_row(eval_row, "labelled_engravers", eval_tokens=eval_tokens) is None


def test_r2_topo_header_clef_bar_break_and_missing_path() -> None:
    """R2: header-clef scan breaks on BAR_LIKES; missing .txt path returns ref_sys=0."""
    # Single-staff system with a mid-piece clef change after a barline and NO voice- token
    toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "5", "bar", "clef-F-4", "quarter", "C", "3", "bar"]
    assert fpht.count_staves_in_system_tokens(toks) == 1
    assert drht.count_staves_in_system(toks) == 1

    # Missing .txt/.bekern file path must NOT be parsed as 1-staff text
    topo = fpht.extract_ref_topology([r"D:\tmp\does_not_exist_12345\sys_00.txt"])
    assert topo["ref_sys"] == 0
    assert topo["ref_staves"] == 0
    assert topo["ref_total_staves"] == 0


def test_r3_collect_permissive_eval_4char_split_and_mutopia_ly_cleanup(tmp_path: pathlib.Path, monkeypatch) -> None:
    """R3: collect_permissive_score_candidates catches 4-char eval slugs (k464) & split composer+title; cleanup_pre_engraved purges mutopia/ly orphans & CC-BY-3.0/Debussy."""
    pd_dir = tmp_path / "digital_scores_pd"
    pd_dir.mkdir(parents=True, exist_ok=True)
    manifest_fp = pd_dir / "manifest_pd_digital_scores_all_eras.jsonl"
    rows = [
        # 4-char catalog eval slug ('k464') alone in path/title -> must be skipped
        {
            "musicxml": str(tmp_path / "quartet_k464_mvt1.mxl"),
            "license": "CC0-1.0",
            "composer": "Anonymous",
            "title": "Quartet in A major K. 464",
        },
        # Split composer + title matching 'mozart-k464' / 'beethoven-op133' -> must be skipped
        {
            "musicxml": str(tmp_path / "work_0002.mxl"),
            "license": "PDM-1.0",
            "composer": "Wolfgang Amadeus Mozart",
            "title": "String Quartet No. 18 K. 464",
        },
        # Split composer + title matching 'beethoven-op133' -> must be skipped
        {
            "musicxml": str(tmp_path / "work_0003.mxl"),
            "license": "CC-BY-4.0",
            "composer": "Ludwig van Beethoven",
            "title": "Grosse Fuge Op. 133",
        },
        # Clean non-eval permissive candidate -> must be kept
        {
            "musicxml": str(tmp_path / "haydn_hob_iii_17.mxl"),
            "license": "CC0-1.0",
            "composer": "Joseph Haydn",
            "title": "String Quartet Op. 9 No. 4",
        },
    ]
    manifest_fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(bcst, "HW_SCALE_DIR", tmp_path)
    cands, stats = bcst.collect_permissive_score_candidates()
    assert len(cands) == 1
    assert cands[0]["composer"] == "Joseph Haydn"
    assert stats.get("skipped_eval_overlap", 0) == 3

    # Verify cleanup_pre_engraved purges orphaned & CC-BY-3.0/by/3.0/Debussy .ly/.zip files
    pre_dir = tmp_path / "pre_engraved"
    mut_dir = pre_dir / "labelled_engravers" / "mutopia"
    ly_dir = mut_dir / "ly"
    pages_dir = mut_dir / "pages"
    ly_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    good_img = pages_dir / "mutopia_100_p001.jpg"
    good_img.write_bytes(b"\xff\xd8\xff\xd9")
    good_ly = ly_dir / "mutopia_100.ly"
    good_ly.write_text('copyright = "Public Domain"\ncomposer = "Bach"\n', encoding="utf-8")

    bad_cc3_ly = ly_dir / "mutopia_999.ly"
    bad_cc3_ly.write_text('copyright = "https://creativecommons.org/licenses/by/3.0/"\n', encoding="utf-8")

    orphan_ly = ly_dir / "mutopia_888.ly"
    orphan_ly.write_text('copyright = "Public Domain"\n', encoding="utf-8")

    bad_deb_zip = ly_dir / "mutopia_777.zip"
    with zipfile.ZipFile(bad_deb_zip, "w") as zf:
        zf.writestr("piece.ly", 'composer = "Claude Debussy"\n')

    mut_manifest = mut_dir / "mutopia_manifest.jsonl"
    mut_manifest.write_text(
        json.dumps(
            {
                "image": str(good_img),
                "xml_path": str(good_ly),
                "license": "PDM 1.0",
                "composer": "BachJS",
                "title": "Invention No. 1",
                "engraver_family": "lilypond",
                "width": 100,
                "height": 100,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    res = bcst.cleanup_pre_engraved(pre_dir=pre_dir)
    assert res["mutopia_kept"] == 1
    assert res["mutopia_deleted_ly"] == 3
    assert good_ly.exists()
    assert not bad_cc3_ly.exists()
    assert not orphan_ly.exists()
    assert not bad_deb_zip.exists()


def test_commercial_clean_pdm_hyphen_and_vetted_pd_archives() -> None:
    import align_gold_via_bekern as ag

    # Default strict mode accepts hyphenated PDM-1.0 & normalized institutional Polona
    assert ag.is_commercial_clean(
        "Polona / National Library of Poland (PL-Wn)",
        "PDM-1.0",
    )
    # Default strict mode rejects Wikimedia/IA
    assert not ag.is_commercial_clean(
        "Wikimedia Commons (commons.wikimedia.org)",
        "PDM-1.0",
    )
    assert not ag.is_commercial_clean(
        "unlabeled_10k_real",
        "Public Domain (IMSLP / Internet Archive)",
    )
    # Opt-in allow_vetted_pd_archives accepts pre-vetted Wikimedia/IA PD
    assert ag.is_commercial_clean(
        "Wikimedia Commons (commons.wikimedia.org)",
        "PDM-1.0",
        allow_vetted_pd_archives=True,
    )
    assert ag.is_commercial_clean(
        "unlabeled_10k_real",
        "Public Domain (IMSLP / Internet Archive)",
        allow_vetted_pd_archives=True,
    )
    # Even with allow_vetted_pd_archives=True, Gallica/NC/openewld/muscima stay HARD BLOCKED
    assert not ag.is_commercial_clean(
        "gallica",
        "PDM-1.0",
        allow_vetted_pd_archives=True,
    )
    assert not ag.is_commercial_clean(
        "Wikimedia Commons (commons.wikimedia.org)",
        "CC-BY-NC 4.0",
        allow_vetted_pd_archives=True,
    )
    assert not ag.is_commercial_clean(
        "internet_archive",
        "PDM-1.0",
        image_path="D:/tmp/corpus10x-NC/cvc-muscima/p01.jpg",
        allow_vetted_pd_archives=True,
    )
    assert not ag.is_commercial_clean(
        "openewld",
        "PDM-1.0",
        allow_vetted_pd_archives=True,
    )
