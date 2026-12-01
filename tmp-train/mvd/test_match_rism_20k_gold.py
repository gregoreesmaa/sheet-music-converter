#!/usr/bin/env python3
"""Unit tests for match_rism_20k_gold.py (CPU-only)."""

from __future__ import annotations

from pathlib import Path
import sys
import zipfile

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import match_rism_20k_gold as mr  # noqa: E402


def test_extract_composer_disambiguation() -> None:
    assert mr.extract_composer("Bach, Johann Sebastian (1685-1750)") == "bach"
    assert mr.extract_composer("Bach, Carl Philipp Emanuel") == ""
    assert mr.extract_composer("Bach, Johann Christian (1735-1782)") == ""
    assert mr.extract_composer("Bach, August Wilhelm (1796-1869)") == ""
    assert mr.extract_composer("Haydn, Joseph (1732-1809)") == "haydn"
    assert mr.extract_composer("Haydn, Michael (1737-1806)") == "mhaydn"
    assert mr.extract_composer("Schumann, Clara (1819-1896)") == "cschumann"
    assert mr.extract_composer("Schumann, Robert (1810-1856)") == "schumann"
    # Blank composer inferred from unambiguous catalog prefix
    assert mr.extract_composer("Suites; Manuscript copy; HWV 13; D-Dl") == "handel"
    assert mr.extract_composer("Fantasies; KV 608") == "mozart"


def test_extract_catalog_keys_ranges_and_anh() -> None:
    # BWV range extracts opening work without corrupting digits
    assert mr.extract_catalog_keys("Das wohltemperierte Klavier; BWV 846-869") == {"bwv:846"}
    assert mr.extract_catalog_keys("Das wohltemperierte Klavier; BWV 870-893") == {"bwv:870"}
    # BWV Anh. 114 must NOT collide with BWV 114
    assert "bwv:114" not in mr.extract_catalog_keys("Menuet in G major BWV Anh. 114")
    assert "bwv:114" in mr.extract_catalog_keys("Ach lieben Christen seid getrost; BWV 114, BC A 139")
    # Chromatic Fantasy special rule
    assert "bwv:903" in mr.extract_catalog_keys("Chromatische Fantasie und Fuge (Arrangement)")
    # Brahms McCB 51,2 & Beethoven KinB 119 & Schubert D-2 901 & Haydn Hob I:102
    assert {"op:51", "op:51:2"}.issubset(mr.extract_catalog_keys("Quartets; McCB 51,2"))
    assert "op:119" in mr.extract_catalog_keys("6 Bagatelles; KinB 119.1-6")
    assert "d:901" in mr.extract_catalog_keys("Wein und Liebe; D-2 901")
    assert "hob:i:102" in mr.extract_catalog_keys("Symphonies; Hob I:102")
    assert "woo:146" in mr.extract_catalog_keys("Sehnsucht; LvBWV WoO 146")


def test_is_excluded_source_path() -> None:
    assert mr.is_excluded_source_path(r"D:\tmp\debussy-omr\train_pages\foo.jpg")
    assert mr.is_excluded_source_path(r"D:\tmp\corpus10x-NC\cvc-muscima\x.mxl")
    assert mr.is_excluded_source_path(r"D:\tmp\corpus10x\openewld\x.mxl")
    assert mr.is_excluded_source_path(r"D:\tmp\suite31\hw-mozart-k458.mxl")
    assert not mr.is_excluded_source_path(r"D:\tmp\openscore-sq-repo\scores\Brahms\sq7302602.mxl")
    assert not mr.is_excluded_source_path(r"D:\tmp\rism-20k-gold-v25\pdmx_mxl\QmTest.mxl")


def test_detect_digital_n_staves(tmp_path: Path) -> None:
    # 2-staff piano .mxl (1 part, <staves>2</staves>)
    piano_xml = (
        "<score-partwise><part id='P1'><measure number='1'>"
        "<attributes><staves>2</staves></attributes></measure></part></score-partwise>"
    )
    piano_mxl = tmp_path / "piano.mxl"
    with zipfile.ZipFile(piano_mxl, "w") as zf:
        zf.writestr("META-INF/container.xml", "<container/>")
        zf.writestr("score.xml", piano_xml)
    assert mr.detect_digital_n_staves(piano_mxl) == 2

    # 4-part string quartet .mxl
    sq_xml = (
        "<score-partwise>"
        + "".join(f"<part id='P{i}'><measure number='1'><attributes/></measure></part>" for i in range(1, 5))
        + "</score-partwise>"
    )
    sq_mxl = tmp_path / "sq.mxl"
    with zipfile.ZipFile(sq_mxl, "w") as zf:
        zf.writestr("score.musicxml", sq_xml)
    assert mr.detect_digital_n_staves(sq_mxl) == 4

    # 1-staff part
    one_mxl = tmp_path / "one.mxl"
    with zipfile.ZipFile(one_mxl, "w") as zf:
        zf.writestr("score.xml", "<score-partwise><part id='P1'><measure number='1'/></part></score-partwise>")
    assert mr.detect_digital_n_staves(one_mxl) == 1

    # .krn with 2 **kern spines
    krn = tmp_path / "test.krn"
    krn.write_text("**kern\t**kern\t**dynam\n4c\t4e\t.\n", encoding="utf-8")
    assert mr.detect_digital_n_staves(krn) == 2
