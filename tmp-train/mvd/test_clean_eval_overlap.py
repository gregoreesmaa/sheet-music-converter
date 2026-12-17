#!/usr/bin/env python3
"""CPU-only unit tests for 5-layer eval contamination cleaner (clean_eval_overlap.py)."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import sys
import zipfile

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import clean_eval_overlap as ceo  # noqa: E402
from clean_eval_overlap import (  # noqa: E402
    EvalOverlapCleaner,
    OverlapMatch,
    compute_dhash64,
    compute_p12_hashes,
    compute_pd10_hashes,
    compute_phash_dct,
    extract_note_streams_from_bekern,
    extract_note_streams_from_musicxml,
)


# ---------------------------------------------------------------------------
# Fixtures: Synthetic eval_contamination_manifest.json + MusicXML/Bekern pairs
# ---------------------------------------------------------------------------


SAMPLE_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>6</duration><type>quarter</type><dot/></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""

SAMPLE_BEKERN_SAME = (
    "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
    "voice-1 quarter C 4 eighth E 4 eighth G 4 quarter A 4 dot eighth F 4 bar "
    "voice-1 quarter D 4 quarter B 4 quarter G 4 quarter E 4 bar "
    "<sys> <schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
    "voice-1 quarter F 4 quarter A 4 quarter C 5 quarter B 4 bar "
    "voice-1 whole C 5 bar "
    "<sys_lyr> v=1 @0 La la la </text_span>"
)

# Same contour transposed up a major 2nd (+2 semitones), rhythms altered -> triggers p12
SAMPLE_BEKERN_TRANSPOSED = (
    "<schema:full> <part> <staff-def> clef-G-2 key+2 time-4-4 "
    "voice-1 eighth D 4 eighth F 4 a1 eighth A 4 eighth B 4 eighth G 4 "
    "eighth E 4 eighth C 5 a1 eighth A 4 eighth F 4 a1 "
    "eighth G 4 eighth B 4 eighth D 5 eighth C 5 a1 eighth D 5 bar"
)

# Completely unrelated melody
UNRELATED_BEKERN = (
    "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
    "voice-1 eighth G 5 eighth F 5 eighth E 5 eighth D 5 eighth C 5 eighth D 5 "
    "eighth E 5 eighth F 5 bar "
    "voice-1 eighth G 5 eighth A 5 eighth B 5 eighth C 6 eighth D 6 eighth B 5 "
    "quarter G 5 bar"
)


@pytest.fixture()
def rich_manifest_path(tmp_path: Path) -> Path:
    xml_path = tmp_path / "eval_piece.musicxml"
    xml_path.write_text(SAMPLE_MUSICXML, encoding="utf-8")
    streams = extract_note_streams_from_musicxml(xml_path)
    pd10 = compute_pd10_hashes(streams)
    p12 = compute_p12_hashes(streams)
    assert len(pd10) >= 4
    assert len(p12) >= 2

    src_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9011223344556677889900aabbccddeeff"
    img_sha = "ffeeddccbbaa0099887766554433221100ffeeddccbbaa998877665544332211"

    manifest = {
        "schema_version": "eval-contamination-manifest-v1",
        "pages": [
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "als-rachmaninoff-vocalise",
                "image_sha256": img_sha,
                "source_sha256": src_sha,
                "sha16": src_sha[:16],
                "openscore_ids": ["lc4999602", "sq12397213"],
                "pdmx_ids": ["QmNy4ovJ2Q4moeT2UAFr1XHnj4hcU9wfzXeX38fdovJDjZ"],
                "rism_ids": ["rism_bsb_1001002055", "211009089"],
                "nifc_stems": ["065-1-BH-004", "008-1b-W-001-violoncello"],
                "gallica_arks": ["btv1b10023456z"],
                "file_stems": ["ns_v03_vocalise_p01"],
                "composer_aliases": ["Sergei Rachmaninoff", "Rachmaninoff"],
                "title_aliases": ["Vocalise", "Prelude in G Minor"],
                "pd10_hashes": pd10,
                "p12_hashes": p12,
                "dhash64": "a55a96693cc35aa5",
                "phash_dct": "c33c6996a55a1881",
            },
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "hwm-schubert-lindenbaum",
                "composer_aliases": ["Franz Schubert", "Schubert"],
                "title_aliases": ["Der Lindenbaum", "Winterreise D. 911 No. 5"],
            },
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "hwm-chopin-zyczenie",
                "composer_aliases": ["Fryderyk Chopin", "Chopin"],
                "title_aliases": ["Życzenie", "Zyczenie Op. 74 No. 1"],
            },
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "cdr-mussorgsky-pictures",
                "composer_aliases": ["Modest Mussorgsky", "Maurice Ravel"],
                "title_aliases": ["Pictures at an Exhibition", "Tableaux d'une Exposition"],
            },
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "als-mozart-k421",
                "composer_aliases": ["Wolfgang Amadeus Mozart", "Mozart"],
                "title_aliases": ["String Quartet No. 15 in D minor, K.421"],
            },
            {
                "eval_pack": "northstar_v03",
                "eval_page_id": "cdr-beethoven-op18n1",
                "composer_aliases": ["Ludwig van Beethoven", "Beethoven"],
                "title_aliases": ["String Quartet Op. 18 No. 1"],
            },
            {
                "eval_pack": "vault60",
                "eval_page_id": "vault-hwm-haydn-hob31",
                "composer_aliases": ["Joseph Haydn", "Haydn"],
                "title_aliases": ["String Quartet Op. 20 No. 1, Hob. III:31"],
            },
            {
                "eval_pack": "vault60",
                "eval_page_id": "vault-hwm-bach-bwv846",
                "composer_aliases": ["Johann Sebastian Bach", "Bach"],
                "title_aliases": ["Well-Tempered Clavier I Prelude BWV 846"],
            },
            {
                "eval_pack": "vault60",
                "eval_page_id": "vault-hwm-beethoven-sym1",
                "composer_aliases": ["Ludwig van Beethoven", "Beethoven"],
                "title_aliases": ["Symphony No. 1"],
            },
        ],
    }
    mpath = tmp_path / "eval_contamination_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


# ---------------------------------------------------------------------------
# Layer 1 Tests
# ---------------------------------------------------------------------------


def test_layer1_exact_hashes_and_ids(rich_manifest_path: Path) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)

    # Exact image_sha256
    m = cleaner.check_row({"image_sha256": "ffeeddccbbaa0099887766554433221100ffeeddccbbaa998877665544332211"})
    assert m is not None and m.layer == 1 and m.eval_page_id == "als-rachmaninoff-vocalise"

    # Renamed <sha16>.mxl in JIT catalog
    m = cleaner.check_row({"path": r"D:\jit_pool\a1b2c3d4e5f60718.mxl", "work_id": "renamed_score"})
    assert m is not None and m.layer == 1 and "sha16:a1b2c3d4e5f60718" in m.reason

    # OpenScore lc* and sq*
    m_lc = cleaner.check_row({"work_id": "openscore_lieder__lc4999602"})
    assert m_lc is not None and m_lc.layer == 1 and "lc4999602" in m_lc.reason
    m_sq = cleaner.check_row({"path": "/scores/quartets/sq12397213_cleaned.mscx"})
    assert m_sq is not None and m_sq.layer == 1 and "sq12397213" in m_sq.reason

    # PDMX Qm*
    m_qm = cleaner.check_row({"source_score": "pdmx:QmNy4ovJ2Q4moeT2UAFr1XHnj4hcU9wfzXeX38fdovJDjZ.mxl"})
    assert m_qm is not None and m_qm.layer == 1 and "pdmx_id" in m_qm.reason

    # RISM IDs
    m_r1 = cleaner.check_row({"rism_id": "211009089"})
    assert m_r1 is not None and m_r1.layer == 1 and "rism_id" in m_r1.reason
    m_r2 = cleaner.check_row({"orig_image_path": r"D:\hw\rism_bsb_1001002055_c03.jpg"})
    assert m_r2 is not None and m_r2.layer == 1 and "rism_id" in m_r2.reason

    # NIFC stem
    m_nifc = cleaner.check_row({"path": r"D:\corpus\chopin\065-1-BH-004_p02.png"})
    assert m_nifc is not None and m_nifc.layer == 1

    # Gallica ARK btv1b*
    m_gal = cleaner.check_row({"source_id": "gallica_ark:/12148/btv1b10023456z/f12"})
    assert m_gal is not None and m_gal.layer == 1 and "btv1b10023456z" in m_gal.reason


def test_fallback_to_v03_and_vault60_blocklists(tmp_path: Path) -> None:
    # Missing eval_contamination_manifest.json triggers graceful fallback
    missing = tmp_path / "eval_contamination_manifest.json"
    cleaner = EvalOverlapCleaner.from_manifest(missing)
    assert len(cleaner.loaded_manifests) >= 1

    # Vault-60 ID check + generic page stem non-false-positive check
    m_v60 = cleaner.check_row({"work_id": "vault-hwm-01"})
    assert m_v60 is not None and m_v60.layer == 1 and m_v60.eval_pack == "vault60"

    # Generic stem like p0001 from an unrelated manuscript must NOT false-positive
    assert cleaner.check_row({"image": r"D:\unrelated_book\p0001.jpg", "work_id": "unrelated_01"}) is None


# ---------------------------------------------------------------------------
# Layer 2 Tests: Typos, Slight Mismatches, Catalog Keys & Anti-FP Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "row,expected_page_id",
    [
        ({"title": "Rachmaninov - Vocalisse"}, "als-rachmaninoff-vocalise"),
        ({"composer": "Rachmaninov", "title": "Vocalisse"}, "als-rachmaninoff-vocalise"),
        ({"title": "Lindenbaumm"}, "hwm-schubert-lindenbaum"),
        ({"title": "Zyczenie"}, "hwm-chopin-zyczenie"),
        ({"title": "Pictures at an Exhibtion"}, "cdr-mussorgsky-pictures"),
        ({"title": "Mozart KV 421"}, "als-mozart-k421"),
        ({"composer": "W. A. Mozart", "title": "String Quartet KV421"}, "als-mozart-k421"),
        ({"composer": "Beethoven", "title": "Quartet Op18 No1"}, "cdr-beethoven-op18n1"),
        ({"composer": "Haydn", "title": "Quartet Hob. III_31"}, "vault-hwm-haydn-hob31"),
        ({"composer": "J. S. Bach", "title": "Prelude BWV846"}, "vault-hwm-bach-bwv846"),
    ],
)
def test_layer2_typos_and_catalog_keys_caught(
    rich_manifest_path: Path, row: dict, expected_page_id: str
) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)
    match = cleaner.check_row(row, check_symbolic=False, check_image_hash=False)
    assert match is not None, f"Expected match for {row}"
    assert match.layer == 2
    assert match.eval_page_id == expected_page_id


@pytest.mark.parametrize(
    "clean_row",
    [
        # Different composer with generic "Prelude"
        {"composer": "Bach", "title": "Prelude in C"},
        {"title": "Bach Prelude in C"},
        # Generic title alone without composer/opus/key
        {"title": "Sonata No. 1"},
        {"title": "Prelude"},
        # Same composer, DIFFERENT catalog key / number
        {"composer": "Mozart", "title": "Symphony No. 40 KV 550"},
        {"composer": "Beethoven", "title": "String Quartet Op. 18 No. 2"},
        {"composer": "Bach", "title": "Fugue BWV 847"},
        {"composer": "Haydn", "title": "String Quartet Hob. III:75"},
        {"composer": "Beethoven", "title": "Symphony No. 5"},
    ],
)
def test_layer2_no_false_positives_on_generic_or_different_works(
    rich_manifest_path: Path, clean_row: dict
) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)
    match = cleaner.check_row(clean_row, check_symbolic=False, check_image_hash=False)
    assert match is None, f"Unexpected false positive for {clean_row}: {match}"


# ---------------------------------------------------------------------------
# Layer 3 Tests: Symbolic Musical Fingerprinting (pd10 & p12)
# ---------------------------------------------------------------------------


def test_layer3_renamed_bekern_and_mxl_and_transposed_caught(
    rich_manifest_path: Path, tmp_path: Path
) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)

    # 1. Completely renamed .bekern with zero metadata
    renamed_bek = tmp_path / "random_xyz_001.txt"
    renamed_bek.write_text(SAMPLE_BEKERN_SAME, encoding="utf-8")
    m_bek = cleaner.check_row(
        {
            "image": r"D:\totally_unrelated\img_99999.jpg",
            "bekerns": [str(renamed_bek)],
            "work_id": "synthetic_score_99999",
        }
    )
    assert m_bek is not None
    assert m_bek.layer == 3
    assert m_bek.eval_page_id == "als-rachmaninoff-vocalise"
    assert "pd10_shingles" in m_bek.reason

    # 2. Renamed .mxl & .musicxml.gz in JIT catalog
    mxl_path = tmp_path / "completely_opaque_name.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("score.musicxml", SAMPLE_MUSICXML)
    m_mxl = cleaner.check_row({"path": str(mxl_path), "work_id": "jit_opaque_01"})
    assert m_mxl is not None and m_mxl.layer == 3

    gz_path = tmp_path / "completely_opaque_name.musicxml.gz"
    with gzip.open(gz_path, "wb") as gz:
        gz.write(SAMPLE_MUSICXML.encode("utf-8"))
    m_gz = cleaner.check_row({"path": str(gz_path), "work_id": "jit_opaque_02"})
    assert m_gz is not None and m_gz.layer == 3

    # 3. Transposed + altered rhythm caught via p12 contour
    trans_bek = tmp_path / "random_transposed_002.txt"
    trans_bek.write_text(SAMPLE_BEKERN_TRANSPOSED, encoding="utf-8")
    m_trans = cleaner.check_row({"bekerns": [str(trans_bek)], "work_id": "transposed_99"})
    assert m_trans is not None and m_trans.layer == 3 and "p12_contour" in m_trans.reason

    # 4. Unrelated score NOT flagged
    unrel_bek = tmp_path / "clean_unrelated.txt"
    unrel_bek.write_text(UNRELATED_BEKERN, encoding="utf-8")
    assert cleaner.check_row({"bekerns": [str(unrel_bek)], "work_id": "clean_work_1"}) is None

    # 5. Degenerate repeated-note stream produces zero p12 hashes (anti-FP)
    rep_bek = "voice-1 " + " ".join(["quarter C 4"] * 16) + " bar"
    assert compute_p12_hashes(extract_note_streams_from_bekern(rep_bek)) == []

    # 6. check_symbolic=False skips Layer 3
    assert cleaner.check_row({"bekerns": [str(renamed_bek)]}, check_symbolic=False) is None


# ---------------------------------------------------------------------------
# Layer 4 Tests: Perceptual Image Hash Matching & White-Paper Guard
# ---------------------------------------------------------------------------


def test_layer4_perceptual_image_hash_and_white_paper_guard(
    rich_manifest_path: Path, tmp_path: Path
) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)

    # 1. Precomputed dhash64 within Hamming <= 4 and phash_dct within <= 6 -> caught
    # Flip 2 bits in dhash64 (a55a96693cc35aa5 -> a55a96693cc35aa6: 0b0101 -> 0b0110, dist=2)
    m_hit = cleaner.check_row(
        {
            "dhash64": "a55a96693cc35aa6",
            "phash_dct": "c33c6996a55a1882",  # dist=2
        }
    )
    assert m_hit is not None
    assert m_hit.layer == 4
    assert m_hit.eval_page_id == "als-rachmaninoff-vocalise"

    # 2. dhash64 within <= 4 BUT phash_dct > 6 -> rejected as false positive!
    m_reject = cleaner.check_row(
        {
            "dhash64": "a55a96693cc35aa5",
            "phash_dct": "0000ffffffff0000",
        }
    )
    assert m_reject is None

    # 3. White-paper / blank image (low-entropy hash) -> NOT false flagged
    PIL_Image = pytest.importorskip("PIL.Image")
    blank_path = tmp_path / "blank_white.png"
    PIL_Image.new("L", (128, 128), color=255).save(blank_path)
    blank_manifest = tmp_path / "blank_eval.json"
    blank_manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "eval_pack": "test",
                        "eval_page_id": "blank-eval-01",
                        "dhash64": "0000000000000000",
                        "phash_dct": "0000000000000000",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    blank_cleaner = EvalOverlapCleaner.from_manifest(blank_manifest)
    assert blank_cleaner.check_row({"image": str(blank_path)}) is None

    # 4. Real textured PNG computed on-the-fly from disk matches itself
    img_path = tmp_path / "textured_score.png"
    im = PIL_Image.new("L", (128, 128), color=240)
    for y in range(20, 110, 10):
        for x in range(10, 118):
            im.putpixel((x, y), 20 if (x + y) % 5 else 200)
    for x in range(25, 100, 15):
        for y in range(20, 80):
            im.putpixel((x, y), 15)
    im.save(img_path)

    dh = compute_dhash64(img_path)
    ph = compute_phash_dct(img_path)
    assert dh is not None and ph is not None

    img_manifest = tmp_path / "img_eval.json"
    img_manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "eval_pack": "northstar_v03",
                        "eval_page_id": "img-eval-01",
                        "dhash64": dh,
                        "phash_dct": ph,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    img_cleaner = EvalOverlapCleaner.from_manifest(img_manifest)
    m_disk = img_cleaner.check_row({"image": str(img_path)})
    assert m_disk is not None and m_disk.layer == 4 and m_disk.eval_page_id == "img-eval-01"
    assert img_cleaner.check_row({"image": str(img_path)}, check_image_hash=False) is None


# ---------------------------------------------------------------------------
# Layer 5 Tests: Atomic clean_jsonl Round-Trip & CLI
# ---------------------------------------------------------------------------


def test_layer5_clean_jsonl_atomic_roundtrip_and_cli(
    rich_manifest_path: Path, tmp_path: Path
) -> None:
    cleaner = EvalOverlapCleaner.from_manifest(rich_manifest_path)

    renamed_bek = tmp_path / "opaque_score.txt"
    renamed_bek.write_text(SAMPLE_BEKERN_SAME, encoding="utf-8")

    rows = [
        {"work_id": "clean_1", "composer": "Bach", "title": "Prelude in C"},
        {"work_id": "leak_l1_sha16", "path": r"D:\pool\a1b2c3d4e5f60718.mxl"},
        {"work_id": "leak_l2_typo", "title": "Rachmaninov - Vocalisse"},
        {"work_id": "leak_l3_sym", "bekerns": [str(renamed_bek)]},
        {"work_id": "leak_l4_img", "dhash64": "a55a96693cc35aa6", "phash_dct": "c33c6996a55a1882"},
        {"work_id": "clean_2", "title": "Sonata No. 1", "dhash64": "123456789abcdef0"},
    ]
    in_jsonl = tmp_path / "train_manifest.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_jsonl = tmp_path / "train_manifest.clean.jsonl"
    report_path = tmp_path / "clean_report.json"

    # Dry-run does not create out_jsonl
    dry_rep = cleaner.clean_jsonl(in_jsonl, out_jsonl, dry_run=True)
    assert dry_rep["total_rows"] == 6
    assert dry_rep["kept_rows"] == 2
    assert dry_rep["dropped_rows"] == 4
    assert dry_rep["by_layer"] == {"1": 1, "2": 1, "3": 1, "4": 1}
    assert not out_jsonl.exists()

    # Actual write + report JSON
    rep = cleaner.clean_jsonl(in_jsonl, out_jsonl, report_json=report_path)
    assert rep["kept_rows"] == 2
    assert rep["dropped_rows"] == 4
    assert out_jsonl.is_file()
    assert report_path.is_file()
    # Ensure no leftover temp files
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]

    kept_lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["work_id"] for r in kept_lines] == ["clean_1", "clean_2"]

    # In-place atomic clean + CLI --fail-on-overlap
    rc_fail = ceo.main(
        [
            "-i",
            str(in_jsonl),
            "-m",
            str(rich_manifest_path),
            "--dry-run",
            "--fail-on-overlap",
            "-q",
        ]
    )
    assert rc_fail == 2

    rc_ok = ceo.main(
        [
            "-i",
            str(in_jsonl),
            "-m",
            str(rich_manifest_path),
            "--in-place",
            "-q",
        ]
    )
    assert rc_ok == 0
    in_place_lines = [json.loads(ln) for ln in in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["work_id"] for r in in_place_lines] == ["clean_1", "clean_2"]


def test_missing_extra_blocklist_raises_file_not_found(tmp_path: Path, rich_manifest_path: Path) -> None:
    missing_bl = tmp_path / "does_not_exist_blocklist.json"
    assert not missing_bl.exists()

    with pytest.raises(FileNotFoundError, match="Extra blocklist not found"):
        ceo.EvalOverlapCleaner.from_manifest(
            rich_manifest_path,
            extra_blocklists=[missing_bl],
        )

    in_jsonl = tmp_path / "dummy.jsonl"
    in_jsonl.write_text(json.dumps({"work_id": "clean_1", "title": "Clean"}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Extra blocklist not found"):
        ceo.main(
            [
                "-i",
                str(in_jsonl),
                "-m",
                str(rich_manifest_path),
                "--extra-blocklist",
                str(missing_bl),
                "--dry-run",
                "-q",
            ]
        )
