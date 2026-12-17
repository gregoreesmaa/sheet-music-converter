"""CPU-only unit tests for CatalogQuarantineFilter and _check_startup_eval_leakage hardening."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import build_symbolic_score_catalog as bsc  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402


def _make_filter(tmp_path: Path) -> bsc.CatalogQuarantineFilter:
    v03_path = tmp_path / "v03_eval_blocklist.json"
    v03_path.write_text(
        json.dumps(
            {
                "work_ids": [
                    "work-v03-rep-rehearsal-01-enigma-variations",
                    "work-v03-rep-utf8-lyrics-01-yczenie",
                    "work-v03-rep-utf8-lyrics-03-les-r-ves",
                ],
                "normalized_titles": [
                    "enigma variations",
                    "les r ves",
                    "yczenie",
                    "i mars the bringer of war",
                    "sanctus from faur requiem",
                    "krakowiak",
                ],
                "source_paths": [
                    r"D:\tmp\openscore-lieder\scores\Chaminade,_Cécile\_\Les_rêves\lc4999602.mxl",
                    r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin\014-1-KI.musicxml",
                    r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin\074-1-G-001.musicxml",
                    r"D:\tmp\hw_scale_100x\digital_scores_pd\pdmx_pd_mxl\QmTestFakeCid123456.mxl",
                ],
                "source_sha256s": [
                    "e13792bdd18524574e8bbc0314c5b1d41fc1eb646b7b115b25c8521122840cf5",
                    "bf0ce562b545575740f0ffd8bbcedf607247ccc0594f01325d4ca88f86fa6221",
                    "0cac7946a0f7ed44837dde7a0d65966e21f7cfe73d67955733d2cd324f1cb149",
                ],
                "image_sha256s": [],
                "gt_sha256s": [],
            }
        ),
        encoding="utf-8",
    )
    ns_manifest = tmp_path / "manifest.json"
    ns_manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "page_id": "cdr-beethoven-grosse-fuge",
                        "work_id": "work-beethoven-grosse-fuge",
                        "image_path": str(tmp_path / "cdr-beethoven-grosse-fuge.png"),
                        "gt_musicxml": str(tmp_path / "gt-p1-beethoven-grosse-fuge.musicxml"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return bsc.CatalogQuarantineFilter(
        repo_root=REPO_ROOT,
        northstar_manifest=ns_manifest,
        v03_blocklist_path=v03_path,
        extra_eval_manifests=(),
    )


def test_quarantine_blocks_v03_sha16_renamed_pdmx(tmp_path: Path) -> None:
    qf = _make_filter(tmp_path)
    # Renamed <sha256[:16]>.mxl in pdmx_curated without full sha256 or title metadata
    assert qf.reason_if_blocked(
        path_str=r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\e1\e13792bdd1852457.mxl",
        work_id="pdmx_e13792bdd1852457",
    ) is not None
    assert qf.reason_if_blocked(
        path_str=r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\0c\0cac7946a0f7ed44.mxl",
        work_id="pdmx_0cac7946a0f7ed44",
    ) is not None


def test_quarantine_blocks_v03_source_paths_and_nifc_chopin(tmp_path: Path) -> None:
    qf = _make_filter(tmp_path)
    assert qf.reason_if_blocked(
        path_str=r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin\014-1-KI.musicxml",
        work_id="nifc_014_1_ki",
    ) is not None
    assert qf.reason_if_blocked(
        path_str=r"D:\tmp\rerender_full\instruments_5k\008-1b-W-001-violoncello.musicxml",
        work_id="instruments_bank__008-1b-W-001-violoncello",
    ) is not None
    assert qf.reason_if_blocked(
        path_str=r"D:\tmp\rerender_full\instruments_5k\074-1-G-003.musicxml",
        work_id="instruments_bank__074-1-G-003",
    ) is not None


def test_quarantine_blocks_openscore_lcsq_and_haydn_op20(tmp_path: Path) -> None:
    qf = _make_filter(tmp_path)
    eval_ids = [
        "sq12397213", "sq7103818", "sq7294793", "sq7075297", "sq7078259", "sq7093885",
        "sq7397765", "lc5051346", "lc6491478", "lc5000459", "lc6024601", "lc6034442",
        "lc7374512", "sq10502527", "sq8071278", "sq10372717", "sq12113164", "sq7353137",
        "sq9010547", "lc4976769", "lc4999602", "lc30707789", "lc5016466",
        # Vault-60 Haydn Op.20
        "sq8075304", "sq8088531", "sq8455808", "sq8509238", "sq8796660", "sq8807040",
    ]
    for eid in eval_ids:
        reason = qf.reason_if_blocked(
            path_str=rf"D:\tmp\openscore-sq-repo\scores\Composer\Work\{eid}.mxl",
            work_id=f"openscore_{eid}",
        )
        assert reason is not None, f"Failed to block OpenScore eval ID {eid}"


def test_quarantine_blocks_vault60_and_suite31_works(tmp_path: Path) -> None:
    qf = _make_filter(tmp_path)
    cases = [
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\0b\0bc857bf4628ee51.mxl", "pdmx_0bc857bf4628ee51", "BWV 847: The Well-tempered Clavier", "Johann Sebastian Bach"),
        (r"D:\tmp\mined\music21_corpus\bwv846.musicxml", "music21_corpus_286535dfb99cf841", "bwv846", "bach"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\7b\7b0e0ea57d74161b.mxl", "pdmx_7b0e0ea57d74161b", "BWV 858: WTC", "J. S. Bach"),
        (r"D:\tmp\mined\music21_corpus\fosterBrownHair.musicxml", "music21_corpus_d41e7d26d2d300a2", "Jeanie With The Light Brown Hair", "Stephen Foster"),
        (r"D:\tmp\mined\music21_corpus\laDonnaEMobile.musicxml", "music21_corpus_5e7ebb833c29d4ac", "laDonnaEMobile", "verdi"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\ae\aed536497f5339fd.mxl", "pdmx_aed536497f5339fd", "MAPLE LEAF RAG", "Scott Joplin"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\42dHighlandRegimentStrathspey.abc", "music21_1", "42dHighlandRegimentStrathspey", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\AcrobatsHornpipe.abc", "music21_2", "AcrobatsHornpipe", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\AnnieHughesJig.abc", "music21_3", "AnnieHughesJig", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\AfterTheHareReel.abc", "music21_4", "AfterTheHareReel", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\BonnieKatesReel.abc", "music21_5", "BonnieKatesReel", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus\ryansMammoth\ButchersMarchJig.abc", "music21_6", "ButchersMarchJig", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\remote\zenodo_thesession\Bashful_Bachelor_The_144.xml", "zenodo_thesession_1", "Bashful Bachelor, The 144", "Unknown"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\d0\d0f3f6cdb7e17f7b.mxl", "pdmx_d0f3f6cdb7e17f7b", "the Boys of the Lough", "Traditional"),
        (r"D:\tmp\mined\openscore_orchestra\openscore_orch_Beethoven_Op_92_3.musicxml", "openscore_orch_Beethoven_Op_92_3", "Beethoven_Op.92_3", "Ludwig van Beethoven"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\8b\8bc2464cbd3d40ad.mxl", "pdmx_8bc2464cbd3d40ad", "Życzenie", "Fr. Chopin"),
    ]
    for path_str, wid, title, comp in cases:
        assert qf.reason_if_blocked(path_str=path_str, work_id=wid, title=title, composer=comp) is not None, f"Failed: {title}"


def test_quarantine_avoids_false_positives_on_clean_works(tmp_path: Path) -> None:
    qf = _make_filter(tmp_path)
    clean_cases = [
        (r"D:\tmp\rerender_full\instruments_5k\_work\musescore\batch_186\sc_00363.musicxml", "wave_instruments_5k_batch_186_sc_00363", "", ""),
        (r"D:\tmp\openscore-lieder\scores\Schoenberg,_Arnold\Op.15\lc5001111.mxl", "openscore_lieder_lc5001111", "Das Buch der hängenden Gärten, Op.15", "Arnold Schoenberg"),
        (r"D:\tmp\openscore-lieder\scores\Faisst,_Clara_Mathilda\4_Lieder,_Op.18\1_Du_liebe_Erde\lc6570092.mxl", "openscore_lieder_lc6570092", "4 Lieder, Op.18", "Clara Mathilda Faisst"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\64\642b208cb66e3ad3.mxl", "pdmx_642b208cb66e3ad3", "Der Lindenbaum", "Carl Loewe"),
        (r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\aa\aa11223344556677.mxl", "pdmx_aa11223344556677", "Etude in C Major Op. 10 No. 1", "Frédéric Chopin"),
    ]
    for path_str, wid, title, comp in clean_cases:
        reason = qf.reason_if_blocked(path_str=path_str, work_id=wid, title=title, composer=comp)
        assert reason is None, f"Unexpected false-positive block ({reason}) on {path_str}"


def test_startup_eval_leakage_catches_v03_blocklist_and_passes_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v03_path = tmp_path / "v03_eval_blocklist.json"
    v03_path.write_text(
        json.dumps(
            {
                "work_ids": ["work-v03-rep-rehearsal-02-vocalise"],
                "normalized_titles": ["vocalise"],
                "source_paths": [r"D:\tmp\openscore-lieder\scores\Chaminade,_Cécile\_\Les_rêves\lc4999602.mxl"],
                "source_sha256s": ["bca76d3ae8fe293a73d4e5243b64a7029f8df7eb33e78954a18aa8e77b9c8a29"],
                "image_sha256s": [],
                "gt_sha256s": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OMR_V03_BLOCKLIST_PATH", str(v03_path))

    # Clean row passes
    tuv._check_startup_eval_leakage(
        [
            {
                "image": r"D:\tmp\clean\page_001.png",
                "work_id": "pdmx_aa11223344556677",
                "source_sha256": "aa11223344556677" * 4,
                "source_id": "pdmx_curated",
            }
        ]
    )

    # Renamed sha16[:16] leak fails fast
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv._check_startup_eval_leakage(
            [
                {
                    "image": r"D:\tmp\iter32_new_hwsim_clean\images\i32hw_03818_ba34fa4ec71c.png",
                    "work_id": "pdmx_bca76d3ae8fe293a",
                    "source_sha256": "bca76d3ae8fe293a73d4e5243b64a7029f8df7eb33e78954a18aa8e77b9c8a29",
                    "source_id": "hw_sim_iter32_clean",
                }
            ]
        )

    # OpenScore lc*/sq* ID leak fails fast
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv._check_startup_eval_leakage(
            [
                {
                    "image": r"D:\tmp\iter20_prep\clamped_clean\ed\sq12397213_mscz_Gonville-29.jpg",
                    "work_id": "t32farm_lieder__sq12397213_mscz_Gonville-29",
                    "source_id": "t32farm_lieder",
                }
            ]
        )

    # NIFC Chopin stem leak fails fast
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv._check_startup_eval_leakage(
            [
                {
                    "image": r"D:\tmp\rerender_full\pd_landscape_600\pages\sc_00582_p16.jpg",
                    "work_id": "instruments_bank__008-1b-W-001-piano",
                    "source_id": "instruments_bank",
                }
            ]
        )

    # xml_sha256 / vault60_blocklist + tuple entry path both fail fast when leaked
    v60_path = tmp_path / "vault60_blocklist.json"
    v60_path.write_text(
        json.dumps(
            {
                "image_sha256s": [],
                "source_sha256s": ["deadbeef12345678" * 4],
                "gt_sha256s": [],
                "work_ids": ["vault60-test-work-id"],
                "page_ids": [],
                "manuscript_ids": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OMR_VAULT60_BLOCKLIST_PATH", str(v60_path))
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv._check_startup_eval_leakage(
            [
                {
                    "image": r"D:\tmp\clean\page_002.png",
                    "xml_sha256": "deadbeef12345678" * 4,
                    "source_id": "pdmx_curated",
                }
            ]
        )
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv._check_startup_eval_leakage(
            [(r"D:\tmp\mined\deadbeef12345678\page_001.png", "gt.txt")]
        )
