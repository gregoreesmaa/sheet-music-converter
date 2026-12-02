#!/usr/bin/env python3
"""Unit tests for harvest_gold_v2.py (CPU-only, offline)."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import eval_uni_suite31 as eus  # noqa: E402
import harvest_gold_v2 as hg  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402


class TestHarvestGoldV2(unittest.TestCase):
    def test_strict_allowed_and_blocked_hosts(self) -> None:
        self.assertTrue(hg.is_strict_allowed_url("https://iiif.slub-dresden.de/iiif/2/415089603/manifest.json"))
        self.assertTrue(hg.is_strict_allowed_url("https://content.staatsbibliothek-berlin.de/dc/PPN123456/manifest"))
        self.assertTrue(hg.is_strict_allowed_url("https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00012345/manifest"))
        self.assertTrue(hg.is_strict_allowed_url("https://iiif.onb.ac.at/presentation/ABO/123/manifest"))
        self.assertTrue(hg.is_strict_allowed_url("https://www.loc.gov/item/ihas.100001/manifest.json"))
        self.assertTrue(hg.is_strict_allowed_url("https://www.bach-digital.de/api/iiif/presentation/v2/123/manifest"))
        # Hard-blocked archives
        self.assertFalse(hg.is_strict_allowed_url("https://gallica.bnf.fr/iiif/ark:/12148/btv1b/manifest.json"))
        self.assertFalse(hg.is_strict_allowed_url("https://polona.pl/iiif/item/123/manifest.json"))
        self.assertFalse(hg.is_strict_allowed_url("https://www.e-manuscripta.ch/i3f/v20/123/manifest"))
        self.assertFalse(hg.is_strict_allowed_url("https://commons.wikimedia.org/wiki/File:test.jpg"))
        self.assertFalse(hg.is_strict_allowed_url("https://archive.org/details/test"))

    def test_strict_license_verification(self) -> None:
        url = "https://iiif.slub-dresden.de/iiif/2/123/manifest.json"
        ok, _ = hg.verify_strict_iiif_license({"license": "https://creativecommons.org/publicdomain/mark/1.0/"}, url)
        self.assertTrue(ok)
        ok, _ = hg.verify_strict_iiif_license({"rights": "https://creativecommons.org/publicdomain/zero/1.0/"}, url)
        self.assertTrue(ok)
        ok, _ = hg.verify_strict_iiif_license({"rights": "https://creativecommons.org/licenses/by/4.0/"}, url)
        self.assertTrue(ok)
        # Reject NC / InC / ND / missing
        ok, reason = hg.verify_strict_iiif_license({"license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}, url)
        self.assertFalse(ok)
        self.assertIn("rejected_license", reason)
        ok, reason = hg.verify_strict_iiif_license({"rights": "http://rightsstatements.org/vocab/InC/1.0/"}, url)
        self.assertFalse(ok)
        ok, _ = hg.verify_strict_iiif_license({}, url)
        self.assertFalse(ok)

    def test_eval_blocklist(self) -> None:
        guard = mfs.build_combined_leakage_guards()
        for bad in (
            "Mozart String Quartet K. 458",
            "Mozart KV 387",
            "Mozart K. 421",
            "Mozart K464",
            "Schubert D. 810 Death and the Maiden",
            "Cornelius Botschaft",
            "Fanny Hensel Lied",
            "Mendelssohn Herbstlied",
            "Claude Debussy Preludes",
        ):
            self.assertTrue(hg.is_eval_blocked(bad, guard), f"Should block: {bad}")
        self.assertFalse(hg.is_eval_blocked("Bach BWV 846 Prelude in C major", guard))
        self.assertFalse(hg.is_eval_blocked("Mozart KV 331 Piano Sonata in A major", guard))

    def test_catalog_query_builder(self) -> None:
        self.assertEqual(hg.catalog_key_to_rism_query("bach", "bwv:846"), "Bach BWV 846")
        self.assertEqual(hg.catalog_key_to_rism_query("mozart", "kv:331"), "Mozart KV 331")
        self.assertEqual(hg.catalog_key_to_rism_query("beethoven", "op:27:2"), "Beethoven op. 27 no. 2")
        self.assertEqual(hg.catalog_key_to_rism_query("schubert", "d:911"), "Schubert D 911")

    def test_select_continuation_canvases_filters_and_prioritizes(self) -> None:
        rows = [
            {"path": "D:/p/c01.jpg", "rism_id": "100", "canvas_idx": 1, "n_staves_est": 8, "target_composer": "mozart"},
            {"path": "D:/p/c02.jpg", "rism_id": "100", "canvas_idx": 2, "n_staves_est": 8, "target_composer": "mozart"},
            {"path": "D:/p/c03.jpg", "rism_id": "100", "canvas_idx": 3, "n_staves_est": 8, "target_composer": "mozart"},
            {"path": "D:/p/c21.jpg", "rism_id": "100", "canvas_idx": 21, "n_staves_est": 8, "target_composer": "mozart"},
            {"path": "D:/p/low_st.jpg", "rism_id": "101", "canvas_idx": 4, "n_staves_est": 1, "target_composer": "bach"},
            {"path": "D:/p/schum.jpg", "rism_id": "102", "canvas_idx": 2, "n_staves_est": 6, "target_composer": "schumann"},
            {"path": "D:/p/bach_hi.jpg", "rism_id": "103", "canvas_idx": 5, "n_staves_est": 12, "target_composer": "bach"},
            # Duplicate path should be deduplicated
            {"path": "D:/p/bach_hi.jpg", "rism_id": "103", "canvas_idx": 5, "n_staves_est": 12, "target_composer": "bach"},
        ]
        sel = hg.select_continuation_canvases(
            rows,
            min_canvas=2,
            max_canvas=20,
            exclude_image_paths={"D:/p/c02.jpg"},
            min_staves_est=2,
        )
        paths = [r["path"] for r in sel]
        # c01 (<2), c02 (excluded), c21 (>20), low_st (<2 staves) must all be filtered out.
        # Ordering: mozart first, then bach, then schumann.
        self.assertEqual(paths, ["D:/p/c03.jpg", "D:/p/bach_hi.jpg", "D:/p/schum.jpg"])

    def test_build_continuation_candidates_chaining_and_blocklist(self) -> None:
        guard = mfs.build_combined_leakage_guards()
        cont_rows = [
            {
                "path": "D:/tmp/ms/slub_100_c03.jpg",
                "rism_id": "100",
                "archive": "slub",
                "canvas_idx": 3,
                "composer": "Bach",
                "title": "Partita BWV 830",
                "target_composer": "bach",
                "target_catalog_key": "bwv:830",
                "manifest_url": "https://iiif.slub-dresden.de/iiif/2/100/manifest.json",
                "license": "PDM 1.0",
            },
            {
                "path": "D:/tmp/ms/slub_100_c05.jpg",
                "rism_id": "100",
                "archive": "slub",
                "canvas_idx": 5,
                "composer": "Bach",
                "title": "Partita BWV 830",
                "target_composer": "bach",
                "target_catalog_key": "bwv:830",
                "manifest_url": "https://iiif.slub-dresden.de/iiif/2/100/manifest.json",
                "license": "PDM 1.0",
            },
            {
                # Eval-blocked work must never appear in continuation candidates
                "path": "D:/tmp/ms/slub_999_c02.jpg",
                "rism_id": "999",
                "archive": "slub",
                "canvas_idx": 2,
                "composer": "Mozart",
                "title": "String Quartet K. 458",
                "target_composer": "mozart",
                "target_catalog_key": "kv:458",
                "manifest_url": "https://iiif.slub-dresden.de/iiif/2/999/manifest.json",
                "license": "PDM 1.0",
            },
        ]
        catalog = {
            "bach|bwv:830": [
                {"corpus": "pdmx", "license": "publicdomain", "mxl_member": "mxl/a/b/QmTest.mxl"},
            ],
            "mozart|kv:458": [
                {"corpus": "openscore_sq", "license": "CC0-1.0", "path": "D:/tmp/sq/mozart_k458.mxl"},
            ],
        }
        pdmx_paths = {"mxl/a/b/QmTest.mxl": Path("D:/tmp/pdmx_mxl/QmTest.mxl")}
        score_str = str(pdmx_paths["mxl/a/b/QmTest.mxl"])
        cands = hg.build_continuation_candidates(
            cont_rows,
            catalog,
            pdmx_paths,
            guard,
            accepted_end_bars={("slub_100", score_str): {2: 29}},
            stave_counter=lambda _p: 2,
            check_files_exist=False,
        )
        self.assertEqual(len(cands), 2)
        # c03 immediately follows accepted c02 (m_end=29) -> locked m_start_candidates [28, 29, 30]
        self.assertEqual(cands[0]["canvas_idx"], 3)
        self.assertEqual(cands[0]["m_start_candidates"], [28, 29, 30])
        self.assertTrue(cands[0]["continuation_canvas"])
        # c05 has no accepted c04 -> falls back to opening [0, 1]
        self.assertEqual(cands[1]["canvas_idx"], 5)
        self.assertEqual(cands[1]["m_start_candidates"], [0, 1])


class TestSuite31HW11ValidSummary(unittest.TestCase):
    @staticmethod
    def _make_row(piece: str, handwritten: bool, clean_f1: float, photo_f1: float) -> dict:
        return {
            "piece": piece,
            "handwritten": handwritten,
            "stratum": "hw" if handwritten else "pr",
            "clean_tok_f1": clean_f1,
            "clean_tok_lcs": clean_f1,
            "clean_tok_ser": 1.0 - clean_f1,
            "clean_note_f1": clean_f1,
            "clean_note_ser": 1.0 - clean_f1,
            "clean_note_hr_ratio": 1.0,
            "clean_proxy_fixes": 2.0,
            "clean_decode_ok": True,
            "clean_tok_per_sec": 50.0,
            "photo_tok_f1": photo_f1,
            "photo_tok_lcs": photo_f1,
            "photo_tok_ser": 1.0 - photo_f1,
            "photo_note_f1": photo_f1,
            "photo_note_ser": 1.0 - photo_f1,
            "photo_note_hr_ratio": 1.0,
            "photo_proxy_fixes": 3.0,
            "photo_decode_ok": True,
            "photo_tok_per_sec": 48.0,
        }

    def test_hw11_valid_and_all42_valid_summary_keys_and_values(self) -> None:
        self.assertEqual(
            eus.BAD_GT_DB3_PIECES,
            frozenset({
                "hw-hensel-morgengruss-d-b",
                "hw-mendelssohn-herbstlied-d-b",
                "hw-hensel-im-herbste-d-b",
            }),
        )
        rows = [
            self._make_row("pr-piece-1", False, 0.90, 0.88),
            self._make_row("pr-piece-2", False, 0.94, 0.92),
            self._make_row("hw-valid-1", True, 0.40, 0.36),
            self._make_row("hw-valid-2", True, 0.50, 0.44),
            self._make_row("hw-hensel-morgengruss-d-b", True, 0.10, 0.08),
            self._make_row("hw-mendelssohn-herbstlied-d-b", True, 0.10, 0.08),
            self._make_row("hw-hensel-im-herbste-d-b", True, 0.10, 0.08),
        ]
        summary = eus.summarize_suite31_rows(rows)

        # All 6 legacy keys + all 6 new first-class keys present
        expected_keys = {
            "printed_clean", "printed_photo",
            "hw_clean", "hw_photo",
            "hw11_valid_clean", "hw11_valid_photo",
            "hw_bad_gt_db3_clean", "hw_bad_gt_db3_photo",
            "all45_clean", "all45_photo",
            "all42_valid_clean", "all42_valid_photo",
        }
        self.assertEqual(set(summary.keys()), expected_keys)

        self.assertEqual(summary["printed_clean"]["n_scored"], 2)
        self.assertAlmostEqual(summary["printed_clean"]["note_f1_mean"], 0.92, places=6)

        # HW14 (all 5 HW rows here): (0.40 + 0.50 + 0.10*3) / 5 = 0.24
        self.assertEqual(summary["hw_clean"]["n_scored"], 5)
        self.assertAlmostEqual(summary["hw_clean"]["note_f1_mean"], 0.24, places=6)

        # HW11_valid (2 valid HW rows here): (0.40 + 0.50) / 2 = 0.45
        self.assertEqual(summary["hw11_valid_clean"]["n_scored"], 2)
        self.assertAlmostEqual(summary["hw11_valid_clean"]["note_f1_mean"], 0.45, places=6)
        self.assertAlmostEqual(summary["hw11_valid_photo"]["note_f1_mean"], 0.40, places=6)

        # Bad-GT D-B 3 slice
        self.assertEqual(summary["hw_bad_gt_db3_clean"]["n_scored"], 3)
        self.assertAlmostEqual(summary["hw_bad_gt_db3_clean"]["note_f1_mean"], 0.10, places=6)
        self.assertAlmostEqual(summary["hw_bad_gt_db3_photo"]["note_f1_mean"], 0.08, places=6)

        # All45 vs All42_valid
        self.assertEqual(summary["all45_clean"]["n_scored"], 7)
        self.assertEqual(summary["all42_valid_clean"]["n_scored"], 4)
        self.assertAlmostEqual(
            summary["all42_valid_clean"]["note_f1_mean"],
            (0.90 + 0.94 + 0.40 + 0.50) / 4.0,
            places=6,
        )

        # Console summary table prints hw11_valid right alongside hw_clean / hw_photo
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eus._print_summary_table(summary, mode_tag="test-mode")
        table = buf.getvalue()
        self.assertIn("hw_clean", table)
        self.assertIn("hw11_valid_clean", table)
        self.assertIn("hw11_valid_photo", table)
        self.assertIn("all42_valid_clean", table)


if __name__ == "__main__":
    unittest.main()
