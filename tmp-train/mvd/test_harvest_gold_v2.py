#!/usr/bin/env python3
"""Unit tests for harvest_gold_v2.py (CPU-only, offline)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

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


if __name__ == "__main__":
    unittest.main()
