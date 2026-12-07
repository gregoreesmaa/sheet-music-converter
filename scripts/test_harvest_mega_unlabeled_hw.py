#!/usr/bin/env python3
"""Unit tests for scripts/harvest_mega_unlabeled_hw.py (including 14-field legal provenance)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TMP"] = r"D:\tmp\mega_corpus_200gb\tmp"
os.environ["TEMP"] = r"D:\tmp\mega_corpus_200gb\tmp"
os.makedirs(r"D:\tmp\mega_corpus_200gb\tmp", exist_ok=True)

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_mega_unlabeled_hw as hm  # noqa: E402

REQUIRED_PROVENANCE_FIELDS = (
    "source_repo",
    "source_url",
    "download_url",
    "license_spdx",
    "license_url",
    "rights_statement_raw",
    "attribution_required",
    "attribution_text",
    "commercial_use_allowed",
    "composer",
    "composer_death_year",
    "copyright_basis",
    "fetched_at_utc",
    "sha256",
    "tos_audit_note",
)


def _make_synthetic_music_jpeg(w: int = 1600, h: int = 2100, with_notes: bool = True) -> bytes:
    img = np.full((h, w), 240, dtype=np.uint8)
    for s in range(6):
        y0 = 200 + s * 280
        for l in range(5):
            y = y0 + l * 16
            cv2.line(img, (120, y), (w - 120, y), 30, 2)
        if with_notes:
            for x in range(180, w - 180, 45):
                ny = y0 + ((x * 7 + s * 13) % 64)
                cv2.circle(img, (x, ny), 8, 20, -1)
                cv2.line(img, (x + 7, ny), (x + 7, ny - 45), 20, 2)
    pil = Image.fromarray(img, mode="L").convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class TestMegaHarvester(unittest.TestCase):
    def test_license_allowlist_and_blocklist(self) -> None:
        p1 = hm.parse_commercial_license("https://creativecommons.org/publicdomain/mark/1.0/")
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertEqual(p1["license_spdx"], "PDM-1.0")
        self.assertTrue(p1["commercial_use_allowed"])
        self.assertFalse(p1["attribution_required"])

        p2 = hm.parse_commercial_license("CC0 1.0 Universal")
        self.assertIsNotNone(p2)
        assert p2 is not None
        self.assertEqual(p2["license_spdx"], "CC0-1.0")

        p3 = hm.parse_commercial_license("https://creativecommons.org/licenses/by/4.0/")
        self.assertIsNotNone(p3)
        assert p3 is not None
        self.assertEqual(p3["license_spdx"], "CC-BY-4.0")
        self.assertTrue(p3["attribution_required"])

        p4 = hm.parse_commercial_license("https://rightsstatements.org/vocab/NoC-US/1.0/")
        self.assertIsNotNone(p4)
        assert p4 is not None
        self.assertEqual(p4["license_spdx"], "NoC-US")

        # Rejections
        self.assertIsNone(hm.parse_commercial_license("CC-BY-NC-4.0"))
        self.assertIsNone(hm.parse_commercial_license("CC-BY-SA-4.0"))
        self.assertIsNone(hm.parse_commercial_license("https://gallica.bnf.fr/publicdomain"))
        self.assertIsNone(hm.parse_commercial_license("In Copyright - Non-Commercial Use Permitted"))
        self.assertIsNone(hm.parse_commercial_license("All Rights Reserved"))
        self.assertIsNone(hm.parse_commercial_license(""))

    def test_url_allowlist(self) -> None:
        self.assertTrue(hm.is_allowed_url("https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb12345678/manifest"))
        self.assertTrue(hm.is_allowed_url("https://iiif.slub-dresden.de/iiif/2/12345/manifest.json"))
        self.assertTrue(hm.is_allowed_url("https://polona2.pl/api/entities/abc123"))
        self.assertTrue(hm.is_allowed_url("https://iiif.archive.org/iiif/item1/manifest.json"))
        self.assertFalse(hm.is_allowed_url("https://gallica.bnf.fr/iiif/ark:/12148/btv1b123/manifest.json"))
        self.assertFalse(hm.is_allowed_url("https://example.com/cvc-muscima/p1.jpg"))

    def test_composer_death_gate(self) -> None:
        ok, dy = hm.check_composer_death_gate("Mahler, Gustav (1860-1911)", "PDM-1.0")
        self.assertTrue(ok)
        self.assertEqual(dy, 1911)

        ok, dy = hm.check_composer_death_gate("Bartok, Bela", "PDM-1.0")
        self.assertTrue(ok)
        self.assertEqual(dy, 1945)

        ok, _ = hm.check_composer_death_gate("Stravinsky, Igor (1882-1971)", "PDM-1.0")
        self.assertFalse(ok)

        ok, _ = hm.check_composer_death_gate("Copland, Aaron", "PDM-1.0")
        self.assertFalse(ok)

        ok, _ = hm.check_composer_death_gate("Contemporary Composer (1985- )", "CC-BY-4.0")
        self.assertTrue(ok)

        # Round-2 fail-closed checks
        self.assertFalse(hm.check_composer_death_gate("", "PDM-1.0")[0])
        self.assertFalse(hm.check_composer_death_gate("Unknown Composer", "PDM-1.0")[0])
        self.assertTrue(hm.check_composer_death_gate("Anonymous", "PDM-1.0")[0])
        self.assertFalse(hm.check_composer_death_gate("Anonymous", "PDM-1.0", year=1965)[0])
        self.assertTrue(hm.check_composer_death_gate("Anonymous", "CC-BY-4.0", year=1965)[0])
        self.assertFalse(hm.check_composer_death_gate("Composer, Early20c (1905-)", "PDM-1.0")[0])
        self.assertFalse(hm.check_composer_death_gate("Ira Gershwin", "PDM-1.0")[0])
        self.assertFalse(hm.check_composer_death_gate("Gershwin, Ira", "PDM-1.0")[0])
        ok_gg, dy_gg = hm.check_composer_death_gate("George Gershwin", "PDM-1.0")
        self.assertTrue(ok_gg)
        self.assertEqual(dy_gg, 1937)

    def test_era_classification(self) -> None:
        self.assertEqual(hm.classify_era(1785, 1791, "Mozart"), "<=18c")
        self.assertEqual(hm.classify_era(1842, 1849, "Chopin"), "19c")
        self.assertEqual(hm.classify_era(1914, 1945, "Bartok"), "20c_21c")
        self.assertEqual(hm.classify_era(None, None, "Beethoven"), "19c")
        self.assertEqual(hm.classify_era(None, None, "Johann Sebastian Bach"), "<=18c")
        self.assertEqual(hm.classify_era(None, None, "Ravel"), "20c_21c")
        self.assertEqual(hm.classify_era(None, None, "Unknown Anonymous"), "unknown")

    def test_eval_blocklist(self) -> None:
        slugs, _, _ = hm.load_eval_blocklist()
        self.assertTrue(hm.is_eval_excluded("String Quartet K.458", "Mozart", "rism:1", slugs)[0])
        self.assertTrue(hm.is_eval_excluded("Quartet Op. 135", "Beethoven", "rism:2", slugs)[0])
        self.assertTrue(hm.is_eval_excluded("Death and the Maiden D810", "Schubert", "rism:3", slugs)[0])
        self.assertTrue(hm.is_eval_excluded("Lindaraja", "Debussy", "rism:4", slugs)[0])
        self.assertFalse(hm.is_eval_excluded("Eine kleine Nachtmusik K.525", "Mozart", "rism:5", slugs)[0])

    def test_visual_gate_and_sizing(self) -> None:
        raw = _make_synthetic_music_jpeg(1600, 2100, with_notes=True)
        ok, reason, meta = hm.process_and_gate_image(raw, max_dim=2000, jpeg_quality=90)
        self.assertTrue(ok, reason)
        assert meta is not None
        self.assertEqual(max(meta["width"], meta["height"]), 2000)
        self.assertGreaterEqual(meta["n_staves"], 2)

        blank_staff = _make_synthetic_music_jpeg(1600, 2100, with_notes=False)
        ok2, reason2, _ = hm.process_and_gate_image(blank_staff)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "blank_ruled_paper")

        small = _make_synthetic_music_jpeg(600, 800, with_notes=True)
        ok3, reason3, _ = hm.process_and_gate_image(small)
        self.assertFalse(ok3)
        self.assertEqual(reason3, "too_low_res")

    def test_sink_14_field_provenance_and_attribution_md(self) -> None:
        with tempfile.TemporaryDirectory(dir=r"D:\tmp\mega_corpus_200gb\tmp") as td:
            out_dir = Path(td) / "unlabeled_hw"
            sink = hm.MegaHarvestSink(
                out_dir,
                max_gb=1.0,
                min_free_gb=1.0,
                max_pages=100,
                eval_slugs=set(),
                eval_sha=set(),
                eval_dhash_ints=[],
            )
            raw = _make_synthetic_music_jpeg(1600, 2100, with_notes=True)
            lic_info = hm.parse_commercial_license("https://creativecommons.org/publicdomain/mark/1.0/")
            assert lic_info is not None
            ok, reason = sink.try_save_page(
                raw_bytes=raw,
                source="rism_bsb",
                work_id="bsb00001234",
                page_idx=1,
                composer="Mahler, Gustav (1860-1911)",
                death_year=1911,
                era="20c_21c",
                lic_info=lic_info,
                source_url="https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00001234/manifest",
                download_url="https://api.digitale-sammlungen.de/iiif/image/v2/bsb00001234_00001/full/2000,/0/default.jpg",
                attribution_text="Bayerische Staatsbibliothek",
                title="Symphony No. 5",
                year=1902,
            )
            self.assertTrue(ok, reason)
            sink.close()

            rows = [json.loads(line) for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            for field in REQUIRED_PROVENANCE_FIELDS:
                self.assertIn(field, row, f"Missing mandatory provenance field: {field}")
            self.assertTrue(row["commercial_use_allowed"])
            self.assertEqual(row["license_spdx"], "PDM-1.0")
            self.assertEqual(row["composer_death_year"], 1911)
            self.assertTrue((out_dir / "ATTRIBUTION.md").is_file())
            attr_md = (out_dir / "ATTRIBUTION.md").read_text(encoding="utf-8")
            self.assertIn("PDM-1.0", attr_md)
            self.assertIn("Bavarian State Library", attr_md)
            self.assertTrue((out_dir / "variance_report.json").is_file())
            vr = json.loads((out_dir / "variance_report.json").read_text(encoding="utf-8"))
            for key in ("era", "orientation", "staff_complexity", "concentration_caps", "regional_script_diversity", "resolution_aspect_buckets", "gates"):
                self.assertIn(key, vr)

    def test_sink_live_era_and_archive_quotas(self) -> None:
        with tempfile.TemporaryDirectory(dir=r"D:\tmp\mega_corpus_200gb\tmp") as td:
            out_dir = Path(td) / "unlabeled_hw"
            sink = hm.MegaHarvestSink(
                out_dir,
                max_gb=1.0,
                min_free_gb=1.0,
                max_pages=100,
                eval_slugs=set(),
                eval_sha=set(),
                eval_dhash_ints=[],
            )
            sink.by_era["20c_21c"] = 50
            sink.by_era["19c"] = 25
            sink.by_era["<=18c"] = 47
            self.assertFalse(sink.can_accept_era("<=18c"))
            self.assertTrue(sink.can_accept_era("20c_21c"))
            self.assertTrue(sink.can_accept_era("19c"))
            # Per-archive 35% cap
            sink.saved_pages = 400
            sink.by_source["rism_bsb"] = 140  # 35.0% -> capped!
            sink.by_source["polona_pl"] = 40  # 10.0% -> open!
            self.assertTrue(sink.archive_capped("rism_bsb"))
            self.assertFalse(sink.archive_capped("polona_pl"))
            sink.close()

    def test_load_dynamic_target_composers_schema(self) -> None:
        with tempfile.TemporaryDirectory(dir=r"D:\tmp\mega_corpus_200gb\tmp") as td:
            p = Path(td) / "target_composers_works.json"
            p.write_text(
                json.dumps({
                    "composers": [
                        {"composer_display": "Anonim", "era": "19c", "death_year": None},
                        {"composer_display": "Chopin, Fryderyk", "era": "19c", "death_year": 1849},
                        {"composer_display": "Bartok, Bela", "era": "20c_21c", "death_year": 1945},
                    ]
                }),
                encoding="utf-8",
            )
            res = hm.load_dynamic_target_composers(p)
            self.assertEqual(len(res), 2)
            self.assertEqual(res[0][0], "Chopin, Fryderyk")
            self.assertEqual(res[1][0], "Bartok, Bela")


if __name__ == "__main__":
    unittest.main()
