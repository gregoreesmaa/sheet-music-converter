import json
from pathlib import Path
import sys

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import match_archives_pd_gold as mapg


def test_extract_composer_and_catalog_keys():
    assert mapg.extract_composer("Chopin, Fryderyk (1810-1849)") == "chopin"
    assert mapg.extract_composer("Händel, Georg Friedrich") == "handel"
    assert mapg.extract_composer("Bach, Johann Sebastian") == "bach"
    assert mapg.extract_composer("Unknown Anon") == ""

    assert mapg.extract_catalog_keys("Prélude : Op. 28 N. 24 D-moll") == {"op:28", "op:28:24"}
    assert mapg.extract_catalog_keys("Valse pour le pianoforte : oeuv. 42") == {"op:42"}
    assert mapg.extract_catalog_keys("[Fantasie und Fuge c-Moll BWV 906]") == {"bwv:906"}
    assert mapg.extract_catalog_keys("Sonata KV 331 in A major") == {"kv:331"}
    assert mapg.extract_catalog_keys("String Quartet Hob. III:77") == {"hob:iii:77"}


def test_build_candidates_synthetic(tmp_path, monkeypatch):
    # Create fake image and fake digital score
    img = tmp_path / "polona_TEST_c0003.jpg"
    img.write_bytes(b"fake")
    dig_dir = tmp_path / "nifc"
    dig_dir.mkdir()
    krn = dig_dir / "066-1-Sam.krn"
    krn.write_text("**kern\n*-\n", encoding="utf-8")

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "work_id": "polona_TEST",
                "archive": "polona_pl",
                "composer": "Chopin, Fryderyk",
                "title": "Fantaisie-Impromptu : Op. 66",
                "path": str(img),
                "canvas_idx": 3,
                "n_staves": 4,
                "n_bars": 20,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        mapg,
        "index_local_digital_scores",
        lambda: {
            ("chopin", "op:66"): [
                {
                    "source": "nifc_chopin",
                    "work_id": "nifc_chopin:066-1-Sam",
                    "path": str(krn),
                    "composer": "chopin",
                    "title": "066-1-Sam",
                    "cats": ["op:66"],
                }
            ]
        },
    )

    cands, stats = mapg.build_candidates(archives_manifest=manifest)
    assert stats["matched_works"] == 1
    assert stats["skipped_eval_overlap"] == 0
    assert len(cands) == 1
    assert cands[0]["work_id"] == "nifc_chopin:066-1-Sam"
    assert cands[0]["image_path"] == str(img)
