"""Unit and integration tests for tmp-train/mvd/audit_20c21c_corpus.py (CPU-only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_20c21c_corpus as auditor


def _make_pattern_image(path: Path, seed: int, size: tuple[int, int] = (240, 180)) -> None:
    rng = np.random.default_rng(seed)
    w, h = size
    # Smooth low-frequency pattern so dHash is distinctive per seed and stable across JPEG re-encode
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    img = np.full((h, w, 3), 235.0, dtype=np.float32)
    for _ in range(8):
        cx = float(rng.uniform(0.1, 0.9))
        cy = float(rng.uniform(0.1, 0.9))
        rad = float(rng.uniform(0.06, 0.22))
        val = float(rng.uniform(20.0, 160.0))
        mask = ((x - cx) ** 2 + (y - cy) ** 2) < rad**2
        img[mask] = val
    arr = np.clip(img, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def test_commercial_provenance_gate() -> None:
    assert auditor.check_commercial_provenance({"license": "PDM 1.0", "source": "slub"}) == (True, None)
    assert auditor.check_commercial_provenance({"license": "CC0 1.0", "source": "loc"}) == (True, None)
    assert auditor.check_commercial_provenance({"license": "CC-BY 4.0", "source": "polona"}) == (True, None)

    for bad_rec, expected_tag in [
        ({"license": "CC-BY-NC 4.0"}, "cc_by_nc"),
        ({"license": "CC-BY-NC-SA 3.0"}, "cc_by_nc"),
        ({"license": "CC-BY-ND 4.0"}, "no_derivatives"),
        ({"rights": "http://rightsstatements.org/vocab/InC/1.0/"}, "in_copyright"),
        ({"url": "https://gallica.bnf.fr/ark:/12148/btv1b12345"}, "gallica_bnf"),
        ({"source": "CVC-MUSCIMA"}, "cvc_muscima"),
        ({"rights": "All Rights Reserved"}, "all_rights_reserved"),
    ]:
        ok, reason = auditor.check_commercial_provenance(bad_rec)
        assert not ok, f"Expected rejection for {bad_rec}"
        assert reason == expected_tag


def test_audit_dedup_eval_overlap_and_license_gate(tmp_path: Path) -> None:
    corpus_root = tmp_path / "hw-corpus-20c21c"
    corpus_50k = tmp_path / "hw-corpus-50k"
    eval_dir = tmp_path / "eval_suite"

    # Build eval reference with 1 real image
    eval_img = eval_dir / "eval_page_01.png"
    _make_pattern_image(eval_img, seed=101)
    eval_manifest = eval_dir / "suite_manifest.json"
    eval_manifest.write_text(
        json.dumps([{"piece_id": "eval_piece_alpha", "image": str(eval_img)}]),
        encoding="utf-8",
    )

    # Build 50k corpus reference with 1 image + manifest
    c50_img = corpus_50k / "slub" / "p50k_01.png"
    _make_pattern_image(c50_img, seed=202)
    c50_manifest = corpus_50k / "slub" / "manifest.jsonl"
    c50_manifest.write_text(json.dumps({"image_path": str(c50_img)}) + "\n", encoding="utf-8")

    # Populate all 4 subdirs of hw-corpus-20c21c
    # 1. early20c_modernist: 1 clean unique + 1 CC-BY-NC violation + 1 Gallica violation
    d1 = corpus_root / "early20c_modernist"
    p_ok1 = d1 / "sibelius_pd_01.png"
    p_nc = d1 / "bad_nc.png"
    p_gal = d1 / "bad_gallica.png"
    _make_pattern_image(p_ok1, seed=301)
    _make_pattern_image(p_nc, seed=302)
    _make_pattern_image(p_gal, seed=303)
    (d1 / "manifest.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"image_path": str(p_ok1), "license": "PDM 1.0", "composer": "Sibelius"}),
                json.dumps({"image_path": str(p_nc), "license": "CC-BY-NC 4.0", "composer": "Bad"}),
                json.dumps({"image_path": str(p_gal), "license": "PDM 1.0", "url": "https://gallica.bnf.fr/ark:/1"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. folk_choral_jazz: 1 clean unique + 1 exact duplicate of p_ok1 + 1 near-duplicate JPEG of c50_img
    d2 = corpus_root / "folk_choral_jazz"
    p_ok2 = d2 / "folk_pd_01.png"
    p_dup_int = d2 / "dup_of_ok1.png"
    p_dup_50k = d2 / "dup_of_50k.jpg"
    _make_pattern_image(p_ok2, seed=401)
    p_dup_int.write_bytes(p_ok1.read_bytes())
    Image.open(c50_img).save(p_dup_50k, format="JPEG", quality=85)
    (d2 / "manifest.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"image_path": str(p_ok2), "license": "CC0 1.0", "source": "loc"}),
                json.dumps({"image_path": str(p_dup_int), "license": "CC0 1.0"}),
                json.dumps({"image_path": str(p_dup_50k), "license": "CC0 1.0"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. contemporary_21c: 1 clean unique + 1 eval overlap (exact copy of eval_img) + 1 hw-mozart-k458 stem
    d3 = corpus_root / "contemporary_21c"
    p_ok3 = d3 / "contemp_ccby_01.png"
    p_eval_dup = d3 / "leaked_eval.png"
    p_k458 = d3 / "hw-mozart-k458_p01.png"
    _make_pattern_image(p_ok3, seed=501)
    p_eval_dup.write_bytes(eval_img.read_bytes())
    _make_pattern_image(p_k458, seed=502)
    (d3 / "manifest.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"image_path": str(p_ok3), "license": "CC-BY 4.0", "source": "imslp_ccby"}),
                json.dumps({"image_path": str(p_eval_dup), "license": "CC-BY 4.0"}),
                json.dumps({"image_path": str(p_k458), "license": "PDM 1.0"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 4. stage_salon_pedagogy: 1 clean unique standalone PNG with sidecar JSON
    d4 = corpus_root / "stage_salon_pedagogy"
    p_ok4 = d4 / "salon_01.png"
    _make_pattern_image(p_ok4, seed=601)
    p_ok4.with_suffix(".json").write_text(
        json.dumps({"license": "PDM 1.0", "source": "polona"}),
        encoding="utf-8",
    )

    summary = auditor.audit_20c21c_corpus(
        corpus_root=corpus_root,
        corpus_50k_root=corpus_50k,
        eval_manifests=[eval_manifest],
    )

    assert summary["verified_unique"] == 4
    assert summary["strict_license_violations"] == 2
    assert summary["strict_license_violations_zero"] is False
    assert summary["eval_overlaps"] == 2
    assert summary["eval_overlaps_zero"] is False
    assert summary["drop_counts"].get("dup_internal_sha256") == 1
    assert summary["drop_counts"].get("dup_50k_dhash") == 1

    index_path = corpus_root / "verified_20c21c_index.jsonl"
    assert index_path.is_file()
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    assert {r["subdir"] for r in rows} == set(auditor.CORPUS_SUBDIRS)


def test_gen_modern_synth_and_clean_audit(tmp_path: Path) -> None:
    corpus_root = tmp_path / "hw-corpus-20c21c"
    synth_dir = corpus_root / "modern_synth_20c21c"

    rep = auditor.generate_modern_synth_pack(
        n_pages=5,
        out_dir=synth_dir,
        score_dir=auditor.DEFAULT_SCORE_DIR,
        seed=900,
        page_w=900,
        page_h=1200,
    )
    assert rep["generated"] == 5
    assert len(rep["preset_counts"]) == 5

    summary = auditor.audit_20c21c_corpus(
        corpus_root=corpus_root,
        corpus_50k_root=tmp_path / "empty_50k",
        eval_manifests=[],
    )
    assert summary["verified_unique"] == 5
    assert summary["verified_synthetic"] == 5
    assert summary["strict_license_violations_zero"] is True
    assert summary["eval_overlaps_zero"] is True
