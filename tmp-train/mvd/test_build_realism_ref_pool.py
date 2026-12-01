"""Unit tests for build_realism_ref_pool.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import build_realism_ref_pool as brp


def test_infer_archive_group_strips_page_suffix() -> None:
    assert brp.infer_archive_group("debussy_archive", Path("12148_btv1b10073993b_f2.png")) == "debussy_archive:12148_btv1b10073993b"
    assert brp.infer_archive_group("rism_pdm_hw", Path("D-B_467301226_c04.jpg")) == "rism_pdm_hw:D-B_467301226"
    assert brp.infer_archive_group("nifc_polish_hw", Path("pl-wumfc--r256_p001.jpg")) == "nifc_polish_hw:pl-wumfc--r256"
    assert brp.infer_archive_group("pdm_openscore_hw", Path("/x/schumann-lieder/page_002.jpg")) == "pdm_openscore_hw:schumann-lieder"


def test_classify_ink_tone_sepia_vs_dark() -> None:
    # Sepia ink (R >> B) on cream paper
    arr_sepia = np.full((128, 128, 3), [235, 224, 198], dtype=np.uint8)
    arr_sepia[30:90, 20:100] = [130, 95, 65]  # R - B = 65 > 18
    tone_s, warmth_s = brp.classify_ink_tone(Image.fromarray(arr_sepia, mode="RGB"))
    assert tone_s == "sepia"
    assert warmth_s > 18.0

    # Neutral dark carbon ink (R ~ B) on light paper
    arr_dark = np.full((128, 128, 3), [230, 228, 220], dtype=np.uint8)
    arr_dark[30:90, 20:100] = [42, 42, 40]  # R - B = 2 <= 18
    tone_d, warmth_d = brp.classify_ink_tone(Image.fromarray(arr_dark, mode="RGB"))
    assert tone_d == "dark_ink"
    assert warmth_d <= 18.0


def test_stratified_select_balances_archives_and_caps_groups() -> None:
    recs = []
    for arch in ("arch_a", "arch_b"):
        for g in range(5):
            for p in range(6):
                recs.append(
                    {
                        "image": f"/{arch}/g{g}_p{p}.jpg",
                        "archive": arch,
                        "group": f"{arch}:g{g}",
                        "orientation": "portrait" if p % 2 == 0 else "landscape",
                        "ink_tone": "sepia" if g % 2 == 0 else "dark_ink",
                        "staff_bucket": str((p % 4) + 1),
                    }
                )
    sel = brp.stratified_select(recs, target_total=20, max_per_archive=15, max_per_group=2, seed=42)
    assert len(sel) == 20
    assert sum(1 for r in sel if r["archive"] == "arch_a") == 10
    assert sum(1 for r in sel if r["archive"] == "arch_b") == 10
    from collections import Counter
    gcounts = Counter(r["group"] for r in sel)
    assert max(gcounts.values()) <= 2
