"""CPU unit tests for tmp-train/mvd/ocr_bridge.py (model-agnostic OCR/HTR bridge)."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import ocr_bridge as ob  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockOCRBackend:
    """Deterministic mock OCRBackend returning scripted (text, conf) responses."""

    def __init__(self, responses: Sequence[Tuple[str, float]], name: str = "mock_ocr") -> None:
        self._responses = list(responses)
        self.name = name
        self.calls: int = 0

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        return [self.recognize_crop(c) for c in crops_rgb]


class FailingOCRBackend:
    """Mock Tier-2 backend that simulates unavailable weights / offline error."""

    name = "failing_tier2"

    def __init__(self) -> None:
        self.calls = 0

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        self.calls += 1
        raise RuntimeError("weights not downloaded")

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        return [self.recognize_crop(c) for c in crops_rgb]


def _load_font(size: int = 36) -> ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_text_crop(text: str, font_size: int = 36, pad: int = 18, bg=(255, 255, 255), fg=(15, 15, 15)) -> np.ndarray:
    font = _load_font(font_size)
    scratch = Image.new("RGB", (1200, 160), bg)
    draw = ImageDraw.Draw(scratch)
    bbox = draw.textbbox((0, 0), text, font=font)
    w = max(48, (bbox[2] - bbox[0]) + 2 * pad)
    h = max(40, (bbox[3] - bbox[1]) + 2 * pad)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), text, fill=fg, font=font)
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Factory & Protocol Tests
# ---------------------------------------------------------------------------


def test_build_ocr_backend_factory():
    assert ob.build_ocr_backend("none") is None
    assert ob.build_ocr_backend("") is None
    assert ob.build_ocr_backend(None) is None

    r = ob.build_ocr_backend("rapidocr")
    assert isinstance(r, ob.RapidOCRBackend)
    assert isinstance(r, ob.OCRBackend)

    t = ob.build_ocr_backend("trocr")
    assert isinstance(t, ob.TrOCRHTRBackend)
    assert isinstance(t, ob.OCRBackend)
    # Must be strictly lazy-loaded (zero models downloaded/loaded at init)
    assert len(ob._TROCR_MODELS) == 0

    h = ob.build_ocr_backend("hybrid", enable_tier2=True, escalate_thresh=0.72)
    assert isinstance(h, ob.HybridOCRBackend)
    assert isinstance(h, ob.OCRBackend)
    assert h.escalate_thresh == pytest.approx(0.72)

    with pytest.raises(ValueError):
        ob.build_ocr_backend("nonexistent_engine")


def test_is_dummy_bbox_guards():
    # Known fallback corner boxes & degenerate boxes -> True
    assert ob.is_dummy_bbox(None) is True
    assert ob.is_dummy_bbox([0.0, 0.0, 0.05, 0.05]) is True
    assert ob.is_dummy_bbox([0.0, 0.0, 0.1, 0.05]) is True
    assert ob.is_dummy_bbox([0.0, 0.0, 1.0, 0.05]) is True
    assert ob.is_dummy_bbox([0.2, 0.2, 0.2, 0.3]) is True
    assert ob.is_dummy_bbox([0.5, 0.5, 0.4, 0.6]) is True
    assert ob.is_dummy_bbox([float("nan"), 0.1, 0.5, 0.2]) is True

    # Real text regions -> False
    assert ob.is_dummy_bbox([0.15, 0.02, 0.65, 0.07]) is False
    assert ob.is_dummy_bbox([0.04, 0.12, 0.25, 0.18]) is False
    assert ob.is_dummy_bbox([0.05, 0.40, 0.92, 0.48]) is False


# ---------------------------------------------------------------------------
# Deterministic Mock Tests for refine_bekern_with_ocr
# ---------------------------------------------------------------------------


def test_refine_non_lyric_spans_preserves_tags_and_anchors():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<part_name>", "Violin", "I", "</text_span>",
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Alegro", "</text_span>",
        "<reh>", "@0", "B", "</text_span>",
        "<dir>", "@4", "dolc", "</text_span>",
        "<harm>", "@4", "txt_Cmaj", "</text_span>",
        "4c", "bar",
    ]
    regions = [
        {"span_idx": 0, "cls": "part_label", "bbox": [0.02, 0.10, 0.18, 0.18]},
        {"span_idx": 1, "cls": "tempo_prose", "bbox": [0.10, 0.08, 0.45, 0.15]},
        {"span_idx": 2, "cls": "section_header", "bbox": [0.08, 0.04, 0.14, 0.10]},
        {"span_idx": 3, "cls": "verbal_directive_comment", "bbox": [0.30, 0.30, 0.55, 0.38]},
        {"span_idx": 4, "cls": "chord_symbol", "bbox": [0.30, 0.15, 0.45, 0.22]},
    ]
    backend = MockOCRBackend(
        [
            ("Violine I", 0.96),
            ("Allegro ma non troppo", 0.94),
            ("A", 0.99),
            ("Très expressif", 0.91),
            ("Cmaj7", 0.95),
        ]
    )

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)

    assert refined == [
        "<part_name>", "Violine", "I", "</text_span>",
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Allegro", "ma", "non", "troppo", "</text_span>",
        "<reh>", "@0", "A", "</text_span>",
        "<dir>", "@4", "Très", "expressif", "</text_span>",
        "<harm>", "@4", "txt_Cmaj7", "</text_span>",
        "4c", "bar",
    ]
    assert stats["ocr_regions_cropped"] == 5
    assert stats["ocr_spans_replaced"] == 5
    assert stats["ocr_spans_kept_omr"] == 0
    assert stats["ocr_dummy_bbox_skipped"] == 0
    assert stats["backend_name"] == "mock_ocr"
    assert stats["ocr_ms"] >= 0.0


def test_refine_sys_lyr_preserves_anchors_verses_and_affixes():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2", "4c", "4d", "4e", "4f",
        "<sys_lyr>", "v=1", "@0", "Blum", "lyr-beg", "@1", "len", "lyr-end", "@2", "lyr-ext", "@3", "bluht", "</text_span>",
        "<sys>", "clef-G2", "4g", "4a",
        "<sys_lyr:2>", "@0", "Hel", "lyr-beg", "@1", "lo", "lyr-end", "</text_span>",
    ]
    regions = [
        {
            "cls": "lyric_block",
            "bbox": [0.10, 0.40, 0.85, 0.50],
            "musical_anchor": {"system_index": 1, "verse": 1},
        },
        {
            "cls": "lyric_block",
            "bbox": [0.10, 0.75, 0.85, 0.85],
            "musical_anchor": {"system_index": 2, "verse": 2},
        },
    ]
    # First OCR has explicit hyphen; second OCR omits hyphen (tests word-group split alignment)
    backend = MockOCRBackend(
        [
            ("Blüm-lein blüht", 0.97),
            ("Hallo", 0.92),
        ]
    )

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)

    assert refined == [
        "<sys>", "clef-G2", "4c", "4d", "4e", "4f",
        "<sys_lyr>", "v=1", "@0", "Blüm", "lyr-beg", "@1", "lein", "lyr-end", "@2", "lyr-ext", "@3", "blüht", "</text_span>",
        "<sys>", "clef-G2", "4g", "4a",
        "<sys_lyr:2>", "@0", "Hal", "lyr-beg", "@1", "lo", "lyr-end", "</text_span>",
    ]
    assert stats["ocr_spans_replaced"] == 2
    assert stats["ocr_spans_kept_omr"] == 0


def test_refine_sys_lyr_keeps_omr_when_syllable_alignment_unsafe():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2",
        "<sys_lyr>", "v=1", "@0", "Ein", "@1", "zwei", "@2", "drei", "</text_span>",
    ]
    regions = [{"span_idx": 0, "cls": "lyric_block", "bbox": [0.10, 0.40, 0.85, 0.50]}]
    # Only 2 unrelated words for 3 non-hyphenated slots -> MUST keep OMR intact!
    backend = MockOCRBackend([("Eins zwei", 0.98)])

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert refined == tokens
    assert stats["ocr_regions_cropped"] == 1
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_kept_omr"] == 1


def test_dummy_bbox_skip_and_low_conf_fallback():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<tempo>", "@0", "Andante", "</text_span>",
        "<dir>", "@1", "espressivo", "</text_span>",
        "<reh>", "@2", "C", "</text_span>",
    ]
    regions = [
        # Dummy corner box [0, 0, 0.05, 0.05] -> must skip without cropping
        {"span_idx": 0, "cls": "tempo_prose", "bbox": [0.0, 0.0, 0.05, 0.05]},
        # Dummy corner box [0, 0, 0.1, 0.05] -> must skip without cropping
        {"span_idx": 1, "cls": "verbal_directive_comment", "bbox": [0.0, 0.0, 0.1, 0.05]},
        # Real box, but low confidence from backend -> must keep OMR draft
        {"span_idx": 2, "cls": "section_header", "bbox": [0.20, 0.20, 0.35, 0.30]},
    ]
    backend = MockOCRBackend([("GARBAGE", 0.40)])

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert refined == tokens
    assert backend.calls == 1  # only span 2 was cropped
    assert stats["ocr_dummy_bbox_skipped"] == 2
    assert stats["ocr_regions_cropped"] == 1
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_kept_omr"] == 3


# ---------------------------------------------------------------------------
# HybridOCRBackend 2-Tier Router Tests
# ---------------------------------------------------------------------------


def test_hybrid_router_tier1_only_escalation_and_graceful_fallback():
    crop = np.full((48, 120, 3), 255, dtype=np.uint8)

    # 1. High-conf Tier-1 on printed page -> Tier-2 never called
    t1 = MockOCRBackend([("Allegro", 0.95)], name="t1")
    t2 = MockOCRBackend([("ShouldNotRun", 0.99)], name="t2")
    hybrid = ob.HybridOCRBackend(tier1=t1, tier2=t2, escalate_thresh=0.70)
    txt, conf = hybrid.recognize_crop(crop, is_handwritten=False)
    assert txt == "Allegro" and conf == pytest.approx(0.95)
    assert t2.calls == 0

    # 2. Low-conf Tier-1 -> escalates to Tier-2 and prefers higher-conf Tier-2 result
    t1_low = MockOCRBackend([("Al1egr0", 0.52)], name="t1")
    t2_good = MockOCRBackend([("Allegro", 0.91)], name="t2")
    hybrid2 = ob.HybridOCRBackend(tier1=t1_low, tier2=t2_good, escalate_thresh=0.70)
    txt2, conf2 = hybrid2.recognize_crop(crop, is_handwritten=False)
    assert txt2 == "Allegro" and conf2 == pytest.approx(0.91)
    assert t2_good.calls == 1
    assert hybrid2.tier2_escalations == 1

    # 3. Handwritten flag forces Tier-2 escalation; if Tier-2 fails, gracefully falls back to Tier-1
    t1_hw = MockOCRBackend([("Blümlein", 0.88)], name="t1")
    t2_fail = FailingOCRBackend()
    hybrid3 = ob.HybridOCRBackend(tier1=t1_hw, tier2=t2_fail, escalate_thresh=0.70)
    txt3, conf3 = hybrid3.recognize_crop(crop, is_handwritten=True)
    assert txt3 == "Blümlein" and conf3 == pytest.approx(0.88)
    assert t2_fail.calls == 1
    assert hybrid3.tier2_fallbacks == 1


# ---------------------------------------------------------------------------
# Real RapidOCRBackend CPU Tests (Printed + Degraded + UTF-8 Diacritics)
# ---------------------------------------------------------------------------


def test_rapidocr_backend_printed_diacritics_degraded_and_blank():
    backend = ob.RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", use_det=False)

    # 1. Clean printed + UTF-8 diacritics (ä ö ü ß é è)
    cases = [
        "Allegro ma non troppo",
        "Blümlein",
        "Très expressif",
        "Modéré",
        "Mädchen",
        "Österreich",
        "Größe",
        "Cmaj7",
        "A",
    ]
    crops = [_render_text_crop(s) for s in cases]
    results = backend.recognize_batch(crops)
    assert len(results) == len(cases)
    for expected, (pred, conf) in zip(cases, results):
        assert pred == expected, f"Expected {expected!r}, got {pred!r} (conf={conf:.3f})"
        assert 0.80 <= conf <= 1.0

    # 2. Degraded crop (blur + Gaussian noise + JPEG q=60)
    clean = _render_text_crop("Très expressif", font_size=38, pad=24, bg=(242, 236, 224), fg=(40, 36, 32))
    deg_img = Image.fromarray(clean).filter(ImageFilter.GaussianBlur(radius=0.7))
    rng = np.random.default_rng(123)
    deg_arr = np.clip(np.asarray(deg_img, dtype=np.int16) + rng.integers(-10, 11, size=clean.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(deg_arr).save(buf, format="JPEG", quality=60)
    buf.seek(0)
    deg_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    deg_txt, deg_conf = backend.recognize_crop(deg_rgb)
    assert "Très" in deg_txt and "express" in deg_txt
    assert deg_conf >= 0.75

    # 3. Blank crop -> empty text, 0.0 conf
    blank = np.full((48, 120, 3), 255, dtype=np.uint8)
    b_txt, b_conf = backend.recognize_crop(blank)
    assert b_txt == ""
    assert b_conf == 0.0


def test_end_to_end_refine_bekern_with_real_rapidocr():
    # Compose a synthetic page with a printed tempo marking in a known bbox
    page = np.full((300, 600, 3), 255, dtype=np.uint8)
    crop = _render_text_crop("Blümlein", font_size=36, pad=16)
    ch, cw = crop.shape[:2]
    y0, x0 = 40, 80
    page[y0 : y0 + ch, x0 : x0 + cw] = crop
    bbox = [x0 / 600.0, y0 / 300.0, (x0 + cw) / 600.0, (y0 + ch) / 300.0]

    tokens = ["<sys>", "clef-G2", "<dir>", "@0", "Blumlen", "</text_span>", "4c"]
    regions = [{"span_idx": 0, "cls": "verbal_directive_comment", "bbox": bbox, "orientation_deg": 0}]
    backend = ob.build_ocr_backend("rapidocr")
    assert backend is not None

    refined, stats = ob.refine_bekern_with_ocr(tokens, page, regions, backend, conf_thresh=0.70)
    assert refined == ["<sys>", "clef-G2", "<dir>", "@0", "Blümlein", "</text_span>", "4c"]
    assert stats["ocr_regions_cropped"] == 1
    assert stats["ocr_spans_replaced"] == 1
    assert stats["ocr_dummy_bbox_skipped"] == 0
