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

    p = ob.build_ocr_backend("paddleocr_vl")
    assert isinstance(p, ob.PaddleOCRVLBackend)
    assert isinstance(p, ob.OCRBackend)
    assert p.model_id == "PaddlePaddle/PaddleOCR-VL"
    assert len(ob._PADDLEOCR_VL_MODELS) == 0

    h = ob.build_ocr_backend("hybrid", enable_tier2=True, escalate_thresh=0.72)
    assert isinstance(h, ob.HybridOCRBackend)
    assert isinstance(h, ob.OCRBackend)
    assert h.escalate_thresh == pytest.approx(0.72)
    assert isinstance(h.tier2, ob.TrOCRHTRBackend)
    assert h.name == "hybrid:rapidocr+trocr"

    h_vl = ob.build_ocr_backend("hybrid", enable_tier2=True, tier2_backend="paddleocr_vl")
    assert isinstance(h_vl, ob.HybridOCRBackend)
    assert isinstance(h_vl.tier2, ob.PaddleOCRVLBackend)
    assert h_vl.name == "hybrid:rapidocr+paddleocr_vl"
    assert len(ob._PADDLEOCR_VL_MODELS) == 0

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
        "<sys_lyr:2>", "@0", "Ha", "lyr-beg", "@1", "llo", "lyr-end", "</text_span>",
    ]
    assert stats["ocr_spans_replaced"] == 2
    assert stats["ocr_spans_kept_omr"] == 0


def test_refine_sys_lyr_omits_lyric_words_when_syllable_alignment_unsafe():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2",
        "<sys_lyr>", "v=1", "@0", "Ein", "@1", "zwei", "@2", "drei", "</text_span>",
    ]
    regions = [{"span_idx": 0, "cls": "lyric_block", "bbox": [0.10, 0.40, 0.85, 0.50]}]
    # Only 2 unrelated words for 3 non-hyphenated slots -> Always-OCR omits OMR lyric words!
    backend = MockOCRBackend([("Eins zwei", 0.98)])

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert refined == [
        "<sys>", "clef-G2",
        "<sys_lyr>", "v=1", "@0", "@1", "@2", "</text_span>",
    ]
    assert stats["ocr_regions_cropped"] == 1
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_kept_omr"] == 0
    assert stats["ocr_lyric_spans_omitted"] == 1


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
    # Paint dark ink strokes so _has_ink(crop) is True for real-crop escalation tests
    crop[14:34, 20:95, :] = 20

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
    assert stats["ocr_mode"] == "page_det"
    assert stats["ocr_page_det_boxes"] >= 1


# ---------------------------------------------------------------------------
# Tag-Specific Precision Validator Tests
# ---------------------------------------------------------------------------


def test_validate_ocr_text_for_tag_edge_cases():
    # <harm>: valid chord symbols accepted
    for valid_chord in (
        "C",
        "Am",
        "Cmaj7",
        "F#m7b5",
        "Bb7",
        "Bbmaj7/D",
        "D/F#",
        "Gsus4",
        "G7sus4",
        "Cadd9",
        "A7(b9)",
        "C°7",
        "Dø7",
        "E+",
        "CΔ7",
        "Bb\u22067",
        "Eb\u22069",
        "Ebm(\u22067)",
        "Eb m(\u22067)",
        "Bb 6",
        "Cm\u22067",
        "C6/9",
        "N.C.",
    ):
        assert ob.validate_ocr_text_for_tag("<harm>", valid_chord) is True, valid_chord

    # <harm>: page titles, prose, tempo terms, bare digits/punctuation rejected
    for bad_chord in (
        "",
        ".",
        "4",
        "Jeannie with the light brown hair",
        "Jeannie",
        "Allegro",
        "A tempo",
        "Copyright 1920",
        "B.",
        "H7",
        "C major",
    ):
        assert ob.validate_ocr_text_for_tag("<harm>", bad_chord) is False, bad_chord

    # <dir> and <tempo>: valid markings accepted
    for valid_dir in ("dolce", "Très expressif", "cresc.", "rit."):
        assert ob.validate_ocr_text_for_tag("<dir>", valid_dir) is True, valid_dir
    for valid_tempo in ("Allegro", "Allegro ma non troppo", "Andante", "♩ = 120", "q=96"):
        assert ob.validate_ocr_text_for_tag("<tempo>", valid_tempo) is True, valid_tempo

    # <dir> and <tempo>: 1-char punctuation/digits, closed-set dynamics, and boilerplate rejected
    for bad_dt in (
        "",
        ".",
        ",",
        "4",
        "12",
        "-",
        "p",
        "f",
        "pp",
        "ff",
        "mf",
        "mp",
        "sfz",
        "fp",
        "ppp",
        "fff",
        "P",
        "PP",
        "MF",
        "© 1920 Publisher",
        "Copyright 1954 All Rights Reserved",
        "Words by Stephen Foster",
        "Stephen Foster (1826-1864)",
        "Page 3",
    ):
        assert ob.validate_ocr_text_for_tag("<dir>", bad_dt) is False, bad_dt
        assert ob.validate_ocr_text_for_tag("<tempo>", bad_dt) is False, bad_dt

    # <reh>: short rehearsal marks (<= 6 chars, >= 1 alnum) accepted; long/punct rejected
    for valid_reh in ("A", "B", "12", "C1", "Intro", "Coda", "[A]"):
        assert ob.validate_ocr_text_for_tag("<reh>", valid_reh) is True, valid_reh
    for bad_reh in ("", ".", "-", "Allegro", "Section 1", "Jeannie"):
        assert ob.validate_ocr_text_for_tag("<reh>", bad_reh) is False, bad_reh

    # <part_name>: >= 2 alpha chars accepted; bare numbers, 1-char, punct, copyright rejected
    for valid_pn in ("Soprano", "Alto", "Violin I", "Fl.", "Vc.", "B.C."):
        assert ob.validate_ocr_text_for_tag("<part_name>", valid_pn) is True, valid_pn
    for bad_pn in ("", "1", "12", ".", "-", "A", "S.", "Copyright 1900"):
        assert ob.validate_ocr_text_for_tag("<part_name>", bad_pn) is False, bad_pn


def test_crop_fallback_enforces_tag_validators():
    """Even in crop-rec fallback mode (custom/mock backend), invalid OCR text is rejected."""
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<harm>", "@0", "G7", "</text_span>",
        "<dir>", "@1", "dolc", "</text_span>",
        "<reh>", "@2", "B", "</text_span>",
        "<part_name>", "Tenor", "</text_span>",
    ]
    regions = [
        {"span_idx": 0, "cls": "chord_symbol", "bbox": [0.10, 0.15, 0.30, 0.22]},
        {"span_idx": 1, "cls": "verbal_directive_comment", "bbox": [0.10, 0.30, 0.30, 0.38]},
        {"span_idx": 2, "cls": "section_header", "bbox": [0.10, 0.45, 0.20, 0.52]},
        {"span_idx": 3, "cls": "part_label", "bbox": [0.02, 0.60, 0.18, 0.68]},
    ]
    backend = MockOCRBackend(
        [
            ("Jeannie with the light", 0.99),  # rejected for <harm>
            ("4", 0.98),                       # rejected for <dir>
            ("Allegro ma non troppo", 0.97),   # rejected for <reh> (> 6 chars)
            ("12", 0.96),                      # rejected for <part_name> (< 2 alpha)
        ]
    )
    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert refined == tokens
    assert stats["ocr_mode"] == "crop_rec"
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_rejected_validator"] == 4
    assert stats["ocr_spans_kept_omr"] == 4


# ---------------------------------------------------------------------------
# Full-Page RapidOCR det+rec (PP-OCRv4 Det + PP-OCRv5 Latin Rec) Tests
# ---------------------------------------------------------------------------


def _paste_text(page: np.ndarray, text: str, x0: int, y0: int, font_size: int = 34) -> List[float]:
    h_img, w_img = page.shape[:2]
    crop = _render_text_crop(text, font_size=font_size, pad=10)
    ch, cw = crop.shape[:2]
    y1 = min(h_img, y0 + ch)
    x1 = min(w_img, x0 + cw)
    page[y0:y1, x0:x1] = crop[: y1 - y0, : x1 - x0]
    return [x0 / float(w_img), y0 / float(h_img), x1 / float(w_img), y1 / float(h_img)]


def test_real_rapidocr_full_page_det_rec_multistaff_and_header_filtering():
    """Real RapidOCRBackend.detect_and_recognize_page (Det=PPOCRV4, Rec=PPOCRV5 Latin) on a
    synthetic multi-line sheet page:
      - Page title in y < 0.10 ('Jeannie with the light') -> excluded from <harm>/<tempo>
      - 'Allegro' tempo above system 1 -> matched cleanly
      - 'Cmaj7' harmony above staff -> matched cleanly (never overwritten by title)
      - 'Soprano' and 'Alto' stacked in left margin sharing one giant system-height bbox
        -> separated cleanly via per-staff subdivision with zero collision
      - 'Blüm-lein blüht' lyric strip below vocal staff -> matched L->R and aligned
    """
    H, W = 1000, 1200
    page = np.full((H, W, 3), 255, dtype=np.uint8)

    # 1. Page-top title inside y < 0.10 header zone
    _paste_text(page, "Jeannie with the light", x0=260, y0=18, font_size=36)
    # 2. Tempo marking above system 1 (y ~= 0.14..0.19)
    _paste_text(page, "Allegro", x0=200, y0=145, font_size=34)
    # 3. Harmony symbol above system 1 (y ~= 0.14..0.19, right of Allegro)
    _paste_text(page, "Cmaj7", x0=620, y0=145, font_size=34)
    # 4. Stacked SATB-style part names in left margin (y ~= 0.25..0.55 system band)
    _paste_text(page, "Soprano", x0=25, y0=280, font_size=32)
    _paste_text(page, "Alto", x0=25, y0=450, font_size=32)
    # 5. Lyric line in strip below vocal staff (y ~= 0.62..0.68)
    _paste_text(page, "Blüm-lein", x0=220, y0=630, font_size=32)
    _paste_text(page, "blüht", x0=520, y0=630, font_size=32)
    # 6. Stray chord from next system below lyric strip (y ~= 0.78) - must NOT cross-talk
    _paste_text(page, "G7", x0=260, y0=780, font_size=32)

    backend = ob.RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", use_det=False)
    dets = backend.detect_and_recognize_page(page)
    assert len(dets) >= 6
    for d in dets:
        assert len(d["bbox"]) == 4
        assert 0.0 <= d["bbox"][0] < d["bbox"][2] <= 1.0
        assert 0.0 <= d["bbox"][1] < d["bbox"][3] <= 1.0
        assert 0.0 <= d["conf"] <= 1.0
        assert isinstance(d["text"], str) and d["text"]

    # Build bekern tokens with 2 staves (<staff> separator) + overlapping system-height part boxes
    # + intentionally noisy/wide <harm> and <tempo> ROIs that reach up into the y < 0.10 title zone!
    tokens = [
        "<part_name>", "Soprno", "</text_span>",
        "<part_name>", "Altu", "</text_span>",
        "<sys>",
        "<tempo>", "@0", "Alegro", "</text_span>",
        "<harm>", "@1", "Cmaj", "</text_span>",
        "clef-G2", "4c", "4d", "4e", "<staff>", "clef-G2", "4a", "4b", "4c", "bar",
        "<sys_lyr>", "v=1", "@0", "Blum", "lyr-beg", "@1", "len", "lyr-end", "@2", "bluht", "</text_span>",
        # Extra <harm> whose ROI sits directly on top of the page title -> MUST reject title & keep OMR!
        "<harm>", "@2", "Dm7", "</text_span>",
    ]
    shared_part_bbox = [0.0, 0.22, 0.20, 0.56]
    regions = [
        {
            "span_idx": 0,
            "cls": "part_label",
            "bbox": list(shared_part_bbox),
            "musical_anchor": {"system_index": 0, "tag": "<part_name>"},
        },
        {
            "span_idx": 1,
            "cls": "part_label",
            "bbox": list(shared_part_bbox),
            "musical_anchor": {"system_index": 0, "tag": "<part_name>"},
        },
        {
            "span_idx": 2,
            "cls": "tempo_prose",
            # Deliberately reaches into y < 0.10 where title lives
            "bbox": [0.14, 0.01, 0.45, 0.22],
            "musical_anchor": {"system_index": 1, "measure": 1, "tag": "<tempo>"},
        },
        {
            "span_idx": 3,
            "cls": "chord_symbol",
            # Deliberately reaches into y < 0.10 where title lives
            "bbox": [0.45, 0.01, 0.72, 0.22],
            "musical_anchor": {"system_index": 1, "measure": 1, "tag": "<harm>"},
        },
        {
            "span_idx": 4,
            "cls": "lyric_block",
            "bbox": [0.12, 0.60, 0.85, 0.72],
            "musical_anchor": {"system_index": 1, "verse": 1},
        },
        {
            "span_idx": 5,
            "cls": "chord_symbol",
            # Sits directly on top of the page title at y < 0.10 -> MUST NOT replace Dm7 with title!
            "bbox": [0.20, 0.01, 0.60, 0.09],
            "musical_anchor": {"system_index": 1, "measure": 1, "tag": "<harm>"},
        },
    ]

    # Verify detect_and_recognize_page is invoked ONCE per page
    call_count = 0
    orig_det_fn = backend.detect_and_recognize_page

    def _counting_det(img_rgb):
        nonlocal call_count
        call_count += 1
        return orig_det_fn(img_rgb)

    backend.detect_and_recognize_page = _counting_det  # type: ignore[method-assign]

    refined, stats = ob.refine_bekern_with_ocr(tokens, page, regions, backend, conf_thresh=0.70)

    assert call_count == 1
    assert stats["ocr_mode"] == "page_det"
    assert stats["ocr_spans_replaced"] == 5
    assert stats["ocr_spans_kept_omr"] == 1
    assert refined == [
        "<part_name>", "Soprano", "</text_span>",
        "<part_name>", "Alto", "</text_span>",
        "<sys>",
        "<tempo>", "@0", "Allegro", "</text_span>",
        "<harm>", "@1", "Cmaj7", "</text_span>",
        "clef-G2", "4c", "4d", "4e", "<staff>", "clef-G2", "4a", "4b", "4c", "bar",
        "<sys_lyr>", "v=1", "@0", "Blüm", "lyr-beg", "@1", "lein", "lyr-end", "@2", "blüht", "</text_span>",
        "<harm>", "@2", "Dm7", "</text_span>",
    ]


def test_hybrid_backend_page_det_escalation_and_fallback():
    """HybridOCRBackend.detect_and_recognize_page runs Tier-1 ONLY (zero unfiltered Tier-2 spam);
    Tier-2 escalation happens inside refine_bekern_with_ocr for real Layer-3 span ROIs.
    """
    page = np.full((200, 400, 3), 255, dtype=np.uint8)
    # Paint ink inside the low-conf box [0.50, 0.20, 0.70, 0.30] -> x=200..280, y=40..60
    page[44:56, 210:270, :] = 20

    class _MockPageDetTier1:
        name = "mock_page_det_t1"

        def recognize_crop(self, crop_rgb):
            return ("Cma7", 0.50)

        def recognize_batch(self, crops_rgb):
            return [("Cma7", 0.50) for _ in crops_rgb]

        def detect_and_recognize_page(self, image_rgb):
            return [
                {"bbox": [0.10, 0.20, 0.30, 0.30], "text": "Allegro", "conf": 0.95},
                {"bbox": [0.50, 0.20, 0.70, 0.30], "text": "Cma7", "conf": 0.50},
                # Unfiltered noise box not corresponding to any Layer-3 span:
                {"bbox": [0.75, 0.75, 0.90, 0.85], "text": "??", "conf": 0.20},
            ]

    t2 = MockOCRBackend([("Cmaj7", 0.92)], name="mock_t2")
    hybrid = ob.HybridOCRBackend(tier1=_MockPageDetTier1(), tier2=t2, escalate_thresh=0.70)
    dets = hybrid.detect_and_recognize_page(page, is_handwritten=True)
    assert len(dets) == 3
    assert dets[0]["text"] == "Allegro" and dets[0]["conf"] == pytest.approx(0.95)
    assert dets[1]["text"] == "Cma7" and dets[1]["conf"] == pytest.approx(0.50)
    # Zero Tier-2 escalations on raw unfiltered full-page DBNet boxes!
    assert t2.calls == 0
    assert hybrid.tier2_escalations == 0

    # Escalation happens inside refine_bekern_with_ocr ONLY for real span ROIs
    tokens = [
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Alegro", "</text_span>",
        "<harm>", "@1", "Cma", "</text_span>",
        "4c", "bar",
    ]
    regions = [
        {"span_idx": 0, "cls": "tempo_prose", "bbox": [0.10, 0.20, 0.30, 0.30]},
        {"span_idx": 1, "cls": "chord_symbol", "bbox": [0.50, 0.20, 0.70, 0.30]},
    ]
    refined, stats = ob.refine_bekern_with_ocr(
        tokens, page, regions, hybrid, conf_thresh=0.65, is_handwritten=False
    )
    assert t2.calls == 1
    assert hybrid.tier2_escalations == 1
    assert "<harm>" in refined and "Cmaj7" in refined
    assert stats["ocr_spans_replaced"] == 2

    # Graceful fallback when Tier-2 fails on span ROI
    t2_fail = FailingOCRBackend()
    hybrid_fb = ob.HybridOCRBackend(tier1=_MockPageDetTier1(), tier2=t2_fail, escalate_thresh=0.70)
    refined_fb, _ = ob.refine_bekern_with_ocr(
        tokens, page, regions, hybrid_fb, conf_thresh=0.65, is_handwritten=False
    )
    assert hybrid_fb.tier2_fallbacks == 1
    assert "Cma" in refined_fb


# ---------------------------------------------------------------------------
# One-Way OMR -> OCR Handoff & Stitched Lyric Corridor Tests
# ---------------------------------------------------------------------------


def test_one_way_handoff_no_route_back_wordlist():
    """Enforce strict one-way OMR -> OCR handoff with zero route-back wordlists."""
    assert not hasattr(ob, "is_canonical_musical_term")

    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Allegro", "</text_span>",
        "<dir>", "@1", "dolce", "</text_span>",
        "4c", "bar",
    ]
    regions = [
        {"span_idx": 0, "cls": "tempo_prose", "bbox": [0.10, 0.12, 0.45, 0.22]},
        {"span_idx": 1, "cls": "verbal_directive_comment", "bbox": [0.10, 0.30, 0.45, 0.40]},
    ]
    backend = MockOCRBackend([("Allegro ma non troppo", 0.96), ("molto espressivo", 0.94)])

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert backend.calls == 2
    assert refined == [
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Allegro", "ma", "non", "troppo", "</text_span>",
        "<dir>", "@1", "molto", "espressivo", "</text_span>",
        "4c", "bar",
    ]
    assert stats["ocr_spans_replaced"] == 2
    assert "ocr_spans_kept_canonical_music" not in stats


def test_end_to_end_refine_sys_lyr_widely_spaced_hyphenated_with_real_rapidocr():
    """End-to-end CPU test: refine_bekern_with_ocr with real RapidOCRBackend on a synthetic
    sheet image containing widely-spaced hyphenated lyrics ('Blüm   -   lein     blüht')
    replaces garbled OMR draft ('Xxx'/'Yyy'/'Zzz') with exact ['Blüm', 'lein', 'blüht']
    while preserving @0, @1, @2, v=1, lyr-beg, lyr-end, and </text_span>.
    """
    H, W = 360, 1000
    page = np.full((H, W, 3), 255, dtype=np.uint8)
    pil_page = Image.fromarray(page)
    draw = ImageDraw.Draw(pil_page)
    font = _load_font(36)

    # Render widely-spaced hyphenated lyrics on a single horizontal baseline inside the corridor
    baseline_y = 170
    draw.text((90, baseline_y), "Blüm", fill=(18, 18, 18), font=font)
    draw.text((275, baseline_y), "-", fill=(18, 18, 18), font=font)
    draw.text((400, baseline_y), "lein", fill=(18, 18, 18), font=font)
    draw.text((660, baseline_y), "blüht", fill=(18, 18, 18), font=font)
    page = np.asarray(pil_page, dtype=np.uint8)

    tokens = [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "Xxx", "lyr-beg", "@1", "Yyy", "lyr-end", "@2", "Zzz", "</text_span>",
        "bar",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.05, 0.40, 0.90, 0.65],
            "musical_anchor": {"system_index": 1, "verse": 1},
        }
    ]
    backend = ob.RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", use_det=False)

    refined, stats = ob.refine_bekern_with_ocr(tokens, page, regions, backend, conf_thresh=0.70)

    assert refined == [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "Blüm", "lyr-beg", "@1", "lein", "lyr-end", "@2", "blüht", "</text_span>",
        "bar",
    ]
    assert stats["ocr_lyric_strips_stitched"] == 1
    assert stats["ocr_lyric_syllables_recovered"] == 3
    assert stats["ocr_spans_replaced"] == 1
    assert stats["ocr_spans_kept_omr"] == 0


# ---------------------------------------------------------------------------
# Scout 1: Direct CTC Frame-x Extractor Tests (Real RapidOCR on CPU)
# ---------------------------------------------------------------------------


def _render_spaced_lyric_strip(
    parts: Sequence[Tuple[int, str]],
    *,
    width: int = 700,
    height: int = 90,
    font_size: int = 36,
    baseline_y: int = 24,
) -> np.ndarray:
    """Render widely-spaced lyric syllables/hyphens onto a clean white RGB strip."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    for x0, txt in parts:
        draw.text((x0, baseline_y), txt, fill=(15, 15, 15), font=font)
    return np.asarray(img, dtype=np.uint8)


def test_rapidocr_recognize_crop_with_char_x_monotonic_and_split_zero_width_assumptions():
    """Real CPU test of RapidOCRBackend.recognize_crop_with_char_x on 'iiii-wwww' and
    'mil-lion':
      1. Exact decoded text with 1.35x stretch preventing CTC blank collapse on 'iiii'.
      2. Strictly monotonic x_px timestamps in original crop pixel coordinates.
      3. Direct integration with lyric_ocr_stitch.split_ocr_chars_by_x splitting
         'iiii' vs 'wwww' and 'mil' vs 'lion' with ZERO character-width assumptions.
      4. HybridOCRBackend delegates recognize_crop_with_char_x to Tier-1, and blank
         crops return ('', 0.0, []).
    """
    import lyric_ocr_stitch as los

    backend = ob.RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", use_det=False)

    # 1. Direct rendered crops: "iiii-wwww" and "mil-lion"
    for expected in ("iiii-wwww", "mil-lion"):
        crop = _render_text_crop(expected, font_size=36, pad=16)
        ch, cw = crop.shape[:2]
        txt, conf, char_xs = backend.recognize_crop_with_char_x(crop)
        assert txt == expected, f"Expected {expected!r}, got {txt!r} (conf={conf:.3f})"
        assert conf >= 0.75
        assert len(char_xs) == len(expected)
        xs = [x for _, x in char_xs]
        assert all(0.0 <= x <= float(cw) for x in xs)
        # Monotonic left-to-right frame timestamps
        assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1)), f"Non-monotonic xs: {char_xs}"

    # 2. Compacted lyric strip + split_ocr_chars_by_x (0 width assumptions!)
    for spaced_parts, expected_syls in (
        ([(40, "iiii"), (190, "-"), (310, "wwww")], ["iiii", "wwww"]),
        ([(40, "mil"), (210, "-"), (340, "lion")], ["mil", "lion"]),
    ):
        strip = _render_spaced_lyric_strip(spaced_parts, width=620, height=90)
        islands = los.segment_lyric_strip(strip)
        assert len(islands) == 2
        compacted = los.stitch_compacted_lyric_strip(strip, islands, strip_hyphens=True)
        txt, conf, char_xs = backend.recognize_crop_with_char_x(compacted.image_rgb)
        assert txt == "".join(expected_syls), f"Expected {''.join(expected_syls)!r}, got {txt!r}"
        assert conf >= 0.75
        recovered = los.split_ocr_chars_by_x(char_xs, compacted.word_groups)
        assert [r.text for r in recovered] == expected_syls
        assert [r.affix for r in recovered] == ["begin", "end"]

    # 3. HybridOCRBackend delegates recognize_crop_with_char_x to Tier-1
    hybrid = ob.HybridOCRBackend(tier1=backend, enable_tier2=False)
    h_txt, h_conf, h_char_xs = hybrid.recognize_crop_with_char_x(_render_text_crop("mil-lion"))
    assert h_txt == "mil-lion" and h_conf >= 0.75 and len(h_char_xs) == len("mil-lion")

    # 4. Blank white crop -> empty
    blank = np.full((48, 120, 3), 255, dtype=np.uint8)
    assert backend.recognize_crop_with_char_x(blank) == ("", 0.0, [])


# ---------------------------------------------------------------------------
# Scout 8: Monotonic Needleman-Wunsch DP Aligner (M != N) & Anti-Shift Tests
# ---------------------------------------------------------------------------


def test_align_syllables_monotonic_dp_dropped_extra_verse_num_and_antishift():
    """Unit tests for _align_syllables_monotonic_dp on M != N cases:
      1. 1 dropped OCR syllable out of 6 -> commits 5 matched, keeps dropped OMR verbatim.
      2. 1 extra spurious OCR token -> skips spurious token, commits all 6 real slots.
      3. Leading '1.' / '2)' verse number stripped cleanly from first OCR token.
      4. Intentionally shifted / offset-inconsistent line triggers anti-shift guard -> None.
    """
    omr_6 = [
        ("Blum", 0.10),
        ("len", 0.26),
        ("bluht", 0.42),
        ("im", 0.58),
        ("Mai", 0.74),
        ("en", 0.90),
    ]

    # Case 1: 1 dropped OCR syllable out of 6 (slot 3 'im' dropped by OCR)
    ocr_dropped = [
        ("Blüm", 0.10),
        ("lein", 0.26),
        ("blüht", 0.42),
        ("Mai", 0.74),
        ("en", 0.90),
    ]
    res_drop = ob._align_syllables_monotonic_dp(ocr_dropped, omr_6)
    assert res_drop is not None
    assert res_drop == {0: "Blüm", 1: "lein", 2: "blüht", 4: "Mai", 5: "en"}
    assert 3 not in res_drop  # dropped slot stays OMR draft!

    # Case 2: 1 extra spurious OCR token inserted between slot 2 and slot 3
    ocr_extra = [
        ("Blüm", 0.10),
        ("lein", 0.26),
        ("blüht", 0.42),
        ("zz", 0.50),  # spurious noise token
        ("im", 0.58),
        ("Mai", 0.74),
        ("en", 0.90),
    ]
    res_extra = ob._align_syllables_monotonic_dp(ocr_extra, omr_6)
    assert res_extra is not None
    assert res_extra == {0: "Blüm", 1: "lein", 2: "blüht", 3: "im", 4: "Mai", 5: "en"}

    # Case 3a: Standalone leading verse number "1." stripped before alignment
    ocr_vnum_sep = [("1.", 0.03)] + [
        ("Blüm", 0.10),
        ("lein", 0.26),
        ("blüht", 0.42),
        ("im", 0.58),
        ("Mai", 0.74),
        ("en", 0.90),
    ]
    res_vnum_sep = ob._align_syllables_monotonic_dp(ocr_vnum_sep, omr_6)
    assert res_vnum_sep == {0: "Blüm", 1: "lein", 2: "blüht", 3: "im", 4: "Mai", 5: "en"}

    # Case 3b: Attached leading verse number "2)Blüm" stripped cleanly
    ocr_vnum_att = [
        ("2)Blüm", 0.10),
        ("lein", 0.26),
        ("blüht", 0.42),
        ("im", 0.58),
        ("Mai", 0.74),
        ("en", 0.90),
    ]
    res_vnum_att = ob._align_syllables_monotonic_dp(ocr_vnum_att, omr_6)
    assert res_vnum_att == {0: "Blüm", 1: "lein", 2: "blüht", 3: "im", 4: "Mai", 5: "en"}

    # Case 4a: Anti-shift guard — half the line shifted by +0.25 relative to median_dx (>30% violations)
    ocr_shifted = [
        ("Blüm", 0.05),
        ("lein", 0.15),
        ("blüht", 0.25),
        ("im", 0.78),
        ("Mai", 0.89),
        ("en", 1.00),
    ]
    # Note: raw omr_6 is uniform [0.10..0.90] -> normalized [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
    # ocr_shifted normalized is [0.0, 0.105, 0.211, 0.768, 0.884, 1.0].
    # Offsets for pairs 0..5: [0.0, -0.095, -0.189, +0.168, +0.084, 0.0] -> median ~0.0,
    # pairs 2 (-0.189) and 3 (+0.168) violate |d - median| > 0.16 -> 2/6 = 33.3% > 30% -> ABORT!
    assert ob._align_syllables_monotonic_dp(ocr_shifted, omr_6) is None

    # Case 4b: Anti-shift guard — excessive count divergence |M - N| > max(3, ceil(0.35 * N))
    ocr_too_short = [("Blüm", 0.10), ("lein", 0.50)]  # |2 - 6| = 4 > max(3, 3) = 3
    assert ob._align_syllables_monotonic_dp(ocr_too_short, omr_6) is None


def test_replace_lyric_body_from_recovered_m_neq_n_preserves_unmatched_and_affixes():
    """Verify _replace_lyric_body_from_recovered rescues M != N lines via DP while
    keeping unmatched OMR draft, @nidx, v=N, and lyr-* affixes verbatim.
    """
    import lyric_ocr_stitch as los

    body = [
        "v=1",
        "@0", "Blum", "lyr-beg",
        "@1", "len", "lyr-end",
        "@2", "bluht",
        "@3", "im",
        "@4", "Mai", "lyr-beg",
        "@5", "en", "lyr-end",
    ]
    anchor = {
        "syllables": [
            {"note_index": 0, "x_norm": 0.10},
            {"note_index": 1, "x_norm": 0.26},
            {"note_index": 2, "x_norm": 0.42},
            {"note_index": 3, "x_norm": 0.58},
            {"note_index": 4, "x_norm": 0.74},
            {"note_index": 5, "x_norm": 0.90},
        ]
    }
    # OCR dropped '@3 im' -> 5 recovered syllables for 6 OMR slots
    recovered = [
        los.RecoveredSyllable("Blüm", "begin", 0.10, False),
        los.RecoveredSyllable("lein", "end", 0.26, False),
        los.RecoveredSyllable("blüht", "single", 0.42, False),
        los.RecoveredSyllable("Mai", "begin", 0.74, False),
        los.RecoveredSyllable("en", "end", 0.90, False),
    ]
    out = ob._replace_lyric_body_from_recovered(body, recovered, musical_anchor=anchor)
    assert out == [
        "v=1",
        "@0", "Blüm", "lyr-beg",
        "@1", "lein", "lyr-end",
        "@2", "blüht",
        "@3",  # Always-OCR: unmatched slot omits OMR lyric draft!
        "@4", "Mai", "lyr-beg",
        "@5", "en", "lyr-end",
    ]


# ---------------------------------------------------------------------------
# Phase P0-2: Red-Team Fixes (Scout 9) & PP-OCRv6 Config Wiring (Scout 4)
# ---------------------------------------------------------------------------


def test_replace_lyric_body_aborts_dp_without_ocr_x_norms_and_page_det_passes_real_xs():
    """Bug 1: _replace_lyric_body MUST abort DP when ocr_x_norms is None and M != N,
    and page_det fallback MUST pass real per-token ocr_x_norms from box x_centers.
    """
    body = [
        "v=1",
        "@0", "Blum", "lyr-beg",
        "@1", "len", "lyr-end",
        "@2", "bluht",
        "@3", "im",
        "@4", "Mai", "lyr-beg",
        "@5", "en", "lyr-end",
    ]
    anchor = {
        "system_index": 1,
        "verse": 1,
        "syllables": [
            {"note_index": 0, "x_norm": 0.10},
            {"note_index": 1, "x_norm": 0.26},
            {"note_index": 2, "x_norm": 0.42},
            {"note_index": 3, "x_norm": 0.58},
            {"note_index": 4, "x_norm": 0.74},
            {"note_index": 5, "x_norm": 0.90},
        ],
    }

    # 1. Without ocr_x_norms, M=5 != N=6 MUST abort DP and return None (never fabricate uniform xs)
    res_none = ob._replace_lyric_body(body, "Blüm-lein blüht Mai-en", musical_anchor=anchor, ocr_x_norms=None)
    assert res_none is None

    # 2. With real ocr_x_norms (e.g. from page_det boxes), DP aligns cleanly and omits dropped '@3' text
    real_xs = [0.10, 0.26, 0.42, 0.74, 0.90]
    res_ok = ob._replace_lyric_body(body, "Blüm-lein blüht Mai-en", musical_anchor=anchor, ocr_x_norms=real_xs)
    assert res_ok == [
        "v=1",
        "@0", "Blüm", "lyr-beg",
        "@1", "lein", "lyr-end",
        "@2", "blüht",
        "@3",
        "@4", "Mai", "lyr-beg",
        "@5", "en", "lyr-end",
    ]

    # 3. End-to-end page_det fallback passes real per-token ocr_x_norms from box x_centers
    class _MockPageDetLyric:
        name = "mock_page_det_lyr"

        def recognize_crop(self, crop_rgb):
            return ("", 0.0)

        def recognize_batch(self, crops_rgb):
            return [("", 0.0) for _ in crops_rgb]

        def detect_and_recognize_page(self, image_rgb):
            # 5 syllables (omitting '@3 im' at x=0.58) with real bounding boxes
            return [
                {"bbox": [0.06, 0.42, 0.30, 0.48], "text": "Blüm-lein", "conf": 0.96},
                {"bbox": [0.38, 0.42, 0.46, 0.48], "text": "blüht", "conf": 0.95},
                {"bbox": [0.70, 0.42, 0.94, 0.48], "text": "Mai-en", "conf": 0.94},
            ]

    blank_page = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = ["<sys>", "clef-G2", "<sys_lyr>"] + body + ["</text_span>"]
    regions = [{"span_idx": 0, "cls": "lyric_block", "bbox": [0.05, 0.40, 0.95, 0.50], "musical_anchor": anchor}]
    refined, stats = ob.refine_bekern_with_ocr(tokens, blank_page, regions, _MockPageDetLyric(), conf_thresh=0.70)
    assert stats["ocr_mode"] == "page_det"
    assert stats["ocr_spans_replaced"] == 1
    assert refined == ["<sys>", "clef-G2", "<sys_lyr>"] + res_ok + ["</text_span>"]


def test_verse_gt_1_never_overwritten_when_corridor_has_single_verse():
    """Bug 2: When len(per_verse_syls) == 1 and musical_anchor.verse > 1, NEVER assign
    per_verse_syls[0] (verse 1) to verse 2+ — skip replacement safely and keep OMR draft.
    """
    H, W = 320, 900
    page = np.full((H, W, 3), 255, dtype=np.uint8)
    pil_page = Image.fromarray(page)
    draw = ImageDraw.Draw(pil_page)
    font = _load_font(34)

    # Render ONLY ONE verse ("Blüm - lein blüht") inside the corridor
    draw.text((80, 140), "Blüm", fill=(18, 18, 18), font=font)
    draw.text((255, 140), "-", fill=(18, 18, 18), font=font)
    draw.text((370, 140), "lein", fill=(18, 18, 18), font=font)
    draw.text((610, 140), "blüht", fill=(18, 18, 18), font=font)
    page = np.asarray(pil_page, dtype=np.uint8)

    tokens = [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=2", "@0", "Zwei", "lyr-beg", "@1", "te", "lyr-end", "@2", "Strophe", "</text_span>",
        "bar",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.05, 0.35, 0.90, 0.65],
            "musical_anchor": {"system_index": 1, "verse": 2},
        }
    ]
    backend = ob.RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", use_det=False)
    refined, stats = ob.refine_bekern_with_ocr(tokens, page, regions, backend, conf_thresh=0.70)

    # Verse 2 MUST NEVER be overwritten with verse 1 AND Always-OCR strips OMR lyric words!
    assert refined == [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=2", "@0", "lyr-beg", "@1", "lyr-end", "@2", "</text_span>",
        "bar",
    ]
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_kept_omr"] == 0
    assert stats["ocr_lyric_spans_omitted"] == 1


def test_has_ink_guard_vlm_loop_guard_and_paddleocr_vl_bf16_defaults():
    """Bug 3: _has_ink blocks empty whitespace from escalating to Tier-2; _is_vlm_loop
    catches repetition loops without false-positiving on musical refrains; PaddleOCRVLBackend
    defaults to BF16 on CUDA and repetition_penalty=1.15.
    """
    import torch

    # 1. _has_ink guard
    blank = np.full((48, 120, 3), 255, dtype=np.uint8)
    assert ob._has_ink(blank) is False
    inked = _render_text_crop("Allegro", font_size=28, pad=10)
    assert ob._has_ink(inked) is True

    # Blank crop MUST NOT escalate to Tier-2 even when t1_conf == 0.0 and is_handwritten=True
    t1_empty = MockOCRBackend([("", 0.0)], name="t1")
    t2_spy = MockOCRBackend([("Hallucinated", 0.99)], name="t2")
    hybrid = ob.HybridOCRBackend(tier1=t1_empty, tier2=t2_spy, escalate_thresh=0.70)
    txt, conf = hybrid.recognize_crop(blank, is_handwritten=True)
    assert txt == "" and conf == 0.0
    assert t2_spy.calls == 0
    assert hybrid.tier2_escalations == 0

    # 2. _is_vlm_loop guard
    assert ob._is_vlm_loop("aaaaaaaaaaaa") is True
    assert ob._is_vlm_loop("Allegro Allegro Allegro Allegro Allegro") is True
    assert ob._is_vlm_loop("OCR: OCR: OCR: OCR: OCR:") is True
    assert ob._is_vlm_loop("la la la la la la la la la la la la") is True
    # Valid musical text & short refrains must NOT be flagged
    assert ob._is_vlm_loop("Allegro ma non troppo") is False
    assert ob._is_vlm_loop("Blümlein blüht") is False
    assert ob._is_vlm_loop("la la la la") is False

    # 3. PaddleOCRVLBackend defaults: BF16 on CUDA, FP32 on CPU, repetition_penalty=1.15
    assert ob._resolve_vl_dtype("cuda", None) == torch.bfloat16
    assert ob._resolve_vl_dtype("cuda:0", None) == torch.bfloat16
    assert ob._resolve_vl_dtype("cpu", None) == torch.float32
    vl_gpu = ob.PaddleOCRVLBackend(device="cuda")
    assert vl_gpu.repetition_penalty == pytest.approx(1.15)
    assert vl_gpu.torch_dtype is None
    # Blank crop short-circuits without loading weights
    assert vl_gpu.recognize_crop(blank) == ("", 0.0)
    assert len(ob._PADDLEOCR_VL_MODELS) == 0


def test_rapidocr_ppocrv6_config_wiring_and_v5_default():
    """Scout 4: PPOCRV6+CH+SMALL sets Det.ocr_version=PPOCRV6 & SMALL while PPOCRV5 Latin MOBILE remains default."""
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion

    # Default RapidOCRBackend remains PPOCRV5 Latin MOBILE
    default_backend = ob.RapidOCRBackend()
    assert default_backend.ocr_version == "PPOCRV5"
    assert default_backend.lang == "LATIN"
    assert default_backend.model_type == "MOBILE"

    # PPOCRV5 params pin Det to PPOCRV4 + MOBILE
    p_v5 = ob._build_rapidocr_params(
        lang="LATIN",
        ver_name="PPOCRV5",
        model_type="MOBILE",
        use_det=True,
        use_cls=False,
        EngineType=EngineType,
        LangRec=LangRec,
        ModelType=ModelType,
        OCRVersion=OCRVersion,
    )
    assert p_v5["Rec.ocr_version"] == OCRVersion.PPOCRV5
    assert p_v5["Rec.lang_type"] == LangRec.LATIN
    assert p_v5["Rec.model_type"] == ModelType.MOBILE
    assert p_v5["Det.ocr_version"] == OCRVersion.PPOCRV4
    assert p_v5["Det.model_type"] == ModelType.MOBILE

    # PPOCRV6 opt-in wires Rec + Det to PPOCRV6 + SMALL
    v6_backend = ob.RapidOCRBackend(ocr_version="PPOCRV6", lang="CH", model_type="SMALL")
    assert v6_backend.ocr_version == "PPOCRV6"
    assert v6_backend.lang == "CH"
    assert v6_backend.model_type == "SMALL"
    p_v6 = ob._build_rapidocr_params(
        lang="CH",
        ver_name="PPOCRV6",
        model_type="SMALL",
        use_det=True,
        use_cls=False,
        EngineType=EngineType,
        LangRec=LangRec,
        ModelType=ModelType,
        OCRVersion=OCRVersion,
    )
    assert p_v6["Rec.ocr_version"] == OCRVersion.PPOCRV6
    assert p_v6["Rec.lang_type"] == LangRec.CH
    assert p_v6["Rec.model_type"] == ModelType.SMALL
    assert p_v6["Det.ocr_version"] == OCRVersion.PPOCRV6
    assert p_v6["Det.model_type"] == ModelType.SMALL


def test_validate_ocr_text_for_sys_lyr_archival_shorthand():
    """Archival lyric shorthand ('//', '//.', 'bis', 'bis.', 'etc.') is accepted for <sys_lyr>."""
    for valid_sh in ("//", "//.", "bis", "bis.", "BIS", "etc", "etc.", "ETC."):
        assert ob.validate_ocr_text_for_tag("<sys_lyr>", valid_sh) is True, valid_sh
    for invalid_lyr in ("", ".", "---", "///", "© 1920 Publisher"):
        assert ob.validate_ocr_text_for_tag("<sys_lyr>", invalid_lyr) is False, invalid_lyr


def test_a2_span_index_and_leading_sys_alignment():
    """A2 #1: _match_region_for_span honors musical_anchor.span_index and leading <schema:full> <sys> stays sys 0."""
    regions = [
        {"cls": "tempo_prose", "bbox": [0.1, 0.05, 0.3, 0.1], "musical_anchor": {"span_index": 0, "system_index": 0}},
        {"cls": "lyric_block", "bbox": [0.1, 0.25, 0.9, 0.3], "musical_anchor": {"span_index": 1, "system_index": 0}},
    ]
    used = set()
    m0 = ob._match_region_for_span(0, "<tempo>", ["Andante"], 0, 1, regions, used)
    assert m0 is not None and m0[0] == 0
    used.add(0)
    m1 = ob._match_region_for_span(1, "<sys_lyr>", ["v=1", "@0", "la"], 0, 1, regions, used)
    assert m1 is not None and m1[0] == 1

    toks = [
        "<schema:full>",
        "<sys>",
        "<part_name>", "Soprano", "</text_span>",
        "quarter", "C", "4", "<staff>", "quarter", "C", "3", "bar",
        "<sys>",
        "<part_name>", "Alto", "</text_span>",
        "quarter", "D", "4", "bar",
    ]
    staves_per_sys, part_names_per_sys, has_ref = ob._analyze_token_systems(toks)
    assert has_ref is True
    assert staves_per_sys[0] == 2
    assert part_names_per_sys[0] == 1
    assert part_names_per_sys[1] == 1


def test_a2_dp_no_shift_by_1_with_missing_first_syllable_and_corridor_mapping():
    """A2 #2: missing syllable 0 in corridor-relative OCR coords maps to page space without shift-by-1."""
    import lyric_ocr_stitch as los

    # Corridor spans x in [0.10, 0.90] (width 0.80).
    # 4 notes at page x = [0.18, 0.42, 0.66, 0.82] -> corridor-relative [0.10, 0.40, 0.70, 0.90].
    # OCR drops syllable 0 ("so"), returning only syllables 1..3 at corridor x = [0.40, 0.70, 0.90].
    ocr_corridor = [("la", 0.40), ("ti", 0.70), ("do", 0.90)]
    omr_page = [("so", 0.18), ("xy", 0.42), ("zz", 0.66), ("qq", 0.82)]
    res = ob._align_syllables_monotonic_dp(
        ocr_corridor,
        omr_page,
        corridor_x_range=(0.10, 0.90),
        x_note_is_synthetic=False,
    )
    assert res == {1: "la", 2: "ti", 3: "do"}

    body = ["v=1", "@0", "so", "@1", "xy", "@2", "zz", "@3", "qq"]
    anchor = {
        "syllables": [
            {"note_index": 0, "x_norm": 0.18},
            {"note_index": 1, "x_norm": 0.42},
            {"note_index": 2, "x_norm": 0.66},
            {"note_index": 3, "x_norm": 0.82},
        ]
    }
    recovered = [
        los.RecoveredSyllable("la", "single", 0.40, False),
        los.RecoveredSyllable("ti", "single", 0.70, False),
        los.RecoveredSyllable("do", "single", 0.90, False),
    ]
    out = ob._replace_lyric_body_from_recovered(
        body,
        recovered,
        musical_anchor=anchor,
        corridor_bbox=[0.10, 0.40, 0.90, 0.48],
    )
    assert out == ["v=1", "@0", "@1", "la", "@2", "ti", "@3", "do"]


def test_a2_resolve_verse_number_and_sanitize_and_tier2_char_x():
    """A2 #3, #4, #6: <sys_lyr:v=2> verse parsing, control-token sanitization, and Tier-2 char_x escalation."""
    assert ob._resolve_lyric_verse_number("<sys_lyr:v=2>", ["@0", "la"], {}) == 2
    assert ob._resolve_lyric_verse_number("<sys_lyr:v3>", ["@0", "la"], {}) == 3
    assert ob._resolve_lyric_verse_number("<sys_lyr:4>", ["@0", "la"], {}) == 4

    assert ob._sanitize_ocr_text("Hello @0 <sys> world @12 </text_span>!") == "Hello world !"

    class _DummyTier1:
        name = "dummy_t1"
        def recognize_crop(self, crop, **kw):
            return ("bad", 0.30)
        def recognize_crop_with_char_x(self, crop):
            return ("bad", 0.30, [("b", 1.0), ("a", 2.0), ("d", 3.0)])

    class _DummyTier2:
        name = "dummy_t2"
        def recognize_crop(self, crop, **kw):
            return ("Blümlein", 0.95)

    img = np.full((32, 96, 3), 255, dtype=np.uint8)
    img[10:22, 10:80, :] = 20  # dark ink so _has_ink(img) is True
    hybrid = ob.HybridOCRBackend(
        tier1=_DummyTier1(),
        tier2=_DummyTier2(),
        escalate_thresh=0.80,
        enable_tier2=True,
    )
    txt, conf, chars = hybrid.recognize_crop_with_char_x(img, is_handwritten=True)
    assert txt == "Blümlein"
    assert conf == pytest.approx(0.95)
    assert chars == []
    assert hybrid.tier2_escalations == 1


def test_dir_tempo_margin_and_lyric_corridor_isolation():
    """<dir>/<tempo> page_det matching excludes left part-name margin boxes, lyric-corridor
    boxes, and already-claimed detections purely via spatial geometry (zero wordlists).
    """
    page_dets = [
        # Left part-name margin box ("Piano" at x0=0.04, x1=0.11) -> MUST NOT match <dir>/<tempo>
        {"bbox": [0.04, 0.22, 0.11, 0.24], "text": "Piano", "conf": 0.99},
        # Lyric corridor box ("cen - to" at y=0.30..0.32) -> MUST NOT match <dir>/<tempo>
        {"bbox": [0.22, 0.30, 0.34, 0.32], "text": "cen - to", "conf": 0.99},
        # Valid directive box inside staff/above-staff area
        {"bbox": [0.22, 0.22, 0.38, 0.24], "text": "Adagio ma non troppo", "conf": 0.97},
    ]
    lyric_corridors = [[0.05, 0.29, 0.96, 0.33]]

    # 1. <dir> box overlapping only the left margin "Piano" -> returns None (no cross-talk!)
    dir_near_margin = {
        "cls": "verbal_directive_comment",
        "bbox": [0.02, 0.21, 0.14, 0.25],
        "musical_anchor": {"tag": "<dir>", "system_index": 0},
    }
    assert (
        ob._match_page_det_for_span(
            "<dir>",
            dir_near_margin,
            page_dets,
            sys_idx=0,
            conf_thresh=0.65,
            used_det_indices=set(),
            lyric_corridor_bboxes=lyric_corridors,
        )
        is None
    )

    # 2. <tempo> box overlapping only the lyric-corridor "cen - to" -> returns None!
    tempo_near_lyric = {
        "cls": "tempo_prose",
        "bbox": [0.18, 0.29, 0.38, 0.33],
        "musical_anchor": {"tag": "<tempo>", "system_index": 1},
    }
    assert (
        ob._match_page_det_for_span(
            "<tempo>",
            tempo_near_lyric,
            page_dets,
            sys_idx=1,
            conf_thresh=0.65,
            used_det_indices=set(),
            lyric_corridor_bboxes=lyric_corridors,
        )
        is None
    )

    # 3. <dir> box overlapping valid "Adagio ma non troppo" -> matches cleanly ONCE, then not reused
    dir_valid = {
        "cls": "verbal_directive_comment",
        "bbox": [0.18, 0.21, 0.40, 0.25],
        "musical_anchor": {"tag": "<dir>", "system_index": 1},
    }
    used: set = set()
    m1 = ob._match_page_det_for_span(
        "<dir>",
        dir_valid,
        page_dets,
        sys_idx=1,
        conf_thresh=0.65,
        used_det_indices=used,
        lyric_corridor_bboxes=lyric_corridors,
    )
    assert m1 is not None and m1[0] == "Adagio ma non troppo"
    used.update(m1[2])
    # Second <dir> span must not clone the already-claimed detection
    m2 = ob._match_page_det_for_span(
        "<dir>",
        dir_valid,
        page_dets,
        sys_idx=1,
        conf_thresh=0.65,
        used_det_indices=used,
        lyric_corridor_bboxes=lyric_corridors,
    )
    assert m2 is None


# ---------------------------------------------------------------------------
# Always-OCR Lyrics-Free Policy Tests (Part C)
# ---------------------------------------------------------------------------


def test_always_ocr_zero_text_anchors_and_lyr_ext_populated_cleanly():
    """(a) Lyrics-free OMR structural anchors (`@k` and `@k lyr-ext` with zero text)
    are populated cleanly by OCR, including single-syllable `@k lyr-ext` extenders.
    """
    import lyric_ocr_stitch as los

    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "@2", "lyr-ext", "</text_span>",
        "bar",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.10, 0.40, 0.85, 0.50],
            "musical_anchor": {"system_index": 1, "verse": 1},
        }
    ]
    backend = MockOCRBackend([("Blüm-lein blüht", 0.96)])

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)
    assert refined == [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "Blüm", "@1", "lyr-end", "lein", "@2", "lyr-ext", "blüht", "</text_span>",
        "bar",
    ]
    assert stats["ocr_spans_replaced"] == 1
    assert stats["ocr_spans_kept_omr"] == 0
    assert stats["ocr_lyric_spans_omitted"] == 0

    # Also verify _replace_lyric_body_from_recovered populates zero-text `@k lyr-ext`
    body_zero = ["v=1", "@0", "@1", "lyr-ext"]
    recovered = [
        los.RecoveredSyllable("A", "single", 0.20, False),
        los.RecoveredSyllable("men", "single", 0.65, False),
    ]
    out = ob._replace_lyric_body_from_recovered(body_zero, recovered)
    assert out == ["v=1", "@0", "A", "@1", "lyr-ext", "men"]


@pytest.mark.parametrize(
    "backend_factory",
    [
        lambda: MockOCRBackend([("", 0.0)], name="empty_ocr"),
        lambda: MockOCRBackend([("Blüm-lein blüht", 0.30)], name="low_conf_ocr"),
        lambda: FailingOCRBackend(),
    ],
)
def test_always_ocr_empty_low_conf_or_failing_omits_lyric_words(backend_factory):
    """(b) Empty, low-confidence, or failing OCR on a <sys_lyr> span emits zero OMR
    lyric words (retaining only structural anchors) and increments
    ocr_lyric_spans_omitted == 1 while keeping ocr_spans_kept_omr == 0.
    """
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "DraftA", "lyr-beg", "@1", "DraftB", "lyr-end", "@2", "DraftC", "lyr-ext", "</text_span>",
        "bar",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.10, 0.40, 0.85, 0.50],
            "musical_anchor": {"system_index": 1, "verse": 1},
        }
    ]
    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend_factory(), conf_thresh=0.65)
    assert refined == [
        "<sys>", "clef-G2", "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "@2", "lyr-ext", "</text_span>",
        "bar",
    ]
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_spans_kept_omr"] == 0
    assert stats["ocr_lyric_spans_omitted"] == 1


def test_always_ocr_dp_aligner_commits_geometrically_when_omr_draft_empty():
    """(c) _align_syllables_monotonic_dp uses pure geometric scoring when all omr_slots
    have omr_draft == '' and commits well-aligned syllables cleanly.
    """
    omr_anchors_only = [
        ("", 0.10),
        ("", 0.28),
        ("", 0.46),
        ("", 0.64),
        ("", 0.82),
    ]
    # 4 OCR syllables (slot 2 at x=0.46 dropped by OCR), with slight realistic x-jitter (~0.02..0.11)
    ocr_syls = [
        ("Blüm", 0.11),
        ("lein", 0.30),
        ("Mai", 0.66),
        ("en", 0.84),
    ]
    committed = ob._align_syllables_monotonic_dp(ocr_syls, omr_anchors_only)
    assert committed == {0: "Blüm", 1: "lein", 3: "Mai", 4: "en"}

    # Even with dx = 0.115 (which would fail 0.55*(1 - 0.115/0.18) = 0.199 < 0.35 if diluted),
    # pure geometric score 1.0 - 0.115/0.18 = 0.361 >= 0.35 commits cleanly!
    omr_3 = [("", 0.15), ("", 0.50), ("", 0.85)]
    ocr_3 = [("Do", 0.26), ("Re", 0.61), ("Mi", 0.96)]
    committed_3 = ob._align_syllables_monotonic_dp(ocr_3, omr_3)
    assert committed_3 == {0: "Do", 1: "Re", 2: "Mi"}

    # dx > 0.25 must still be rejected (-inf)
    ocr_far = [("Far", 0.95)]
    omr_far = [("", 0.10), ("", 0.20)]
    assert ob._align_syllables_monotonic_dp(ocr_far, omr_far) is None


def test_refine_bekern_with_ocr_backend_none_strips_sys_lyr_words():
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2",
        "quarter", "C", "4",
        "<dir>", "@0", "dolce", "</text_span>",
        "<sys_lyr>", "v1", "@0", "Come", "@1", "sing", "lyr-end", "</text_span>",
        "bar",
    ]
    refined, _stats = ob.refine_bekern_with_ocr(tokens, img, [], None)
    assert refined == [
        "<schema:full>",
        "<sys>",
        "clef-G-2",
        "quarter", "C", "4",
        "<dir>", "@0", "dolce", "</text_span>",
        "<sys_lyr>", "v=1", "@0", "@1", "lyr-end", "</text_span>",
        "bar",
    ]


def test_metronome_preserving_tempo_preserves_note_unit_and_updates_bpm():
    """Closed-set OMR metronome marks (quarter=120, half=80, eighth=144, quarter-dot=60)
    must NEVER be overwritten with literal '= 120'; only BPM digits update when OCR
    matches '=\\s*(\\d{2,3})' with conf >= 0.70 and 24 <= bpm <= 300.
    """
    img = np.full((200, 400, 3), 255, dtype=np.uint8)

    class _SingleOCR:
        name = "mock_tempo_ocr"

        def __init__(self, text: str, conf: float):
            self._text = text
            self._conf = conf

        def recognize_crop(self, _crop):
            return self._text, self._conf

        def recognize_batch(self, crops):
            return [(self._text, self._conf) for _ in crops]

    def _run_tempo(omr_body, ocr_text, ocr_conf, conf_thresh=0.65):
        tokens = ["<sys>", "clef-G-2", "<tempo>", *omr_body, "</text_span>", "4c", "bar"]
        regions = [
            {
                "cls": "tempo_prose",
                "bbox": [0.10, 0.12, 0.35, 0.18],
                "conf": 0.90,
                "is_boilerplate": False,
                "is_dummy_bbox": False,
                "musical_anchor": {"span_index": 0, "system_index": 0, "tag": "<tempo>"},
            }
        ]
        backend = _SingleOCR(ocr_text, ocr_conf)
        return ob.refine_bekern_with_ocr(
            tokens, img, regions, backend, conf_thresh=conf_thresh, use_page_det=False
        )

    # 1. OCR reads "= 120" -> preserves "quarter=120" verbatim (never drops note-unit glyph!)
    out1, st1 = _run_tempo(["@0", "quarter=120"], "= 120", 0.95)
    assert out1 == ["<sys>", "clef-G-2", "<tempo>", "@0", "quarter=120", "</text_span>", "4c", "bar"]
    assert st1["ocr_spans_kept_omr"] == 1
    assert st1["ocr_spans_replaced"] == 0

    # 2. OCR reads "= 132" with high conf -> updates to "quarter=132" while keeping note-unit
    out2, st2 = _run_tempo(["@0", "quarter=120"], "= 132", 0.92)
    assert out2 == ["<sys>", "clef-G-2", "<tempo>", "@0", "quarter=132", "</text_span>", "4c", "bar"]
    assert st2["ocr_spans_replaced"] == 1

    # 3. Dotted beat unit "quarter-dot=60" updated to "quarter-dot=72"
    out3, st3 = _run_tempo(["@0", "quarter-dot=60"], "= 72", 0.85)
    assert out3 == ["<sys>", "clef-G-2", "<tempo>", "@0", "quarter-dot=72", "</text_span>", "4c", "bar"]
    assert st3["ocr_spans_replaced"] == 1

    # 4. Low confidence (< 0.70, even when global conf_thresh=0.65) -> preserves "half=80"
    out4, st4 = _run_tempo(["@0", "half=80"], "= 96", 0.68, conf_thresh=0.65)
    assert out4 == ["<sys>", "clef-G-2", "<tempo>", "@0", "half=80", "</text_span>", "4c", "bar"]
    assert st4["ocr_spans_kept_omr"] == 1
    assert st4["ocr_spans_replaced"] == 0

    # 5. Out-of-range BPM (< 24 or > 300) or prose-only OCR -> preserves "eighth=144"
    for bad_ocr in ("= 12", "= 999", "Allegro"):
        out_bad, st_bad = _run_tempo(["@0", "eighth=144"], bad_ocr, 0.95)
        assert out_bad == ["<sys>", "clef-G-2", "<tempo>", "@0", "eighth=144", "</text_span>", "4c", "bar"]
        assert st_bad["ocr_spans_kept_omr"] == 1
        assert st_bad["ocr_spans_replaced"] == 0

    # 6. Plain prose <tempo> (no metronome mark) still refines normally via OCR
    out6, st6 = _run_tempo(["@0", "Alegro"], "Allegro", 0.95)
    assert out6 == ["<sys>", "clef-G-2", "<tempo>", "@0", "Allegro", "</text_span>", "4c", "bar"]
    assert st6["ocr_spans_replaced"] == 1


def test_dir_bi_sided_corridor_matches_above_and_below_page_det():
    """Bi-sided <dir> corridor from ocr_regions matches BOTH above-staff and below-staff
    page_det boxes cleanly in ocr_bridge.refine_bekern_with_ocr.
    """
    import ocr_regions

    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<dir>", "@0", "dolc", "</text_span>",
        "<sys>",
        "clef-G-2", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "<dir>", "@0", "cresc", "</text_span>",
    ]
    sys_bands = [(0.24, 0.32), (0.60, 0.68)]
    regions = ocr_regions.emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=sys_bands)

    class _BiSidedPageDetBackend:
        name = "mock_bisided_pagedet"

        def detect_and_recognize_page(self, _img):
            return [
                # Above system 0 (y in [0.20, 0.23] < y_top=0.24)
                {"bbox": [0.06, 0.20, 0.18, 0.23], "text": "dolce", "conf": 0.94},
                # Below system 1 (y in [0.69, 0.72] > y_bot=0.68)
                {"bbox": [0.06, 0.69, 0.18, 0.72], "text": "cresc.", "conf": 0.93},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens, img, regions, _BiSidedPageDetBackend(), conf_thresh=0.65, use_page_det=True
    )
    assert stats["ocr_spans_replaced"] == 2
    assert "dolce" in refined
    assert "cresc." in refined


def test_rapidocr_rec_version_v5_and_v6_real_cpu_and_hybrid_wiring():
    """rec_version='v5' and 'v6' wire RapidOCRBackend and HybridOCRBackend cleanly on CPU."""
    r_v5 = ob.build_ocr_backend("rapidocr", rec_version="v5")
    assert isinstance(r_v5, ob.RapidOCRBackend)
    assert r_v5.rec_version == "v5"
    assert r_v5.ocr_version == "PPOCRV5"
    assert r_v5.lang == "LATIN"
    assert r_v5.model_type == "MOBILE"

    r_v6 = ob.build_ocr_backend("rapidocr", rec_version="v6")
    assert isinstance(r_v6, ob.RapidOCRBackend)
    assert r_v6.rec_version == "v6"
    assert r_v6.ocr_version == "PPOCRV6"
    assert r_v6.lang == "CH"
    assert r_v6.model_type == "SMALL"

    # Real CPU inference with cached PP-OCRv6_small (52-lang unified) on EU diacritics + chord
    for expected in ("Blümlein", "Très expressif", "Cmaj7"):
        txt, conf = r_v6.recognize_crop(_render_text_crop(expected, font_size=36, pad=16))
        assert txt == expected, f"PP-OCRv6 expected {expected!r}, got {txt!r} (conf={conf:.3f})"
        assert conf >= 0.85
    assert r_v6.active_ocr_version == "PPOCRV6"

    # HybridOCRBackend forwards rec_version='v6' to Tier-1 RapidOCRBackend and stays lazy on Tier-2
    h_v6 = ob.build_ocr_backend(
        "hybrid",
        rec_version="v6",
        enable_tier2=True,
        tier2_backend="paddleocr_vl",
    )
    assert isinstance(h_v6, ob.HybridOCRBackend)
    assert isinstance(h_v6.tier1, ob.RapidOCRBackend)
    assert h_v6.tier1.rec_version == "v6"
    assert h_v6.tier1.ocr_version == "PPOCRV6"
    assert isinstance(h_v6.tier2, ob.PaddleOCRVLBackend)
    assert len(ob._PADDLEOCR_VL_MODELS) == 0

    with pytest.raises(ValueError, match="Unknown RapidOCR rec_version"):
        ob.RapidOCRBackend(rec_version="v99")


def test_paddleocr_vl_local_cache_check_and_graceful_fallback_on_cpu():
    """PaddleOCRVLBackend checks local HF cache cleanly and HybridOCRBackend falls back to Tier-1."""
    inked = _render_text_crop("Allegro", font_size=32, pad=12)
    vl_uncached = ob.PaddleOCRVLBackend(
        model_id="nonexistent-org/definitely-not-cached-paddleocr-vl",
        device="cpu",
        local_files_only=True,
    )
    assert vl_uncached.is_cached() is False
    with pytest.raises(RuntimeError, match="local HuggingFace cache"):
        vl_uncached.recognize_crop(inked)

    # Inside HybridOCRBackend, missing local cache / unavailable transformers falls back cleanly to Tier-1
    t1_low = MockOCRBackend([("Alegro", 0.52), ("Alegro", 0.88)], name="rapidocr_t1")
    hybrid = ob.HybridOCRBackend(
        tier1=t1_low,
        tier2=vl_uncached,
        enable_tier2=True,
        escalate_thresh=0.70,
    )
    # 1. Low-conf (< 0.70) triggers escalation -> graceful fallback to Tier-1
    txt1, conf1 = hybrid.recognize_crop(inked, is_handwritten=False)
    assert txt1 == "Alegro" and conf1 == pytest.approx(0.52)
    assert hybrid.tier2_escalations == 1
    assert hybrid.tier2_fallbacks == 1

    # 2. Handwritten flag triggers escalation even when Tier-1 conf >= 0.70 -> graceful fallback to Tier-1
    txt2, conf2 = hybrid.recognize_crop(inked, is_handwritten=True)
    assert txt2 == "Alegro" and conf2 == pytest.approx(0.88)
    assert hybrid.tier2_escalations == 2
    assert hybrid.tier2_fallbacks == 2


def test_hybrid_paddleocr_vl_escalates_dir_tempo_harm_and_lyric_corridor():
    """HybridOCRBackend with PaddleOCRVLBackend Tier-2 escalates on low-conf/empty Tier-1
    crops across <tempo>, <dir>, <harm>, and <sys_lyr> lyric corridors, and on is_handwritten=True.
    """
    H, W = 500, 900
    page = np.full((H, W, 3), 255, dtype=np.uint8)
    pil_page = Image.fromarray(page)
    draw = ImageDraw.Draw(pil_page)
    font = _load_font(34)
    # Paint dark ink in each region so _has_ink is True and lyric_ocr_stitch segments 3 islands
    draw.text((110, 80), "Allegro", fill=(18, 18, 18), font=font)     # <tempo> y~0.16..0.24
    draw.text((380, 80), "dolce", fill=(18, 18, 18), font=font)       # <dir>   y~0.16..0.24
    draw.text((640, 80), "Cmaj7", fill=(18, 18, 18), font=font)       # <harm>  y~0.16..0.24
    draw.text((90, 310), "Blüm", fill=(18, 18, 18), font=font)        # <sys_lyr> y~0.60..0.74
    draw.text((260, 310), "-", fill=(18, 18, 18), font=font)
    draw.text((380, 310), "lein", fill=(18, 18, 18), font=font)
    draw.text((600, 310), "blüht", fill=(18, 18, 18), font=font)
    page = np.asarray(pil_page, dtype=np.uint8)

    class _WeakTier1:
        name = "mock_weak_rapidocr"

        def detect_and_recognize_page(self, _img):
            # Only detects <tempo> with low conf (0.45 < 0.70); MISSES <dir> and <harm> completely!
            return [
                {"bbox": [0.10, 0.14, 0.30, 0.25], "text": "Al1egr0", "conf": 0.45},
            ]

        def recognize_crop(self, _crop):
            return ("", 0.0)

        def recognize_crop_with_char_x(self, _crop):
            return ("B1um", 0.40, [("B", 5.0), ("1", 15.0), ("u", 25.0), ("m", 35.0)])

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    class _SpyPaddleOCRVL(ob.PaddleOCRVLBackend):
        def __init__(self, responses):
            super().__init__(device="cpu")
            self._responses = list(responses)
            self.calls = 0

        def recognize_crop(self, crop_rgb):
            idx = min(self.calls, len(self._responses) - 1)
            self.calls += 1
            return self._responses[idx]

    # Call order:
    # 1. detect_and_recognize_page escalates low-conf <tempo> box -> ("Allegro", 0.94)
    # 2. <dir> missed by Tier-1 page_det -> cropped & escalated -> ("dolce", 0.93)
    # 3. <harm> missed by Tier-1 page_det -> cropped & escalated -> ("Cmaj7", 0.96)
    # 4. <sys_lyr> lyric corridor Tier-1 low-conf -> escalated -> ("Blümlein blüht", 0.95)
    vl_spy = _SpyPaddleOCRVL(
        [
            ("Allegro", 0.94),
            ("dolce", 0.93),
            ("Cmaj7", 0.96),
            ("Blümlein blüht", 0.95),
        ]
    )
    hybrid = ob.HybridOCRBackend(
        tier1=_WeakTier1(),
        tier2=vl_spy,
        enable_tier2=True,
        escalate_thresh=0.70,
    )
    assert hybrid.name == "hybrid:rapidocr+paddleocr_vl"

    tokens = [
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Alegro", "</text_span>",
        "<dir>", "@1", "dolc", "</text_span>",
        "<harm>", "@2", "Cmaj", "</text_span>",
        "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "@2", "</text_span>",
        "bar",
    ]
    regions = [
        {"span_idx": 0, "cls": "tempo_prose", "bbox": [0.10, 0.14, 0.30, 0.25], "musical_anchor": {"system_index": 0, "tag": "<tempo>"}},
        {"span_idx": 1, "cls": "verbal_directive_comment", "bbox": [0.40, 0.14, 0.56, 0.25], "musical_anchor": {"system_index": 0, "tag": "<dir>"}},
        {"span_idx": 2, "cls": "chord_symbol", "bbox": [0.68, 0.14, 0.85, 0.25], "musical_anchor": {"system_index": 0, "tag": "<harm>"}},
        {"span_idx": 3, "cls": "lyric_block", "bbox": [0.05, 0.58, 0.90, 0.78], "musical_anchor": {"system_index": 0, "verse": 1}},
    ]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens, page, regions, hybrid, conf_thresh=0.65, is_handwritten=False
    )
    assert vl_spy.calls == 4
    assert hybrid.tier2_escalations == 4
    assert stats["ocr_spans_replaced"] == 4
    assert stats["ocr_lyric_strips_stitched"] == 1
    assert refined == [
        "<sys>", "clef-G2",
        "<tempo>", "@0", "Allegro", "</text_span>",
        "<dir>", "@1", "dolce", "</text_span>",
        "<harm>", "@2", "Cmaj7", "</text_span>",
        "4c", "4d", "4e",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "Blüm", "@1", "lyr-end", "lein", "@2", "blüht", "</text_span>",
        "bar",
    ]

    # Also verify is_handwritten=True forces PaddleOCR-VL escalation even when Tier-1 conf is high (0.92)
    vl_hw = _SpyPaddleOCRVL([("Andante", 0.96)])
    t1_hi = MockOCRBackend([("Andnte", 0.92)], name="t1_hi")
    hybrid_hw = ob.HybridOCRBackend(tier1=t1_hi, tier2=vl_hw, enable_tier2=True, escalate_thresh=0.70)
    hw_txt, hw_conf = hybrid_hw.recognize_crop(_render_text_crop("Andante"), is_handwritten=True)
    assert hw_txt == "Andante" and hw_conf == pytest.approx(0.96)
    assert vl_hw.calls == 1
    assert hybrid_hw.tier2_escalations == 1


# ---------------------------------------------------------------------------
# Scout 4/6 Speedup & Circuit Breaker Tests
# ---------------------------------------------------------------------------


def test_paddleocr_vl_no_online_retry_on_import_error(monkeypatch):
    """_get_or_create_paddleocr_vl re-raises immediately on ImportError or missing-package error
    without retrying HF Hub online.
    """
    import types

    call_count = {"n": 0}

    class _FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            call_count["n"] += 1
            raise ImportError(
                "This modeling file requires the following packages that were not found in your environment: einops"
            )

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            raise AssertionError("Should not reach model load after ImportError")

    fake_transformers = types.SimpleNamespace(
        AutoProcessor=_FakeAutoProcessor,
        AutoModelForImageTextToText=_FakeModelCls,
        AutoModelForCausalLM=_FakeModelCls,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(ob, "_has_local_hf_cache", lambda _mid: True)
    ob._PADDLEOCR_VL_MODELS.clear()

    with pytest.raises(ImportError, match="requires the following packages"):
        ob._get_or_create_paddleocr_vl(
            "fake-org/paddleocr-vl-missing-dep",
            "cpu",
            local_files_only=False,
        )
    # Must NOT retry online!
    assert call_count["n"] == 1


def test_hybrid_circuit_breaker_import_error_and_consecutive_failures(caplog):
    """HybridOCRBackend disables Tier-2 immediately on ImportError/missing-dep or after >=3
    consecutive failures with 0 successes, logging a warning once and costing 0 calls thereafter.
    """
    import logging

    inked = _render_text_crop("Allegro", font_size=28, pad=10)

    # 1. Immediate trip on ImportError
    class _ImportErrTier2:
        name = "import_err_t2"

        def __init__(self) -> None:
            self.calls = 0

        def recognize_crop(self, crop_rgb):
            self.calls += 1
            raise ImportError("No module named 'einops'")

        def recognize_batch(self, crops_rgb):
            return [self.recognize_crop(c) for c in crops_rgb]

    t1 = MockOCRBackend([("Alegro", 0.40)], name="t1")
    t2_imp = _ImportErrTier2()
    hybrid_imp = ob.HybridOCRBackend(tier1=t1, tier2=t2_imp, escalate_thresh=0.70)
    with caplog.at_level(logging.WARNING, logger="ocr_bridge"):
        for _ in range(5):
            txt, conf = hybrid_imp.recognize_crop(inked, is_handwritten=False)
            assert txt == "Alegro" and conf == pytest.approx(0.40)

    assert hybrid_imp._tier2_disabled is True
    assert t2_imp.calls == 1
    assert hybrid_imp.tier2_escalations == 1
    assert hybrid_imp.tier2_fallbacks == 1
    warn_msgs = [r.message for r in caplog.records if "Disabling Tier-2 OCR backend" in r.message]
    assert len(warn_msgs) == 1

    # 2. Trip after >= 3 consecutive generic failures with 0 successes
    caplog.clear()
    t2_fail = FailingOCRBackend()
    hybrid_fail = ob.HybridOCRBackend(tier1=t1, tier2=t2_fail, escalate_thresh=0.70)
    with caplog.at_level(logging.WARNING, logger="ocr_bridge"):
        for _ in range(6):
            hybrid_fail.recognize_crop(inked, is_handwritten=False)

    assert hybrid_fail._tier2_disabled is True
    assert hybrid_fail._tier2_consec_failures == 3
    assert hybrid_fail._tier2_successes == 0
    assert t2_fail.calls == 3
    assert hybrid_fail.tier2_escalations == 3
    assert hybrid_fail.tier2_fallbacks == 3
    warn_msgs2 = [r.message for r in caplog.records if "Disabling Tier-2 OCR backend" in r.message]
    assert len(warn_msgs2) == 1


def test_refine_max_tier2_crops_cap_and_skip_1char_dir_sticking():
    """refine_bekern_with_ocr caps Tier-2 escalations at max_tier2_crops_per_page and skips
    degenerate 1-char <dir> sticking tokens (L/R/a/F) so percussion pages don't spam Tier-2.
    """
    H, W = 400, 800
    page = np.full((H, W, 3), 255, dtype=np.uint8)
    # Paint ink-on-white strokes across the middle band so every crop passes _has_ink
    page[80:360:4, 40:760, :] = 20

    class _EmptyPageDetTier1:
        name = "mock_empty_t1"

        def detect_and_recognize_page(self, _img):
            return []

        def recognize_crop(self, _crop):
            return ("", 0.0)

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    t2 = MockOCRBackend([("dolce", 0.93)], name="mock_t2")
    hybrid = ob.HybridOCRBackend(tier1=_EmptyPageDetTier1(), tier2=t2, escalate_thresh=0.70)

    # Build 4 degenerate 1-char <dir> sticking tokens + 5 real multi-char <dir> tokens
    tokens: List[str] = ["<sys>", "clef-G2"]
    regions: List[Dict[str, object]] = []
    span_idx = 0
    for ch in ("L", "R", "a", "F"):
        tokens.extend(["<dir>", f"@{span_idx}", ch, "</text_span>"])
        regions.append(
            {
                "span_idx": span_idx,
                "cls": "verbal_directive_comment",
                "bbox": [0.10 + 0.05 * span_idx, 0.25, 0.14 + 0.05 * span_idx, 0.32],
            }
        )
        span_idx += 1

    for k in range(5):
        tokens.extend(["<dir>", f"@{span_idx}", f"espr{k}", "</text_span>"])
        regions.append(
            {
                "span_idx": span_idx,
                "cls": "verbal_directive_comment",
                "bbox": [0.10 + 0.12 * k, 0.45, 0.20 + 0.12 * k, 0.55],
            }
        )
        span_idx += 1
    tokens.extend(["4c", "bar"])

    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        page,
        regions,
        hybrid,
        conf_thresh=0.65,
        is_handwritten=False,
        max_tier2_crops_per_page=3,
    )
    # 4 sticking 1-char <dir> spans skipped completely; 5 multi-char <dir> spans capped at 3!
    assert t2.calls == 3
    assert hybrid.tier2_escalations == 3
    assert stats["ocr_spans_replaced"] == 3
    # Sticking tokens preserved untouched
    for ch in ("L", "R", "a", "F"):
        assert ch in refined


def test_paddleocr_vl_generate_uses_kv_cache_and_compact_default_max_new_tokens(monkeypatch):
    """PaddleOCRVLBackend defaults to max_new_tokens=24 and passes use_cache=True to model.generate."""
    import torch

    vl = ob.PaddleOCRVLBackend(device="cpu")
    assert vl.max_new_tokens == 24

    captured_kwargs: Dict[str, object] = {}

    class _DummyProcessor:
        def __call__(self, text, images, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 2]])}

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["Allegro"]

    class _DummyModel:
        def generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return type(
                "_Out",
                (),
                {
                    "sequences": torch.tensor([[1, 2, 3, 4]]),
                    "scores": (torch.tensor([[0.0, 5.0]]),),
                },
            )()

    monkeypatch.setattr(
        ob,
        "_get_or_create_paddleocr_vl",
        lambda *a, **kw: (_DummyProcessor(), _DummyModel()),
    )

    inked = _render_text_crop("Allegro", font_size=28, pad=10)
    txt, conf = vl.recognize_crop(inked)
    assert txt == "Allegro" and conf > 0.9
    assert captured_kwargs.get("use_cache") is True
    assert captured_kwargs.get("max_new_tokens") == 24

    # Explicit override (e.g. 32 for <sys_lyr>)
    vl.recognize_crop(inked, max_new_tokens=32)
    assert captured_kwargs.get("max_new_tokens") == 32


# ---------------------------------------------------------------------------
# Scout 3: Intra-Bar X-to-Onset Mapping & Multi-Staff Vertical Routing Tests
# ---------------------------------------------------------------------------


def _draw_five_line_staff(page: np.ndarray, y_center_frac: float, *, x0_frac: float = 0.08, x1_frac: float = 0.94, spacing_px: int = 4) -> None:
    h_img, w_img = page.shape[:2]
    x0 = max(0, int(round(x0_frac * w_img)))
    x1 = min(w_img, int(round(x1_frac * w_img)))
    yc = int(round(y_center_frac * h_img))
    for k in (-2, -1, 0, 1, 2):
        y = max(0, min(h_img - 1, yc + k * spacing_px))
        page[y : y + 1, x0:x1, :] = 15


def test_intra_bar_x_to_onset_mapping_multi_onset_and_collision_fix():
    """Proportional intra-bar x-to-onset mapping places mid-bar chords/directives at their
    actual musical beats rather than snapping to beat 0, and separates colliding @nidx spans.
    """
    tokens = [
        "<schema:full>",
        "<sys>",
        "<part>", "<part_name>", "Lead", "</text_span>",
        "<staff-def>", "clef-G-2", "key+0", "time-4-4",
        # Measure 0: 4 quarter notes (@0..@3 at beats 0, 1, 2, 3)
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        # Measure 1: 4 quarter notes (@4..@7 at beats 0, 1, 2, 3)
        "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
        # Colliding <harm> both snapped to @0 in m0, and <dir> snapped to @4 (beat 0) in m1
        "<harm>", "@0", "Dm", "</text_span>",
        "<harm>", "@0", "G", "</text_span>",
        "<dir>", "@4", "rit", "</text_span>",
    ]
    geoms = ob._parse_bekern_systems_geometry(
        tokens,
        measure_x_bounds_by_sys={0: [(0.10, 0.50), (0.50, 0.90)]},
    )
    g0 = geoms[0]
    assert g0.n_measures == 2
    assert len(g0.notes) == 8

    # Direct map_box_x_to_note_anchor checks across beats 0, 2, 3
    n_b0 = ob.map_box_x_to_note_anchor(
        [0.12, 0.08, 0.16, 0.14], g0.notes, g0.measure_x_bounds, g0.measure_durations, prefer_center=True
    )
    n_b2 = ob.map_box_x_to_note_anchor(
        [0.29, 0.08, 0.33, 0.14], g0.notes, g0.measure_x_bounds, g0.measure_durations, prefer_center=True
    )
    n_b3 = ob.map_box_x_to_note_anchor(
        [0.78, 0.25, 0.85, 0.31], g0.notes, g0.measure_x_bounds, g0.measure_durations, prefer_center=False
    )
    assert n_b0 is not None and (n_b0.nidx, n_b0.meas_idx, n_b0.onset_beats) == (0, 0, 0.0)
    assert n_b2 is not None and (n_b2.nidx, n_b2.meas_idx, n_b2.onset_beats) == (2, 0, 2.0)
    assert n_b3 is not None and (n_b3.nidx, n_b3.meas_idx, n_b3.onset_beats) == (7, 1, 3.0)

    # End-to-end refine_bekern_with_ocr with page_det un-collides @0/@0 -> @0/@2 and moves @4 -> @7
    page = np.full((300, 800, 3), 255, dtype=np.uint8)

    class _MultiOnsetPageDetBackend:
        name = "mock_multi_onset"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.12, 0.08, 0.16, 0.14], "text": "Dm7", "conf": 0.96},
                {"bbox": [0.29, 0.08, 0.33, 0.14], "text": "G7", "conf": 0.95},
                {"bbox": [0.78, 0.26, 0.86, 0.32], "text": "rit.", "conf": 0.94},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    regions = [
        {"span_idx": 0, "cls": "part_label", "bbox": [0.01, 0.15, 0.08, 0.25], "musical_anchor": {"system_index": 0}},
        {"span_idx": 1, "cls": "chord_symbol", "bbox": [0.10, 0.07, 0.19, 0.15], "musical_anchor": {"system_index": 0, "tag": "<harm>"}},
        {"span_idx": 2, "cls": "chord_symbol", "bbox": [0.26, 0.07, 0.36, 0.15], "musical_anchor": {"system_index": 0, "tag": "<harm>"}},
        {"span_idx": 3, "cls": "verbal_directive_comment", "bbox": [0.76, 0.24, 0.88, 0.34], "musical_anchor": {"system_index": 0, "tag": "<dir>"}},
    ]
    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        page,
        regions,
        _MultiOnsetPageDetBackend(),
        conf_thresh=0.65,
        measure_x_bounds_by_sys={0: [(0.10, 0.50), (0.50, 0.90)]},
    )
    assert stats["ocr_spans_replaced"] == 3
    assert stats["ocr_spans_reanchored"] == 2
    assert refined[refined.index("<harm>") : refined.index("<harm>") + 4] == ["<harm>", "@0", "Dm7", "</text_span>"]
    second_harm_idx = refined.index("<harm>", refined.index("<harm>") + 1)
    assert refined[second_harm_idx : second_harm_idx + 4] == ["<harm>", "@2", "G7", "</text_span>"]
    dir_idx = refined.index("<dir>")
    assert refined[dir_idx : dir_idx + 4] == ["<dir>", "@7", "rit.", "</text_span>"]


def test_vocal_vs_piano_staff_routing_lyrics_and_grand_staff_directives():
    """Voice+Piano 3-staff score routes lyrics below Voice strictly to staff 0 (never Piano),
    tempo/reh above Voice to staff 0, and grand-staff dynamics between Piano RH/LH to staff 1/2.
    """
    # Direct route_box_to_staff geometric contract on Voice (0) + Piano RH/LH (1, 2)
    staff_bands = [(0.16, 0.22), (0.38, 0.44), (0.54, 0.60)]
    staff_to_part = {0: 0, 1: 1, 2: 1}

    # Above Voice -> staff 0
    assert ob.route_box_to_staff([0.15, 0.08, 0.32, 0.13], "<tempo>", staff_bands, staff_to_part=staff_to_part) == 0
    assert ob.route_box_to_staff([0.12, 0.10, 0.16, 0.14], "<reh>", staff_bands, staff_to_part=staff_to_part) == 0
    assert ob.route_box_to_staff([0.20, 0.11, 0.35, 0.15], "<dir>", staff_bands, staff_to_part=staff_to_part) == 0
    # Below Voice (between Voice=0.19 and Piano RH=0.41) -> staff 0 (Voice!)
    assert ob.route_box_to_staff([0.15, 0.25, 0.85, 0.30], "<sys_lyr>", staff_bands, staff_to_part=staff_to_part) == 0
    # Grand-staff centered dynamic between Piano RH (0.41) and Piano LH (0.57) -> staff 1 (Piano RH)
    assert ob.route_box_to_staff([0.30, 0.47, 0.42, 0.51], "<dir>", staff_bands, staff_to_part=staff_to_part) == 1
    # Grand-staff lower-hugging directive close to Piano LH -> staff 2 (Piano LH)
    assert ob.route_box_to_staff([0.40, 0.52, 0.55, 0.56], "<dir>", staff_bands, staff_to_part=staff_to_part) == 2

    # End-to-end refine_bekern_with_ocr on synthetic Vocal+Piano image with real drawn staves:
    # OMR mistakenly anchored <sys_lyr> onto Piano RH (@0..@2) instead of Voice (@3..@5? Wait:
    # put Voice bar-rest in m0 so Piano gets @0..@3 in m0, and Voice sings @4..@6 in m1,
    # while OMR mistakenly anchored <sys_lyr> to Piano @0, @1, @2!).
    H, W = 500, 900
    page = np.full((H, W, 3), 255, dtype=np.uint8)
    _draw_five_line_staff(page, 0.18, spacing_px=4)  # Voice (staff 0)
    _draw_five_line_staff(page, 0.42, spacing_px=4)  # Piano RH (staff 1)
    _draw_five_line_staff(page, 0.58, spacing_px=4)  # Piano LH (staff 2)

    # Render spaced lyrics directly below Voice staff 0 (y ~= 0.25..0.32)
    pil_page = Image.fromarray(page)
    draw = ImageDraw.Draw(pil_page)
    font = _load_font(30)
    draw.text((480, 122), "Am", fill=(15, 15, 15), font=font)
    draw.text((620, 122), "Bru", fill=(15, 15, 15), font=font)
    draw.text((750, 122), "nnen", fill=(15, 15, 15), font=font)
    page = np.asarray(pil_page, dtype=np.uint8)

    tokens = [
        "<schema:full>",
        "<sys>",
        "<part>", "<part_name>", "Voice", "</text_span>",
        "<staff-def>", "clef-G-2", "time-3-4",
        "<part>", "<part_name>", "Piano", "</text_span>",
        "<staff-def>", "clef-G-2", "time-3-4",
        "<staff-def>", "clef-F-4", "time-3-4",
        # Measure 0: Voice rests, Piano plays @0..@3
        "bar-rest",
        "<staff>", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4",
        "<staff>", "half", "C", "2", "dot", "bar",
        # Measure 1: Voice sings @4, @5, @6; Piano plays @7..@9
        "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4",
        "<staff>", "quarter", "G", "4", "quarter", "E", "4",
        "<staff>", "half", "G", "2", "dot", "bar",
        # OMR mistakenly anchored lyrics onto Piano @0, @1, @2 instead of Voice @4, @5, @6!
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "@2", "</text_span>",
        # Grand-staff <dir> mistakenly anchored to Voice @4 while its box is between Piano RH & LH
        "<dir>", "@4", "dolc", "</text_span>",
    ]

    class _VocalPianoBackend:
        name = "mock_vocal_piano"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.53, 0.24, 0.59, 0.31], "text": "Am", "conf": 0.96},
                {"bbox": [0.68, 0.24, 0.87, 0.31], "text": "Bru-nnen", "conf": 0.96},
                # Grand-staff directive centered between Piano RH (0.42) and Piano LH (0.58)
                {"bbox": [0.50, 0.48, 0.62, 0.52], "text": "dolce", "conf": 0.95},
            ]

        def recognize_crop(self, crop):
            # Recognize lyric corridor strip when lyric_ocr_stitch crops it
            return ("Am Bru nnen", 0.95)

        def recognize_batch(self, crops):
            return [self.recognize_crop(c) for c in crops]

    regions = [
        {"span_idx": 0, "cls": "part_label", "bbox": [0.01, 0.14, 0.08, 0.22], "musical_anchor": {"system_index": 0}},
        {"span_idx": 1, "cls": "part_label", "bbox": [0.01, 0.38, 0.08, 0.62], "musical_anchor": {"system_index": 0}},
        {"span_idx": 2, "cls": "lyric_block", "bbox": [0.46, 0.22, 0.92, 0.33], "musical_anchor": {"system_index": 0, "verse": 1}},
        {"span_idx": 3, "cls": "verbal_directive_comment", "bbox": [0.46, 0.46, 0.66, 0.54], "musical_anchor": {"system_index": 0, "tag": "<dir>"}},
    ]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        page,
        regions,
        _VocalPianoBackend(),
        conf_thresh=0.65,
        sys_y_norms=[(0.14, 0.62)],
    )
    assert stats["ocr_lyric_staff_rerouted"] == 1
    assert stats["ocr_spans_reanchored"] == 2
    lyr_idx = refined.index("<sys_lyr>")
    lyr_end = refined.index("</text_span>", lyr_idx)
    lyr_span = refined[lyr_idx : lyr_end + 1]
    # Must be rerouted onto Voice notes @4, @5, @6 (NOT Piano @0, @1, @2)!
    assert [t for t in lyr_span if t.startswith("@")] == ["@4", "@5", "@6"]
    assert "Am" in lyr_span and "Bru" in lyr_span and "nnen" in lyr_span
    # Grand-staff <dir> between Piano RH & LH must route to Piano RH (@0 or @7, NOT Voice @4)!
    dir_idx = refined.index("<dir>")
    dir_anchor = int(refined[dir_idx + 1][1:])
    geoms = ob._parse_bekern_systems_geometry(tokens)
    assert geoms[0].note_by_nidx[dir_anchor].staff_idx == 1
    assert refined[dir_idx + 2] == "dolce"


def test_intra_bar_and_staff_routing_edge_cases():
    """Edge cases: single-bar systems, empty/bar-rest bars, and 2-staff grand staff."""
    # 1. Single-bar system (M == 1) proportional mapping across beats 0..3
    single_bar_tokens = [
        "<schema:full>", "<sys>", "<part>", "<staff-def>", "clef-G-2", "time-4-4",
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    g_single = ob._parse_bekern_systems_geometry(single_bar_tokens)[0]
    assert g_single.n_measures == 1
    assert g_single.measure_x_bounds == [(0.08, 0.96)]
    n0 = ob.map_box_x_to_note_anchor([0.14, 0.1, 0.20, 0.15], g_single.notes, g_single.measure_x_bounds, g_single.measure_durations)
    n2 = ob.map_box_x_to_note_anchor([0.54, 0.1, 0.60, 0.15], g_single.notes, g_single.measure_x_bounds, g_single.measure_durations)
    assert n0 is not None and n0.nidx == 0 and n0.onset_beats == 0.0
    assert n2 is not None and n2.nidx == 2 and n2.onset_beats == 2.0

    # 2. Empty / bar-rest middle bar preserves proportional measure x-bounds & gracefully falls back
    empty_mid_tokens = [
        "<schema:full>", "<sys>", "<part>", "<staff-def>", "clef-G-2", "time-4-4",
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "bar-rest", "bar",
        "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
    ]
    g_emp = ob._parse_bekern_systems_geometry(empty_mid_tokens)[0]
    assert g_emp.n_measures == 3
    m0_w = g_emp.measure_x_bounds[0][1] - g_emp.measure_x_bounds[0][0]
    m1_w = g_emp.measure_x_bounds[1][1] - g_emp.measure_x_bounds[1][0]
    m2_w = g_emp.measure_x_bounds[2][1] - g_emp.measure_x_bounds[2][0]
    assert m1_w > 0.15  # Empty bar-rest measure preserves non-trivial width!
    assert m2_w > m0_w * 0.7
    # Box landing inside empty middle bar gracefully falls back to nearest pitched note without crashing
    n_empty_fb = ob.map_box_x_to_note_anchor(
        [0.50, 0.1, 0.56, 0.15], g_emp.notes, g_emp.measure_x_bounds, g_emp.measure_durations
    )
    assert n_empty_fb is not None and n_empty_fb.nidx in (3, 4)

    # 3. 2-staff grand staff (Piano solo: staff 0 & staff 1 share part 0)
    grand_bands = [(0.20, 0.28), (0.42, 0.50)]
    grand_map = {0: 0, 1: 0}
    # Centered inter-staff dynamic -> upper staff 0 (canonical grand-staff owner)
    assert ob.route_box_to_staff([0.30, 0.33, 0.40, 0.37], "<dir>", grand_bands, staff_to_part=grand_map) == 0
    # Lower-hugging dynamic near staff 1 -> lower staff 1
    assert ob.route_box_to_staff([0.30, 0.40, 0.40, 0.44], "<dir>", grand_bands, staff_to_part=grand_map) == 1
    # Chord symbol above staff 0 -> staff 0
    assert ob.route_box_to_staff([0.30, 0.12, 0.38, 0.17], "<harm>", grand_bands, staff_to_part=grand_map) == 0

    # 4. _reanchor_lyric_span_body never collapses multiple syllables onto @0 when OMR has excess slots
    body_excess = ["v=1", "@0", "Am", "@1", "Bru", "@2", "nnen", "@3", "vor", "@4", "@5", "@6"]
    target_notes_3 = [
        ob._NoteEvent(nidx=10, sys_idx=0, meas_idx=0, staff_idx=0, part_idx=0, onset_beats=0.0, dur_beats=1.0, x_norm=0.20),
        ob._NoteEvent(nidx=11, sys_idx=0, meas_idx=0, staff_idx=0, part_idx=0, onset_beats=1.0, dur_beats=1.0, x_norm=0.45),
        ob._NoteEvent(nidx=12, sys_idx=0, meas_idx=0, staff_idx=0, part_idx=0, onset_beats=2.0, dur_beats=1.0, x_norm=0.70),
    ]
    reanchored = ob._reanchor_lyric_span_body(body_excess, target_notes_3, syllable_x_norms=[0.18, 0.44, 0.69])
    assert reanchored is not None
    assert [t for t in reanchored if t.startswith("@")] == ["@10", "@11", "@12"]
    assert [t for t in reanchored if not t.startswith("@") and t != "v=1"] == ["Am", "Bru", "nnen"]


def test_tempo_corridor_y0_zero_fallback_recovers_top_margin_tempo():
    """Scout 4 Finding #2(b): When sys_y_norms falls back to uniform [[0.0, 0.245], ...],
    synthetic tempo_prose must expand downward into the top margin above system 0 (never
    collapsing to a 0.015 desk-border sliver), and collapsed [0.06, 0.0, 0.40, 0.015]
    regions passed directly into refine_bekern_with_ocr still recover the tempo at y~=0.14
    while excluding page-top titles at y < 0.10.
    """
    import ocr_regions

    uniform_bands = [[0.0, 0.245], [0.245, 0.49], [0.49, 0.735], [0.735, 0.98]]
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<tempo>", "@0", "Moderato", "</text_span>",
    ]

    # 1. ocr_regions synthetic corridor generation avoids [0.06, 0.0, 0.40, 0.015] collapse
    synth_regions = ocr_regions.emit_ocr_regions(
        [], tokens=tokens, ca_xy_stats=None, sys_y_norms=uniform_bands
    )
    tempo_reg = next(r for r in synth_regions if r["cls"] == "tempo_prose")
    assert tempo_reg["bbox"][1] == pytest.approx(0.0)
    assert tempo_reg["bbox"][3] >= 0.18

    # 2. Both synthesized regions AND legacy collapsed [0.06, 0.0, 0.40, 0.015] recover "Allegro"
    class _TopMarginPageDetBackend:
        name = "mock_top_margin_pagedet"

        def detect_and_recognize_page(self, _img):
            return [
                # Page-top title inside y < 0.10 -> MUST stay excluded!
                {"bbox": [0.18, 0.03, 0.55, 0.07], "text": "Der Lindenbaum", "conf": 0.99},
                # Actual tempo marking at y ~= 0.14 -> MUST match!
                {"bbox": [0.14, 0.13, 0.30, 0.16], "text": "Allegro", "conf": 0.95},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    for regions_in in (
        synth_regions,
        [
            {
                "cls": "tempo_prose",
                "bbox": [0.06, 0.0, 0.40, 0.015],
                "conf": 0.90,
                "is_dummy_bbox": False,
                "musical_anchor": {"span_index": 0, "system_index": 0, "tag": "<tempo>"},
            }
        ],
    ):
        refined, stats = ob.refine_bekern_with_ocr(
            tokens,
            img,
            regions_in,
            _TopMarginPageDetBackend(),
            conf_thresh=0.65,
            use_page_det=True,
            sys_y_norms=uniform_bands,
        )
        assert stats["ocr_spans_replaced"] == 1
        assert stats["ocr_spans_kept_omr"] == 0
        assert "<tempo>" in refined
        assert refined[refined.index("<tempo>") + 2] == "Allegro"
        assert "Der Lindenbaum" not in refined


def test_lyric_corridor_expanded_sys_band_recovers_tilted_shifted_lyrics():
    """Scout 4 Finding #2(a): When a synthetic lyric_block box ([0.05, 0.537, 0.96, 0.595]
    from uniform sys_y_norms) yields 0 OCR hits, ocr_bridge expands against the system
    band [y0, y1] +- 0.05 using already-computed page_dets to recover tilted/shifted
    vocal lyrics while ignoring left part labels, page titles, and stray dynamics.
    """
    uniform_bands = [[0.0, 0.245], [0.245, 0.49], [0.49, 0.735], [0.735, 0.98]]
    tokens = [
        "<schema:full>",
        "<sys>", "clef-G-2", "quarter", "C", "4", "bar",
        "<sys>", "clef-G-2", "quarter", "D", "4", "bar",
        "<sys>",
        "clef-G-2", "quarter", "E", "4", "quarter", "F", "4", "quarter", "G", "4", "quarter", "A", "4",
        "<staff>", "clef-G-2", "quarter", "C", "4",
        "<staff>", "clef-F-4", "quarter", "C", "3",
        "bar",
        "<sys_lyr>", "v=1", "@0", "@1", "@2", "@3", "</text_span>",
        "<sys>", "clef-G-2", "quarter", "B", "4", "bar",
    ]
    regions = [
        {
            "cls": "lyric_block",
            "bbox": [0.05, 0.537, 0.96, 0.595],
            "conf": 0.90,
            "is_dummy_bbox": False,
            "musical_anchor": {
                "span_index": 0,
                "system_index": 2,
                "staff_index": 0,
                "verse": 1,
                "syllables": [
                    {"note_index": 0, "x_norm": 0.20, "syllable_affix": "single"},
                    {"note_index": 1, "x_norm": 0.40, "syllable_affix": "begin"},
                    {"note_index": 2, "x_norm": 0.60, "syllable_affix": "end"},
                    {"note_index": 3, "x_norm": 0.80, "syllable_affix": "single"},
                ],
            },
        }
    ]

    det_calls = 0

    class _TiltedLyricPageDetBackend:
        name = "mock_tilted_lyric_pagedet"

        def detect_and_recognize_page(self, _img):
            nonlocal det_calls
            det_calls += 1
            return [
                # Left-margin part label inside sys 2 band -> MUST NOT be absorbed as lyrics
                {"bbox": [0.02, 0.46, 0.12, 0.49], "text": "Singstimme", "conf": 0.98},
                # Tilted vocal lyric line shifted upward to y ~= 0.44..0.52 (outside [0.537, 0.595])
                {"bbox": [0.16, 0.445, 0.24, 0.465], "text": "Am", "conf": 0.95},
                {"bbox": [0.34, 0.465, 0.52, 0.485], "text": "Brun-nen", "conf": 0.94},
                {"bbox": [0.74, 0.495, 0.84, 0.515], "text": "vor", "conf": 0.95},
                # Stray dynamic inside expanded sys 2 band (outside tight [0.537, 0.595]) -> MUST lose to full lyric row
                {"bbox": [0.22, 0.615, 0.25, 0.635], "text": "pp", "conf": 0.97},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        img,
        regions,
        _TiltedLyricPageDetBackend(),
        conf_thresh=0.65,
        use_page_det=True,
        sys_y_norms=uniform_bands,
    )
    assert det_calls == 1
    assert stats["ocr_spans_replaced"] == 1
    assert stats["ocr_lyric_spans_omitted"] == 0
    lyr_idx = refined.index("<sys_lyr>")
    lyr_end = refined.index("</text_span>", lyr_idx)
    lyr_body = refined[lyr_idx + 1 : lyr_end]
    assert "Singstimme" not in lyr_body
    assert "pp" not in lyr_body
    assert "Am" in lyr_body and "Brun" in lyr_body and "nen" in lyr_body and "vor" in lyr_body
    assert [t for t in lyr_body if t.startswith("@")] == ["@0", "@1", "@2", "@3"]


def test_dir_rejects_closed_set_dynamics_in_page_det_and_crop_rec():
    """Closed-set dynamics (p, f, pp, ff, mf, mp, sfz, fp, etc.) resolve natively in bekern
    and must never be injected into <dir> spans via OCR (neither page_det nor crop_rec).
    """
    dynamics = ("p", "f", "pp", "ff", "mf", "mp", "sfz", "fp")
    for dyn in dynamics:
        assert ob.validate_ocr_text_for_tag("<dir>", dyn) is False, dyn

    img = np.full((240, 480, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<dir>", "@0", "dolc", "</text_span>",
        "<dir>", "@1", "espr", "</text_span>",
    ]
    regions = [
        {"span_idx": 0, "cls": "verbal_directive_comment", "bbox": [0.15, 0.25, 0.30, 0.35]},
        {"span_idx": 1, "cls": "verbal_directive_comment", "bbox": [0.45, 0.25, 0.65, 0.35]},
    ]

    # 1. crop_rec mode: closed-set dynamics rejected by validator; real directive accepted
    crop_backend = MockOCRBackend([("pp", 0.99), ("dolce", 0.95)])
    refined_crop, stats_crop = ob.refine_bekern_with_ocr(
        tokens, img, regions, crop_backend, conf_thresh=0.65
    )
    assert stats_crop["ocr_mode"] == "crop_rec"
    assert stats_crop["ocr_spans_rejected_validator"] == 1
    assert stats_crop["ocr_spans_replaced"] == 1
    assert stats_crop["ocr_spans_kept_omr"] == 1
    assert "pp" not in refined_crop
    assert "dolc" in refined_crop and "dolce" in refined_crop

    # 2. page_det mode: page_det boxes containing "p" / "f" / "sfz" must not match <dir>
    class _DynamicsPageDetBackend:
        name = "mock_dyn_pagedet"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.18, 0.27, 0.24, 0.33], "text": "p", "conf": 0.99},
                {"bbox": [0.25, 0.27, 0.29, 0.33], "text": "f", "conf": 0.99},
                {"bbox": [0.48, 0.27, 0.56, 0.33], "text": "sfz", "conf": 0.99},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined_pd, stats_pd = ob.refine_bekern_with_ocr(
        tokens, img, regions, _DynamicsPageDetBackend(), conf_thresh=0.65, use_page_det=True
    )
    assert stats_pd["ocr_mode"] == "page_det"
    assert stats_pd["ocr_spans_replaced"] == 0
    assert stats_pd["ocr_spans_kept_omr"] == 0
    assert stats_pd["ocr_prose_spans_omitted"] == 2
    for bad_tok in ("p", "f", "sfz", "dolc", "espr"):
        assert bad_tok not in refined_pd


def test_multiverse_sys_lyr_respects_used_det_indices_without_duplicate_line():
    """Two <sys_lyr> verses on the same system must never reuse the same page_det line."""
    # Direct _match_page_det_for_span check: claimed det indices are excluded on second call
    page_dets_single = [
        {"bbox": [0.15, 0.42, 0.35, 0.46], "text": "Freu-de", "conf": 0.96},
        {"bbox": [0.45, 0.42, 0.65, 0.46], "text": "schö-ner", "conf": 0.95},
    ]
    reg_v1 = {
        "cls": "lyric_block",
        "bbox": [0.10, 0.40, 0.85, 0.52],
        "musical_anchor": {"system_index": 0, "verse": 1},
    }
    reg_v2 = {
        "cls": "lyric_block",
        "bbox": [0.10, 0.40, 0.85, 0.52],
        "musical_anchor": {"system_index": 0, "verse": 2},
    }
    used: set = set()
    m1 = ob._match_page_det_for_span(
        "<sys_lyr>",
        reg_v1,
        page_dets_single,
        sys_idx=0,
        conf_thresh=0.65,
        used_det_indices=used,
    )
    assert m1 is not None and m1[0] == "Freu-de schö-ner"
    used.update(m1[2])

    m2 = ob._match_page_det_for_span(
        "<sys_lyr>",
        reg_v2,
        page_dets_single,
        sys_idx=0,
        conf_thresh=0.65,
        used_det_indices=used,
    )
    assert m2 is None

    # End-to-end refine_bekern_with_ocr with 2 verses on system 0:
    # Case A: only 1 lyric row detected -> v=1 gets it, v=2 is cleanly omitted (never duplicates v=1)
    img = np.full((300, 600, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "@2", "lyr-beg", "@3", "lyr-end", "</text_span>",
        "<sys_lyr>", "v=2", "@0", "lyr-beg", "@1", "lyr-end", "@2", "lyr-beg", "@3", "lyr-end", "</text_span>",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.10, 0.40, 0.85, 0.52],
            "musical_anchor": {"system_index": 0, "verse": 1},
        },
        {
            "span_idx": 1,
            "cls": "lyric_block",
            "bbox": [0.10, 0.40, 0.85, 0.52],
            "musical_anchor": {"system_index": 0, "verse": 2},
        },
    ]

    class _SingleRowLyricPageDetBackend:
        name = "mock_single_row_lyr"

        def detect_and_recognize_page(self, _img):
            return list(page_dets_single)

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined_1, stats_1 = ob.refine_bekern_with_ocr(
        tokens, img, regions, _SingleRowLyricPageDetBackend(), conf_thresh=0.65, use_page_det=True
    )
    assert stats_1["ocr_spans_replaced"] == 1
    assert stats_1["ocr_lyric_spans_omitted"] == 1
    v1_idx = refined_1.index("<sys_lyr>")
    v1_end = refined_1.index("</text_span>", v1_idx)
    v2_idx = refined_1.index("<sys_lyr>", v1_end)
    v2_end = refined_1.index("</text_span>", v2_idx)
    assert refined_1[v1_idx : v1_end + 1] == [
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "Freu", "@1", "lyr-end", "de",
        "@2", "lyr-beg", "schö", "@3", "lyr-end", "ner", "</text_span>",
    ]
    assert refined_1[v2_idx : v2_end + 1] == [
        "<sys_lyr>", "v=2", "@0", "lyr-beg", "@1", "lyr-end", "@2", "lyr-beg", "@3", "lyr-end", "</text_span>",
    ]

    # Case B: 2 distinct lyric rows inside shared corridor -> v=1 and v=2 match distinct lines
    class _TwoRowLyricPageDetBackend:
        name = "mock_two_row_lyr"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.15, 0.41, 0.35, 0.44], "text": "Freu-de", "conf": 0.96},
                {"bbox": [0.45, 0.41, 0.65, 0.44], "text": "schö-ner", "conf": 0.95},
                {"bbox": [0.15, 0.47, 0.35, 0.50], "text": "Dei-ne", "conf": 0.94},
                {"bbox": [0.45, 0.47, 0.65, 0.50], "text": "Zau-ber", "conf": 0.94},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined_2, stats_2 = ob.refine_bekern_with_ocr(
        tokens, img, regions, _TwoRowLyricPageDetBackend(), conf_thresh=0.65, use_page_det=True
    )
    assert stats_2["ocr_spans_replaced"] == 2
    assert stats_2["ocr_lyric_spans_omitted"] == 0
    v1_idx2 = refined_2.index("<sys_lyr>")
    v1_end2 = refined_2.index("</text_span>", v1_idx2)
    v2_idx2 = refined_2.index("<sys_lyr>", v1_end2)
    v2_end2 = refined_2.index("</text_span>", v2_idx2)
    span_v1 = refined_2[v1_idx2 : v1_end2 + 1]
    span_v2 = refined_2[v2_idx2 : v2_end2 + 1]
    assert "Freu" in span_v1 and "schö" in span_v1
    assert "Dei" in span_v2 and "Zau" in span_v2
    assert span_v1[2:] != span_v2[2:]


def test_sys_lyr_page_det_excludes_measure_numbers_fretboard_glyphs_and_left_margin_labels():
    """<sys_lyr> page_det candidate selection (primary cands and expanded exp_cands) must
    exclude bare measure numbers ('22'), guitar-fretboard open/muted markers ('oo0', 'x0'),
    and left-margin part labels ('E.Pno', x0 < 0.08 and x1 < 0.16), while preserving normal
    vocal syllables (including single-letter words like 'I' or 'O').
    """
    reg_primary = {
        "cls": "lyric_block",
        "bbox": [0.02, 0.40, 0.90, 0.48],
        "musical_anchor": {"system_index": 0, "verse": 1},
    }
    primary_page_dets = [
        {"bbox": [0.01, 0.42, 0.07, 0.45], "text": "E.Pno", "conf": 0.98},
        {"bbox": [0.16, 0.42, 0.19, 0.45], "text": "I", "conf": 0.96},
        {"bbox": [0.22, 0.42, 0.26, 0.45], "text": "22", "conf": 0.99},
        {"bbox": [0.30, 0.42, 0.40, 0.45], "text": "sing", "conf": 0.95},
        {"bbox": [0.44, 0.42, 0.50, 0.45], "text": "oo0", "conf": 0.97},
        {"bbox": [0.54, 0.42, 0.60, 0.45], "text": "x0", "conf": 0.97},
        {"bbox": [0.64, 0.42, 0.72, 0.45], "text": "O", "conf": 0.94},
        {"bbox": [0.76, 0.42, 0.86, 0.45], "text": "love", "conf": 0.95},
    ]

    m_primary = ob._match_page_det_for_span(
        "<sys_lyr>",
        reg_primary,
        primary_page_dets,
        sys_idx=0,
        conf_thresh=0.65,
        used_det_indices=set(),
    )
    assert m_primary is not None
    assert m_primary[0] == "I sing O love"
    assert m_primary[2] == [1, 3, 6, 7]

    # Expanded sys_y_band fallback (exp_cands): primary corridor empty, artifacts + lyrics in band
    reg_exp = {
        "cls": "lyric_block",
        "bbox": [0.02, 0.44, 0.90, 0.48],
        "musical_anchor": {"system_index": 1, "verse": 1},
    }
    exp_page_dets = [
        {"bbox": [0.01, 0.34, 0.07, 0.37], "text": "E.Pno", "conf": 0.98},
        {"bbox": [0.18, 0.34, 0.22, 0.37], "text": "22", "conf": 0.99},
        {"bbox": [0.28, 0.34, 0.34, 0.37], "text": "oo0", "conf": 0.97},
        {"bbox": [0.38, 0.34, 0.44, 0.37], "text": "x0", "conf": 0.97},
        {"bbox": [0.50, 0.34, 0.62, 0.37], "text": "mel-o", "conf": 0.95},
        {"bbox": [0.68, 0.34, 0.78, 0.37], "text": "dy", "conf": 0.95},
    ]
    m_exp = ob._match_page_det_for_span(
        "<sys_lyr>",
        reg_exp,
        exp_page_dets,
        sys_idx=1,
        conf_thresh=0.65,
        used_det_indices=set(),
        sys_y_band=(0.30, 0.50),
    )
    assert m_exp is not None
    assert m_exp[0] == "mel-o dy"
    assert m_exp[2] == [4, 5]

    # End-to-end refine_bekern_with_ocr with only artifact detections -> cleanly omits text
    img = np.full((300, 600, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<sys_lyr>", "v=1", "@0", "@1", "</text_span>",
    ]
    regions = [
        {
            "span_idx": 0,
            "cls": "lyric_block",
            "bbox": [0.02, 0.40, 0.90, 0.48],
            "musical_anchor": {"system_index": 0, "verse": 1},
        }
    ]

    class _ArtifactOnlyPageDetBackend:
        name = "mock_artifact_only_pagedet"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.01, 0.42, 0.07, 0.45], "text": "E.Pno", "conf": 0.98},
                {"bbox": [0.22, 0.42, 0.26, 0.45], "text": "22", "conf": 0.99},
                {"bbox": [0.44, 0.42, 0.50, 0.45], "text": "oo0", "conf": 0.97},
                {"bbox": [0.54, 0.42, 0.60, 0.45], "text": "x0", "conf": 0.97},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens, img, regions, _ArtifactOnlyPageDetBackend(), conf_thresh=0.65, use_page_det=True
    )
    assert stats["ocr_mode"] == "page_det"
    assert stats["ocr_spans_replaced"] == 0
    assert stats["ocr_lyric_spans_omitted"] == 1
    assert refined == [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<sys_lyr>", "v=1", "@0", "@1", "</text_span>",
    ]


def test_refine_bekern_with_ocr_promotes_unanchored_prose_boxes_and_guards_untrained():
    """refine_bekern_with_ocr must wire promote_unanchored_prose_boxes with max_untrained_boxes=15 guard."""
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    sys_y_norms = [(0.18, 0.34), (0.58, 0.74)]

    class _PromoBackend:
        name = "mock_promo_crop"

        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0

        def recognize_crop(self, _crop):
            idx = min(self.calls, len(self._responses) - 1)
            self.calls += 1
            return self._responses[idx]

        def recognize_batch(self, crops):
            return [self.recognize_crop(c) for c in crops]

    # Case A: Existing <dir> span + 2 clean unanchored boxes + 1 overlapping box
    tokens_a = [
        "<schema:full>", "<sys>",
        "clef-G2", "time-4-4", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<dir>", "@0", "dolc", "</text_span>",
        "<sys>",
        "clef-G2", "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    regions_a = [
        {
            "cls": "verbal_directive_comment",
            "conf": 0.92,
            "bbox": [0.40, 0.35, 0.55, 0.41],
            "musical_anchor": {"span_index": 0, "system_index": 0, "tag": "<dir>"},
        },
        # Unanchored tempo above sys 0 -> promoted to <tempo> at end of sys 0
        {"cls": "tempo_prose", "conf": 0.91, "bbox": [0.12, 0.11, 0.35, 0.17], "orientation_deg": 0},
        # Unanchored reh above sys 1 -> promoted to <reh> at end of sys 1
        {"cls": "section_header", "conf": 0.86, "bbox": [0.48, 0.50, 0.56, 0.56], "orientation_deg": 0},
        # Unanchored overlapping existing <dir> -> skipped by IoU >= 0.35
        {"cls": "verbal_directive_comment", "conf": 0.95, "bbox": [0.40, 0.35, 0.55, 0.41], "orientation_deg": 0},
    ]
    backend_a = _PromoBackend([
        ("dolce", 0.96),            # existing <dir>
        ("Allegro moderato", 0.95), # promoted tempo
        ("B", 0.93),                # promoted reh
    ])
    refined_a, stats_a = ob.refine_bekern_with_ocr(
        tokens_a,
        img,
        regions_a,
        backend_a,
        sys_y_norms=sys_y_norms,
        prose_layout_trained=True,
    )
    assert stats_a["ocr_prose_boxes_promoted"] == 2
    assert backend_a.calls == 3
    sys2_idx = refined_a.index("<sys>", 2)
    assert "<tempo>" in refined_a[:sys2_idx]
    assert "Allegro" in refined_a[:sys2_idx] and "moderato" in refined_a[:sys2_idx]
    assert "<reh>" in refined_a[sys2_idx:]
    assert "B" in refined_a[sys2_idx:]

    # Case B: Zero existing refinable spans in tokens -> still promotes clean unanchored box (prose_layout_trained=None)
    tokens_b = ["<schema:full>", "<sys>", "clef-G2", "quarter", "C", "4", "bar"]
    regions_b = [{"cls": "tempo_prose", "conf": 0.90, "bbox": [0.12, 0.11, 0.35, 0.17], "orientation_deg": 0}]
    backend_b = _PromoBackend([("Andante", 0.94)])
    refined_b, stats_b = ob.refine_bekern_with_ocr(
        tokens_b,
        img,
        regions_b,
        backend_b,
        sys_y_norms=[(0.22, 0.42)],
        prose_layout_trained=None,
    )
    assert stats_b["ocr_prose_boxes_promoted"] == 1
    assert refined_b == ["<schema:full>", "<sys>", "clef-G2", "quarter", "C", "4", "bar", "<tempo>", "@0", "Andante", "</text_span>"]

    # Case C: Untrained/noisy spam (>= 15 unanchored boxes with prose_layout_trained=None, or False) -> 0 calls, 0 promoted
    noisy_regions = [
        {
            "cls": "verbal_directive_comment",
            "conf": 0.90,
            "bbox": [0.05 + (i % 6) * 0.14, 0.10 + (i // 6) * 0.25, 0.16 + (i % 6) * 0.14, 0.18 + (i // 6) * 0.25],
            "orientation_deg": 0,
        }
        for i in range(18)
    ]
    backend_spam = _PromoBackend([("dolce", 0.95)] * 20)
    refined_spam, stats_spam = ob.refine_bekern_with_ocr(
        tokens_b, img, noisy_regions, backend_spam, prose_layout_trained=None
    )
    assert refined_spam == tokens_b
    assert stats_spam["ocr_prose_boxes_promoted"] == 0
    assert backend_spam.calls == 0

    backend_false = _PromoBackend([("Andante", 0.95)])
    refined_false, stats_false = ob.refine_bekern_with_ocr(
        tokens_b, img, regions_b, backend_false, prose_layout_trained=False
    )
    assert refined_false == tokens_b
    assert stats_false["ocr_prose_boxes_promoted"] == 0
    assert backend_false.calls == 0


# ---------------------------------------------------------------------------
# Bucket C P0 Fixes: <sys_lyr> Corridor/Margin/DP, <harm> OCR, Prose Omission,
# and Single-Staff <transpose> OCR Consistency Guard
# ---------------------------------------------------------------------------


def test_sys_lyr_prefers_prose_lyric_block_widens_narrow_corridor_and_filters_piano_fragment():
    """Verify Fix 1:
      - Narrow 3.9% synthetic corridor widens to ~8% so 3-staff Voice lyrics aren't missed.
      - Actual ProseLayoutHead lyric_block box is preferred when available.
      - Left-margin part_label overlap ('ano' from 'Piano') is filtered out so it does not
        cascade-shift subsequent syllables.
      - Monotonic x-coordinate DP aligns M != N syllables cleanly to @k notes without shift.
    """
    img = np.full((500, 800, 3), 255, dtype=np.uint8)
    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4",
        "<staff>", "clef-G-2", "whole", "C", "4",
        "<staff>", "clef-F-4", "whole", "C", "3", "bar",
        "<sys_lyr>", "v=1", "@0", "@1", "@2", "@3", "</text_span>",
    ]

    # 1. Narrow 3.9% synthetic corridor ([0.05, 0.240, 0.96, 0.279]) misses lyrics at y=0.30
    #    unless widened to ~8%; also 'ano' overlaps left-margin part_label [0.02, 0.22, 0.14, 0.34].
    regions_narrow = [
        {"span_idx": 0, "cls": "lyric_block", "bbox": [0.05, 0.240, 0.96, 0.279], "musical_anchor": {"system_index": 0, "verse": 1}},
    ]
    prose_with_part = [
        {"cls": "part_label", "bbox": [0.02, 0.22, 0.14, 0.34], "conf": 0.95},
    ]

    class _LindenbaumBackend:
        name = "mock_lindenbaum_pd"

        def detect_and_recognize_page(self, _img):
            return [
                # Stray fragment from "Piano" overlapping part_label box (x0=0.09, x1=0.14)
                {"bbox": [0.09, 0.285, 0.14, 0.310], "text": "ano", "conf": 0.97},
                # Actual lyrics at y=0.295..0.315 (outside 3.9% [0.240, 0.279], inside widened ~8%)
                # Missing syllable 1 -> M=3 vs N=4; DP must align @0, @2, @3 without shifting!
                {"bbox": [0.16, 0.295, 0.24, 0.315], "text": "Am", "conf": 0.96},
                {"bbox": [0.54, 0.295, 0.64, 0.315], "text": "Brun", "conf": 0.96},
                {"bbox": [0.76, 0.295, 0.86, 0.315], "text": "nen", "conf": 0.96},
            ]

        def recognize_crop(self, _crop):
            return "", 0.0

        def recognize_batch(self, crops):
            return [("", 0.0) for _ in crops]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        img,
        regions_narrow,
        _LindenbaumBackend(),
        prose_regions=prose_with_part,
        conf_thresh=0.65,
        use_page_det=True,
        sys_y_norms=[(0.12, 0.58)],
        measure_x_bounds_by_sys={0: [(0.15, 0.92)]},
        promote_prose=False,
    )
    assert stats["ocr_spans_replaced"] == 1
    lyr_idx = refined.index("<sys_lyr>")
    lyr_end = refined.index("</text_span>", lyr_idx)
    lyr_body = refined[lyr_idx + 1 : lyr_end]
    assert "ano" not in lyr_body
    # @0='Am', @1 omitted (missed syllable), @2='Brun', @3='nen' -> ZERO cascade shift!
    assert lyr_body == ["v=1", "@0", "Am", "@1", "@2", "Brun", "@3", "nen"]

    # 2. Actual ProseLayoutHead lyric_block box is preferred over synthetic fallback corridor
    prose_lyric = [
        {"cls": "lyric_block", "bbox": [0.15, 0.33, 0.90, 0.37], "conf": 0.92, "source": "prose_layout_head"},
    ]
    resolved = ob._resolve_lyric_corridor_reg(
        regions_narrow[0],
        prose_lyric_boxes=prose_lyric,
        used_prose_lyric_indices=set(),
        sys_y_band=(0.12, 0.58),
        part_label_bboxes=[[0.02, 0.22, 0.14, 0.38]],
        staff_left_margin=0.15,
    )
    assert resolved["bbox"] == pytest.approx([0.15, 0.33, 0.90, 0.37], abs=1e-4)


def test_harm_routes_through_ocr_and_unmatched_dir_tempo_omitted():
    """Verify Fix 2:
      - Extended jazz chord symbols (C7alt, Cmadd9, Fm7-5, Cma7, Dm7/G) pass validator.
      - <harm> matches page_det chords (including above sys 0 y < 0.10) AND falls back to
        rec-only crop OCR when full-page Det misses small chords like 'G7'.
      - Unmatched open-vocab <dir>/<tempo> spans (hallucinated 'Assez lent et assez libre')
        are omitted in page_det mode, while matched <dir> and metronome <tempo> (quarter=120)
        are preserved.
    """
    for valid_chord in ("C7alt", "Cmadd9", "Fm7-5", "C7+5", "Cma7", "Dmi7", "Dm7/G", "Bbm7b5"):
        assert ob.validate_ocr_text_for_tag("<harm>", valid_chord) is True, valid_chord

    img = np.full((400, 600, 3), 255, dtype=np.uint8)
    # Paint text-like ink strokes on white background inside the second <harm> ROI [0.55..0.72, 0.15..0.24]
    img[72:84, 360:395, :] = 15

    tokens = [
        "<schema:full>",
        "<sys>",
        "<tempo>", "@0", "Assez", "lent", "et", "assez", "libre", "</text_span>",
        "<tempo>", "@0", "quarter=120", "</text_span>",
        "<dir>", "@0", "tres", "expressif", "</text_span>",
        "<dir>", "@1", "dolc", "</text_span>",
        "<harm>", "@0", "Cmaj7", "</text_span>",
        "<harm>", "@1", "Gmaj7", "</text_span>",
        "clef-G-2", "half", "C", "4", "half", "G", "4", "bar",
    ]
    regions = [
        {"span_idx": 0, "cls": "tempo_prose", "bbox": [0.10, 0.10, 0.35, 0.16], "musical_anchor": {"system_index": 0, "tag": "<tempo>"}},
        {"span_idx": 1, "cls": "tempo_prose", "bbox": [0.10, 0.10, 0.25, 0.16], "musical_anchor": {"system_index": 0, "tag": "<tempo>"}},
        {"span_idx": 2, "cls": "verbal_directive_comment", "bbox": [0.12, 0.30, 0.30, 0.36], "musical_anchor": {"system_index": 0, "tag": "<dir>"}},
        {"span_idx": 3, "cls": "verbal_directive_comment", "bbox": [0.55, 0.30, 0.72, 0.36], "musical_anchor": {"system_index": 0, "tag": "<dir>"}},
        # First <harm> sits above sys 0 at y < 0.10 and is offset horizontally by 0.06
        {"span_idx": 4, "cls": "chord_symbol", "bbox": [0.14, 0.04, 0.26, 0.10], "musical_anchor": {"system_index": 0, "tag": "<harm>"}},
        # Second <harm> is missed by full-page Det -> rec-only crop fallback recovers "G7"
        {"span_idx": 5, "cls": "chord_symbol", "bbox": [0.55, 0.15, 0.72, 0.24], "musical_anchor": {"system_index": 0, "tag": "<harm>"}},
    ]

    class _JazzAndSchoenbergBackend:
        name = "mock_jazz_pd"

        def detect_and_recognize_page(self, _img):
            return [
                {"bbox": [0.22, 0.05, 0.30, 0.09], "text": "Dm7/G", "conf": 0.94},
                {"bbox": [0.57, 0.31, 0.69, 0.35], "text": "dolce", "conf": 0.95},
            ]

        def recognize_crop(self, _crop):
            return ("G7", 0.91)

        def recognize_batch(self, crops):
            return [self.recognize_crop(c) for c in crops]

    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        img,
        regions,
        _JazzAndSchoenbergBackend(),
        conf_thresh=0.65,
        use_page_det=True,
        promote_prose=False,
    )
    # Hallucinated unmatched <tempo> and <dir> omitted!
    assert "Assez" not in refined and "libre" not in refined
    assert "tres" not in refined and "expressif" not in refined
    assert stats["ocr_prose_spans_omitted"] == 2
    # Closed-set metronome <tempo> and matched <dir> preserved!
    assert "quarter=120" in refined
    assert "dolce" in refined
    # Both <harm> spans replaced with OCR chords (page_det + crop fallback)!
    assert "Dm7/G" in refined
    assert "G7" in refined
    assert "Cmaj7" not in refined and "Gmaj7" not in refined


def test_single_staff_transpose_ocr_consistency_guard():
    """Verify Fix 3:
      - On single-staff parts where OCR verifies 'Clarinet' (no transposition key qualifier)
        and OMR disagreed ('Clarinete en Sib'), strip hallucinated <transpose> -1 -2.
      - Preserve <transpose> when OCR verifies 'Clarinet in Bb' / 'Clarinete en Sib',
        when OMR agreed with OCR, or on multi-staff scores.
    """
    img = np.full((300, 500, 3), 255, dtype=np.uint8)
    base_tokens = [
        "<schema:full>",
        "<sys>",
        "<part>", "<part_name>", "Clarinete", "en", "Sib", "</text_span>",
        "<staff-def>", "clef-G-2", "<transpose>", "-1", "-2", "key+0", "time-4-4",
        "quarter", "C", "4", "bar",
    ]
    part_regions = [
        {"span_idx": 0, "cls": "part_label", "bbox": [0.02, 0.20, 0.16, 0.30], "musical_anchor": {"system_index": 0, "tag": "<part_name>"}},
    ]

    # Case A: OCR verifies "Clarinet" (no qualifier) & OMR disagreed -> strip <transpose> -1 -2
    refined_a, stats_a = ob.refine_bekern_with_ocr(
        base_tokens, img, part_regions, MockOCRBackend([("Clarinet", 0.96)]), conf_thresh=0.65
    )
    assert "Clarinet" in refined_a
    assert "<transpose>" not in refined_a
    assert "-1" not in refined_a and "-2" not in refined_a
    assert stats_a["ocr_transpose_stripped"] == 1

    # Case B: OCR verifies "Clarinet in Bb" (explicit qualifier) -> KEEP <transpose> -1 -2
    refined_b, stats_b = ob.refine_bekern_with_ocr(
        base_tokens, img, part_regions, MockOCRBackend([("Clarinet in Bb", 0.96)]), conf_thresh=0.65
    )
    assert "<transpose>" in refined_b
    assert stats_b["ocr_transpose_stripped"] == 0

    # Case C: OMR already agreed with OCR ("Clarinet" == "Clarinet") -> KEEP <transpose>
    agreed_tokens = [
        "<schema:full>",
        "<sys>",
        "<part>", "<part_name>", "Clarinet", "</text_span>",
        "<staff-def>", "clef-G-2", "<transpose>", "-1", "-2", "key+0", "time-4-4",
        "quarter", "C", "4", "bar",
    ]
    refined_c, stats_c = ob.refine_bekern_with_ocr(
        agreed_tokens, img, part_regions, MockOCRBackend([("Clarinet", 0.96)]), conf_thresh=0.65
    )
    assert "<transpose>" in refined_c
    assert stats_c["ocr_transpose_stripped"] == 0

    # Case D: Multi-staff score -> KEEP <transpose> untouched
    multi_tokens = [
        "<schema:full>",
        "<sys>",
        "<part>", "<part_name>", "Clarinete", "en", "Sib", "</text_span>",
        "<staff-def>", "clef-G-2", "<transpose>", "-1", "-2",
        "quarter", "C", "4", "<staff>", "clef-F-4", "quarter", "C", "3", "bar",
    ]
    refined_d, stats_d = ob.refine_bekern_with_ocr(
        multi_tokens, img, part_regions, MockOCRBackend([("Clarinet", 0.96)]), conf_thresh=0.65
    )
    assert "<transpose>" in refined_d
    assert stats_d["ocr_transpose_stripped"] == 0








