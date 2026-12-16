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
    for valid_dir in ("dolce", "Très expressif", "mf", "cresc.", "p", "f", "rit."):
        assert ob.validate_ocr_text_for_tag("<dir>", valid_dir) is True, valid_dir
    for valid_tempo in ("Allegro", "Allegro ma non troppo", "Andante", "♩ = 120", "q=96"):
        assert ob.validate_ocr_text_for_tag("<tempo>", valid_tempo) is True, valid_tempo

    # <dir> and <tempo>: 1-char punctuation/digits and composer/copyright boilerplate rejected
    for bad_dt in (
        "",
        ".",
        ",",
        "4",
        "12",
        "-",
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
    """HybridOCRBackend.detect_and_recognize_page delegates to Tier-1 and escalates low-conf boxes."""
    page = np.full((200, 400, 3), 255, dtype=np.uint8)

    class _MockPageDetTier1:
        name = "mock_page_det_t1"

        def recognize_crop(self, crop_rgb):
            return ("", 0.0)

        def recognize_batch(self, crops_rgb):
            return [("", 0.0) for _ in crops_rgb]

        def detect_and_recognize_page(self, image_rgb):
            return [
                {"bbox": [0.10, 0.20, 0.30, 0.30], "text": "Allegro", "conf": 0.95},
                {"bbox": [0.50, 0.20, 0.70, 0.30], "text": "Cma7", "conf": 0.50},
            ]

    t2 = MockOCRBackend([("Cmaj7", 0.92)], name="mock_t2")
    hybrid = ob.HybridOCRBackend(tier1=_MockPageDetTier1(), tier2=t2, escalate_thresh=0.70)
    dets = hybrid.detect_and_recognize_page(page, is_handwritten=False)
    assert len(dets) == 2
    assert dets[0]["text"] == "Allegro" and dets[0]["conf"] == pytest.approx(0.95)
    assert dets[1]["text"] == "Cmaj7" and dets[1]["conf"] == pytest.approx(0.92)
    assert t2.calls == 1
    assert hybrid.tier2_escalations == 1

    # Graceful fallback when Tier-2 fails
    t2_fail = FailingOCRBackend()
    hybrid_fb = ob.HybridOCRBackend(tier1=_MockPageDetTier1(), tier2=t2_fail, escalate_thresh=0.70)
    dets_fb = hybrid_fb.detect_and_recognize_page(page, is_handwritten=False)
    assert dets_fb[1]["text"] == "Cma7"
    assert hybrid_fb.tier2_fallbacks == 1


# ---------------------------------------------------------------------------
# Canonical Musical Term Protection Guard Tests
# ---------------------------------------------------------------------------


def test_is_canonical_musical_term_vocabulary_and_negatives():
    # Canonical single & multi-word Italian/German/French/English terms, dynamics & metronome marks
    positives = [
        "Allegro",
        "allegro",
        "ALLEGRO",
        "Andante",
        "Adagio",
        "Moderato",
        "Presto",
        "Largo",
        "Vivace",
        "Maestoso",
        "Grave",
        "Lento",
        "Allegretto",
        "Andantino",
        "Allegro ma non troppo",
        "Da Capo",
        "Da Capo al Fine",
        "D.C.",
        "D.C. al Fine",
        "D.S.",
        "D.S. al Coda",
        "al Fine",
        "al Coda",
        "Fine",
        "rit.",
        "ritard.",
        "rall.",
        "accel.",
        "a tempo",
        "pizz.",
        "arco",
        "legato",
        "staccato",
        "dolce",
        "espressivo",
        "cantabile",
        "marcato",
        "sforzando",
        "cresc.",
        "dim.",
        "morendo",
        "subito",
        "molto",
        "poco",
        "poco a poco cresc.",
        "con fuoco",
        "con brio",
        "con moto",
        "ma non troppo",
        "sempre",
        "tutti",
        "solo",
        "div.",
        "unis.",
        "tacet",
        "volti subito",
        "V.S.",
        "q=120",
        "♩=120",
        "♩ = 96",
        "Allegro ♩=120",
        "Andante (q=80)",
        "p",
        "pp",
        "f",
        "ff",
        "mf",
        "mp",
        "sfz",
        "fp",
        "rfz",
        "Sehr langsam",
        "Très expressif",
        "Modéré",
    ]
    for term in positives:
        assert ob.is_canonical_musical_term(term) is True, f"Expected True for {term!r}"

    # Garbled OMR drafts, open-vocab prose, bare modifiers, and punctuation -> False
    negatives = [
        "",
        "   ",
        ".",
        "4",
        "120",
        "Al1egr0",
        "Alegro",
        "dolc",
        "Th3me Sw1ng",
        "Slowly, as if remembering",
        "Slowly with feeling",
        "Blumlen",
        "Jeannie with the light",
        "a",
        "ma",
        "con",
        "non",
        "with feeling",
    ]
    for term in negatives:
        assert ob.is_canonical_musical_term(term) is False, f"Expected False for {term!r}"


def test_refine_bekern_protects_canonical_musical_terms_and_refines_garbled_or_prose():
    img = np.full((240, 480, 3), 255, dtype=np.uint8)
    protected_cases = [
        ("<tempo>", ["Allegro"]),
        ("<tempo>", ["Allegro", "ma", "non", "troppo"]),
        ("<dir>", ["Da", "Capo"]),
        ("<dir>", ["D.C.", "al", "Fine"]),
        ("<dir>", ["rit."]),
        ("<tempo>", ["a", "tempo"]),
        ("<dir>", ["pizz."]),
        ("<dir>", ["mf"]),
        ("<tempo>", ["q=120"]),
        ("<tempo>", ["♩=120"]),
    ]
    tokens: List[str] = ["<sys>", "clef-G2"]
    regions: List[Dict[str, object]] = []
    for idx, (tag, words) in enumerate(protected_cases):
        tokens.extend([tag, f"@{idx}", *words, "</text_span>"])
        cls_name = "tempo_prose" if tag == "<tempo>" else "verbal_directive_comment"
        regions.append(
            {
                "span_idx": idx,
                "cls": cls_name,
                "bbox": [0.10, 0.12 + 0.06 * idx, 0.45, 0.16 + 0.06 * idx],
            }
        )

    # Add two non-canonical spans (garbled OMR + open-vocab prose) that MUST still be refined
    garbled_idx = len(protected_cases)
    prose_idx = garbled_idx + 1
    tokens.extend(["<tempo>", f"@{garbled_idx}", "Al1egr0", "</text_span>"])
    regions.append(
        {"span_idx": garbled_idx, "cls": "tempo_prose", "bbox": [0.55, 0.15, 0.85, 0.22]}
    )
    tokens.extend(["<dir>", f"@{prose_idx}", "Slowly", "with", "feeling", "</text_span>"])
    regions.append(
        {"span_idx": prose_idx, "cls": "verbal_directive_comment", "bbox": [0.55, 0.30, 0.90, 0.38]}
    )
    tokens.extend(["4c", "bar"])

    # Backend returns high-confidence replacements; should ONLY be called for the 2 non-canonical spans
    backend = MockOCRBackend(
        [
            ("Allegro", 0.99),
            ("Slowly, with warm feeling", 0.96),
        ]
    )

    refined, stats = ob.refine_bekern_with_ocr(tokens, img, regions, backend, conf_thresh=0.65)

    assert backend.calls == 2
    assert stats["ocr_spans_kept_canonical_music"] == len(protected_cases)
    assert stats["ocr_spans_replaced"] == 2
    assert stats["ocr_spans_kept_omr"] == len(protected_cases)
    assert stats["ocr_regions_cropped"] == 2

    # Every protected canonical term must remain verbatim (never overwritten by OCR)
    for idx, (tag, words) in enumerate(protected_cases):
        seq = [tag, f"@{idx}", *words, "</text_span>"]
        assert any(
            refined[k : k + len(seq)] == seq for k in range(len(refined) - len(seq) + 1)
        ), f"Protected span {seq} was unexpectedly modified in {refined}"

    # Garbled draft and open-vocab prose MUST be refined by OCR
    assert ["<tempo>", f"@{garbled_idx}", "Allegro", "</text_span>"] == refined[
        refined.index(f"@{garbled_idx}") - 1 : refined.index(f"@{garbled_idx}") + 3
    ]
    prose_pos = refined.index(f"@{prose_idx}")
    assert refined[prose_pos - 1 : prose_pos + 6] == [
        "<dir>",
        f"@{prose_idx}",
        "Slowly,",
        "with",
        "warm",
        "feeling",
        "</text_span>",
    ]

    # Opt-out flag protect_canonical_music=False allows OCR overwrite of canonical terms
    opt_out_tokens = ["<tempo>", "@0", "Allegro", "</text_span>"]
    opt_out_regions = [{"span_idx": 0, "cls": "tempo_prose", "bbox": [0.10, 0.20, 0.40, 0.28]}]
    opt_out_backend = MockOCRBackend([("Presto", 0.99)])
    refined_opt_out, stats_opt_out = ob.refine_bekern_with_ocr(
        opt_out_tokens,
        img,
        opt_out_regions,
        opt_out_backend,
        conf_thresh=0.65,
        protect_canonical_music=False,
    )
    assert refined_opt_out == ["<tempo>", "@0", "Presto", "</text_span>"]
    assert stats_opt_out["ocr_spans_kept_canonical_music"] == 0
    assert stats_opt_out["ocr_spans_replaced"] == 1
