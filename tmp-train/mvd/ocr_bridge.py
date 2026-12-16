"""Model-agnostic OCR/HTR refinement bridge for UniOMR Layer-3 `bekern` text spans.

Provides:
  - ``OCRBackend`` protocol (``recognize_crop``, ``recognize_batch``)
  - ``RapidOCRBackend`` (Apache-2.0 ``rapidocr``, PP-OCRv5 Latin mobile ONNX by default,
    with PP-OCRv4 fallback, direct rec-only mode ~7-15 ms/crop on CPU, plus optional
    det+rec mode for multi-line lyric blocks)
  - ``TrOCRHTRBackend`` (Apache-2.0/MIT HuggingFace ``transformers`` TrOCR HTR backend,
    strictly lazy-loaded on demand)
  - ``HybridOCRBackend`` (2-tier router: fast Tier-1 RapidOCR with confidence/handwritten
    escalation to Tier-2 TrOCR and graceful fallback to Tier-1)
  - ``build_ocr_backend`` factory
  - ``refine_bekern_with_ocr`` upstream Layer-3 text-span refinement preserving every
    opening tag, ``@nidx`` anchor, ``v=N`` verse marker, ``lyr-beg``/``lyr-mid``/
    ``lyr-end``/``lyr-ext`` affix, and ``</text_span>`` delimiter verbatim.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import unicodedata
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Token Classification
# ---------------------------------------------------------------------------

NON_LYRIC_SPAN_TAGS = frozenset({"<dir>", "<tempo>", "<reh>", "<part_name>", "<harm>"})
TEXT_SPAN_CLOSE_TOKEN = "</text_span>"
LYRIC_AFFIX_TOKENS = frozenset({"lyr-beg", "lyr-mid", "lyr-end", "lyr-ext"})

_ANCHOR_RE = re.compile(r"^@\d+$")
_VERSE_RE = re.compile(r"^(?:v=\d+|v\d+)$")
_WS_RE = re.compile(r"\s+")

_TAG_TO_COMPAT_CLASSES: Dict[str, frozenset] = {
    "<tempo>": frozenset({"tempo_prose", "verbal_directive_comment"}),
    "<dir>": frozenset({"verbal_directive_comment", "tempo_prose", "section_header"}),
    "<reh>": frozenset({"section_header", "verbal_directive_comment"}),
    "<part_name>": frozenset({"part_label"}),
    "<harm>": frozenset({"chord_symbol", "harmony", "verbal_directive_comment"}),
    "<sys_lyr>": frozenset({"lyric_block"}),
}


def _is_lyric_open_tag(tok: str) -> bool:
    return tok == "<sys_lyr>" or (tok.startswith("<sys_lyr:") and tok.endswith(">"))


def _is_refinable_open_tag(tok: str) -> bool:
    return tok in NON_LYRIC_SPAN_TAGS or _is_lyric_open_tag(tok)


def _canonical_open_tag(tok: str) -> str:
    return "<sys_lyr>" if _is_lyric_open_tag(tok) else tok


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def _sanitize_ocr_text(text: str) -> str:
    """Normalize OCR output to clean single-space UTF-8 NFC without control chars."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", str(text))
    cleaned_chars: List[str] = []
    for ch in norm:
        cat = unicodedata.category(ch)
        if cat.startswith("C") and ch not in ("\n", "\r", "\t"):
            continue
        cleaned_chars.append(" " if ch in ("\n", "\r", "\t") else ch)
    out = _WS_RE.sub(" ", "".join(cleaned_chars)).strip()
    # Never allow raw bekern delimiters inside OCR payload
    out = out.replace(TEXT_SPAN_CLOSE_TOKEN, "").strip()
    return out


def _prepare_rgb_crop(crop_rgb: np.ndarray, min_side: int = 12) -> Optional[np.ndarray]:
    """Validate and normalize an image crop to uint8 HxWx3 RGB, padding tiny crops."""
    if crop_rgb is None:
        return None
    arr = np.asarray(crop_rgb)
    if arr.size == 0 or arr.ndim < 2:
        return None
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return None

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return None

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    h, w = arr.shape[:2]
    pad_y = max(0, (min_side - h + 1) // 2)
    pad_x = max(0, (min_side - w + 1) // 2)
    if pad_y > 0 or pad_x > 0:
        bg = int(np.median(arr))
        arr = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="constant", constant_values=bg)

    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# OCRBackend Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class OCRBackend(Protocol):
    """Pluggable crop-level OCR/HTR backend interface."""

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        """Recognize text in a single upright RGB crop, returning ``(text, conf)`` in ``[0, 1]``."""
        ...

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        """Recognize a sequence of upright RGB crops."""
        ...


# ---------------------------------------------------------------------------
# RapidOCRBackend (Apache-2.0, PP-OCRv5 Latin ONNX on CPU)
# ---------------------------------------------------------------------------

_RAPIDOCR_SINGLETON_LOCK = threading.Lock()
_RAPIDOCR_ENGINES: Dict[Tuple[str, str, str, bool, bool], Any] = {}


def _resolve_rapidocr_enum(enum_cls: Any, name: str, default_name: str) -> Any:
    key = str(name or default_name).strip().upper()
    if hasattr(enum_cls, key):
        return getattr(enum_cls, key)
    return getattr(enum_cls, default_name)


def _get_or_create_rapidocr_engine(
    *,
    lang: str,
    ocr_version: str,
    model_type: str,
    use_det: bool,
    use_cls: bool,
) -> Tuple[Any, str]:
    """Thread-safe lazy singleton creator for RapidOCR ONNX engines with PP-OCRv4 fallback."""
    cache_key = (lang.upper(), ocr_version.upper(), model_type.upper(), bool(use_det), bool(use_cls))
    with _RAPIDOCR_SINGLETON_LOCK:
        cached = _RAPIDOCR_ENGINES.get(cache_key)
        if cached is not None:
            return cached

        from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

        lang_enum = _resolve_rapidocr_enum(LangRec, lang, "LATIN")
        model_enum = _resolve_rapidocr_enum(ModelType, model_type, "MOBILE")

        versions_to_try = [ocr_version.upper()]
        if "PPOCRV4" not in versions_to_try:
            versions_to_try.append("PPOCRV4")

        last_err: Optional[Exception] = None
        for ver_name in versions_to_try:
            if not hasattr(OCRVersion, ver_name):
                continue
            ver_enum = getattr(OCRVersion, ver_name)
            params: Dict[str, Any] = {
                "Global.use_det": bool(use_det),
                "Global.use_cls": bool(use_cls),
                "Global.use_rec": True,
                "Rec.lang_type": lang_enum,
                "Rec.ocr_version": ver_enum,
                "Rec.model_type": model_enum,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
            }
            if use_det:
                params["Det.engine_type"] = EngineType.ONNXRUNTIME
                params["Det.model_type"] = model_enum
            try:
                engine = RapidOCR(params=params)
                pair = (engine, ver_name)
                _RAPIDOCR_ENGINES[cache_key] = pair
                return pair
            except Exception as exc:  # pragma: no cover - fallback path
                last_err = exc
                logger.warning("RapidOCR init failed for %s/%s: %s", lang, ver_name, exc)

        raise RuntimeError(f"Failed to initialize RapidOCR for lang={lang}, version={ocr_version}: {last_err}")


def _parse_rapidocr_result(result: Any) -> Tuple[str, float]:
    """Extract ``(text, confidence)`` cleanly from a RapidOCR v3 output object."""
    if result is None:
        return "", 0.0
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if not txts:
        return "", 0.0

    lines: List[str] = []
    confs: List[float] = []
    score_seq = list(scores) if scores is not None else []
    for idx, raw_t in enumerate(txts):
        clean_t = _sanitize_ocr_text(str(raw_t))
        if clean_t:
            lines.append(clean_t)
            if idx < len(score_seq):
                try:
                    confs.append(_clamp01(float(score_seq[idx])))
                except (TypeError, ValueError):
                    pass

    if not lines:
        return "", 0.0
    avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return " ".join(lines), _clamp01(avg_conf)


class RapidOCRBackend:
    """Apache-2.0 RapidOCR backend using PP-OCRv5 Latin ONNX on CPU."""

    def __init__(
        self,
        *,
        lang: str = "LATIN",
        ocr_version: str = "PPOCRV5",
        model_type: str = "MOBILE",
        use_det: bool = False,
        use_cls: bool = False,
    ) -> None:
        self.lang = str(lang).upper()
        self.ocr_version = str(ocr_version).upper()
        self.model_type = str(model_type).upper()
        self.use_det = bool(use_det)
        self.use_cls = bool(use_cls)
        self.active_ocr_version: str = self.ocr_version
        self.name = f"rapidocr:{self.ocr_version.lower()}:{self.lang.lower()}"

    def _get_engine(self, *, use_det: Optional[bool] = None) -> Any:
        det_flag = self.use_det if use_det is None else bool(use_det)
        engine, active_ver = _get_or_create_rapidocr_engine(
            lang=self.lang,
            ocr_version=self.ocr_version,
            model_type=self.model_type,
            use_det=det_flag,
            use_cls=self.use_cls,
        )
        self.active_ocr_version = active_ver
        return engine

    def recognize_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        multiline: bool = False,
    ) -> Tuple[str, float]:
        arr = _prepare_rgb_crop(crop_rgb)
        if arr is None:
            return "", 0.0
        engine = self._get_engine(use_det=(True if multiline else self.use_det))
        res = engine(arr)
        return _parse_rapidocr_result(res)

    def recognize_batch(
        self,
        crops_rgb: Sequence[np.ndarray],
        *,
        multiline: bool = False,
    ) -> List[Tuple[str, float]]:
        return [self.recognize_crop(crop, multiline=multiline) for crop in crops_rgb]


# ---------------------------------------------------------------------------
# TrOCRHTRBackend (Apache-2.0 / MIT HuggingFace transformers, lazy-loaded)
# ---------------------------------------------------------------------------

_TROCR_SINGLETON_LOCK = threading.Lock()
_TROCR_MODELS: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def _get_or_create_trocr(model_id: str, device: str) -> Tuple[Any, Any]:
    key = (model_id, device)
    with _TROCR_SINGLETON_LOCK:
        cached = _TROCR_MODELS.get(key)
        if cached is not None:
            return cached

        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(model_id)
        model = VisionEncoderDecoderModel.from_pretrained(model_id)
        model.eval()
        if device and device != "cpu":
            model.to(device)
        pair = (processor, model)
        _TROCR_MODELS[key] = pair
        return pair


class TrOCRHTRBackend:
    """Lazy-loaded HuggingFace TrOCR backend for historical/handwritten HTR.

    Default model ``Kansallisarkisto/multicentury-htr-model`` is Apache-2.0;
    ``microsoft/trocr-base-handwritten`` is MIT. Strictly lazy-loaded on first
    recognition call so unused Tier-2 backends incur zero download/RAM cost.
    """

    def __init__(
        self,
        *,
        model_id: str = "Kansallisarkisto/multicentury-htr-model",
        device: str = "cpu",
        max_new_tokens: int = 64,
    ) -> None:
        self.model_id = str(model_id)
        self.device = str(device)
        self.max_new_tokens = int(max_new_tokens)
        self.name = f"trocr:{self.model_id}"

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        arr = _prepare_rgb_crop(crop_rgb)
        if arr is None:
            return "", 0.0

        import torch
        from PIL import Image

        processor, model = _get_or_create_trocr(self.model_id, self.device)
        pil_img = Image.fromarray(arr, mode="RGB")
        pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values
        if self.device and self.device != "cpu":
            pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )

        text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
        clean_text = _sanitize_ocr_text(text)
        if not clean_text:
            return "", 0.0

        # Compute mean token probability across generated steps
        step_probs: List[float] = []
        for logits in (outputs.scores or ()):
            probs = torch.softmax(logits[0].float(), dim=-1)
            step_probs.append(float(probs.max().item()))
        conf = float(sum(step_probs) / len(step_probs)) if step_probs else 0.75
        return clean_text, _clamp01(conf)

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        return [self.recognize_crop(crop) for crop in crops_rgb]


# ---------------------------------------------------------------------------
# HybridOCRBackend (2-Tier Router: Tier-1 RapidOCR -> Tier-2 TrOCR)
# ---------------------------------------------------------------------------


class HybridOCRBackend:
    """2-tier OCR/HTR router: fast Tier-1 RapidOCR with optional Tier-2 TrOCR escalation."""

    def __init__(
        self,
        *,
        tier1: Optional[OCRBackend] = None,
        tier2: Optional[OCRBackend] = None,
        enable_tier2: bool = True,
        escalate_thresh: float = 0.70,
        is_handwritten: bool = False,
        rapidocr_kwargs: Optional[Dict[str, Any]] = None,
        trocr_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tier1: OCRBackend = tier1 if tier1 is not None else RapidOCRBackend(**(rapidocr_kwargs or {}))
        self.enable_tier2 = bool(enable_tier2)
        self.tier2: Optional[OCRBackend] = (
            tier2
            if tier2 is not None
            else (TrOCRHTRBackend(**(trocr_kwargs or {})) if self.enable_tier2 else None)
        )
        self.escalate_thresh = float(escalate_thresh)
        self.is_handwritten = bool(is_handwritten)
        self.name = "hybrid:rapidocr+trocr" if self.tier2 is not None else "hybrid:rapidocr"
        self.tier2_escalations: int = 0
        self.tier2_fallbacks: int = 0

    def recognize_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        is_handwritten: Optional[bool] = None,
        multiline: bool = False,
    ) -> Tuple[str, float]:
        if isinstance(self.tier1, RapidOCRBackend):
            t1_text, t1_conf = self.tier1.recognize_crop(crop_rgb, multiline=multiline)
        else:
            t1_text, t1_conf = self.tier1.recognize_crop(crop_rgb)

        hw_flag = self.is_handwritten if is_handwritten is None else bool(is_handwritten)
        need_tier2 = (
            self.enable_tier2
            and self.tier2 is not None
            and (hw_flag or t1_conf < self.escalate_thresh or not t1_text.strip())
        )
        if not need_tier2:
            return t1_text, t1_conf

        self.tier2_escalations += 1
        try:
            t2_text, t2_conf = self.tier2.recognize_crop(crop_rgb)
            if t2_text.strip() and (t2_conf >= t1_conf or not t1_text.strip()):
                return t2_text, t2_conf
            return t1_text, t1_conf
        except Exception as exc:
            self.tier2_fallbacks += 1
            logger.debug("Tier-2 HTR unavailable, falling back to Tier-1 RapidOCR: %s", exc)
            return t1_text, t1_conf

    def recognize_batch(
        self,
        crops_rgb: Sequence[np.ndarray],
        *,
        is_handwritten: Optional[bool] = None,
        multiline: bool = False,
    ) -> List[Tuple[str, float]]:
        return [
            self.recognize_crop(crop, is_handwritten=is_handwritten, multiline=multiline)
            for crop in crops_rgb
        ]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_ocr_backend(name: Optional[str], **kwargs: Any) -> Optional[OCRBackend]:
    """Instantiate an OCR backend by name (``'none'``, ``'rapidocr'``, ``'trocr'``, ``'hybrid'``)."""
    if name is None:
        return None
    norm = str(name).strip().lower()
    if norm in ("", "none", "off", "false", "disabled"):
        return None
    if norm == "rapidocr":
        return RapidOCRBackend(**kwargs)
    if norm == "trocr":
        return TrOCRHTRBackend(**kwargs)
    if norm == "hybrid":
        return HybridOCRBackend(**kwargs)
    raise ValueError(f"Unknown OCR backend {name!r}; expected one of 'none', 'rapidocr', 'trocr', 'hybrid'.")


# ---------------------------------------------------------------------------
# Bbox Validation & Clean Crop Extraction
# ---------------------------------------------------------------------------


def is_dummy_bbox(bbox: Any) -> bool:
    """Return True if ``bbox`` is invalid, degenerate, or a placeholder corner box.

    Guards against dummy fallback boxes emitted by ``ocr_regions._extract_layer3_regions``
    when no real spatial box exists (e.g. ``[0, 0, 0.05, 0.05]``, ``[0, 0, 0.1, 0.05]``,
    ``[0, 0, 1.0, 0.05]``), preventing valid OMR tokens from being overwritten with
    garbage corner crops.
    """
    if bbox is None or not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
        return True
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return True
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return True
    w = x1 - x0
    h = y1 - y0
    if w <= 1e-4 or h <= 1e-4 or (w * h) < 1e-5:
        return True
    # Known fallback corner strips at top-left (y0 == 0, y1 ~= 0.05)
    if x0 <= 1e-4 and y0 <= 1e-4 and y1 <= 0.055:
        if x1 <= 0.105 or x1 >= 0.999:
            return True
    return False


def _default_extract_crop(image_rgb: np.ndarray, region: Mapping[str, Any]) -> np.ndarray:
    """Extract an upright, staff-cleaned RGB crop using ``ocr_regions.extract_clean_ocr_crop``."""
    try:
        import ocr_regions as _ocr_regions

        cleaned = _ocr_regions.extract_clean_ocr_crop(image_rgb, dict(region))
        return np.asarray(cleaned.image)
    except Exception:
        pass

    arr = np.asarray(image_rgb)
    h_img, w_img = arr.shape[:2]
    bbox = region.get("bbox", [0.0, 0.0, 1.0, 1.0])
    pad_px = 4
    x0 = max(0, int(round(float(bbox[0]) * w_img)) - pad_px)
    y0 = max(0, int(round(float(bbox[1]) * h_img)) - pad_px)
    x1 = min(w_img, max(x0 + 1, int(round(float(bbox[2]) * w_img)) + pad_px))
    y1 = min(h_img, max(y0 + 1, int(round(float(bbox[3]) * h_img)) + pad_px))
    crop = arr[y0:y1, x0:x1].copy()
    orient = int(region.get("orientation_deg", 0)) % 360
    if orient == 90:
        crop = np.rot90(crop, k=1).copy()
    elif orient == 270:
        crop = np.rot90(crop, k=3).copy()
    return crop


# ---------------------------------------------------------------------------
# Layer-3 Span Matching & Safe Payload Refinement
# ---------------------------------------------------------------------------


def _match_region_for_span(
    span_idx: int,
    open_tok: str,
    body_tokens: Sequence[str],
    sys_idx: int,
    measure: int,
    ocr_regions: Sequence[Mapping[str, Any]],
    used_indices: set,
) -> Optional[Tuple[int, Mapping[str, Any]]]:
    """Match a Layer-3 bekern text span to the best unused ``ocr_regions`` entry."""
    canon_tag = _canonical_open_tag(open_tok)
    compat_cls = _TAG_TO_COMPAT_CLASSES.get(canon_tag, frozenset())

    # 1. Exact span_idx match (top-level or inside musical_anchor)
    for r_idx, reg in enumerate(ocr_regions):
        if r_idx in used_indices:
            continue
        anchor = reg.get("musical_anchor") or {}
        if reg.get("span_idx") == span_idx or anchor.get("span_idx") == span_idx:
            return r_idx, reg

    # Extract draft text & note indices for disambiguation
    draft_words = [
        t[4:] if t.startswith("txt_") else t
        for t in body_tokens
        if not _ANCHOR_RE.match(t) and not _VERSE_RE.match(t) and t not in LYRIC_AFFIX_TOKENS
    ]
    draft_str = " ".join(draft_words).strip().lower()
    span_anchors = [int(t[1:]) for t in body_tokens if _ANCHOR_RE.match(t)]

    # 2. Tag / musical_anchor / class-compatible match in document order
    best_cand: Optional[Tuple[int, int, Mapping[str, Any]]] = None  # (priority, r_idx, reg)
    for r_idx, reg in enumerate(ocr_regions):
        if r_idx in used_indices:
            continue
        if reg.get("is_boilerplate"):
            continue
        anchor = reg.get("musical_anchor") or {}
        reg_tag = anchor.get("tag")
        reg_cls = str(reg.get("cls", ""))

        tag_match = (reg_tag == open_tok) or (reg_tag == canon_tag)
        cls_match = reg_cls in compat_cls
        if not tag_match and not cls_match:
            continue

        score = 0
        if tag_match:
            score += 4
        if cls_match:
            score += 2
        if canon_tag == "<sys_lyr>":
            if anchor.get("system_index") == sys_idx:
                score += 3
            reg_syls = anchor.get("syllables") or []
            reg_nidxs = [int(s["note_index"]) for s in reg_syls if isinstance(s, Mapping) and "note_index" in s]
            if span_anchors and reg_nidxs and span_anchors == reg_nidxs:
                score += 6
        else:
            if anchor.get("measure") == measure or anchor.get("measure") == max(1, measure - 1):
                score += 2
            if span_anchors and anchor.get("note_index") == span_anchors[0]:
                score += 6
        reg_draft = str(reg.get("omr_draft", "")).strip().lower()
        if draft_str and reg_draft and reg_draft == draft_str:
            score += 5

        if best_cand is None or score > best_cand[0]:
            best_cand = (score, r_idx, reg)

    if best_cand is not None:
        return best_cand[1], best_cand[2]
    return None


def _replace_non_lyric_body(body_tokens: Sequence[str], ocr_text: str) -> List[str]:
    """Replace only UTF-8 payload tokens in a non-lyric span, preserving ``@nidx`` anchors."""
    words = ocr_text.split()
    if not words:
        return list(body_tokens)

    leading_scaffold: List[str] = []
    trailing_scaffold: List[str] = []
    payload_tokens: List[str] = []
    seen_payload = False

    for tok in body_tokens:
        if _ANCHOR_RE.match(tok) or _VERSE_RE.match(tok):
            if not seen_payload:
                leading_scaffold.append(tok)
            else:
                trailing_scaffold.append(tok)
        else:
            seen_payload = True
            payload_tokens.append(tok)

    use_txt_prefix = bool(payload_tokens) and all(t.startswith("txt_") for t in payload_tokens)
    new_payload = [f"txt_{w}" for w in words] if use_txt_prefix else words
    return leading_scaffold + new_payload + trailing_scaffold


def _split_ocr_syllables(ocr_text: str) -> List[str]:
    """Split OCR lyric line into syllable units on whitespace and internal hyphens."""
    out: List[str] = []
    for word in ocr_text.split():
        parts = [p for p in re.split(r"-+", word) if p]
        if parts:
            out.extend(parts)
    return out


def _split_word_by_weights(word: str, weights: Sequence[int]) -> List[str]:
    """Split ``word`` into ``len(weights)`` non-empty slices proportional to ``weights``."""
    m = len(weights)
    if m <= 1 or len(word) < m:
        return [word]
    total_w = sum(max(1, w) for w in weights)
    cuts: List[str] = []
    pos = 0
    acc_w = 0
    for idx in range(m):
        if idx == m - 1:
            cuts.append(word[pos:])
        else:
            acc_w += max(1, weights[idx])
            target = int(round(len(word) * (acc_w / total_w)))
            # Ensure at least 1 char per remaining syllable
            min_end = pos + 1
            max_end = len(word) - (m - 1 - idx)
            end = max(min_end, min(max_end, target))
            cuts.append(word[pos:end])
            pos = end
    return cuts


def _replace_lyric_body(body_tokens: Sequence[str], ocr_text: str) -> Optional[List[str]]:
    """Safely refine ``<sys_lyr>`` syllable payloads while preserving every ``@nidx`` and ``lyr-*`` token.

    Returns ``None`` if OCR syllables cannot be safely aligned 1-to-1 to syllable slots,
    signaling the caller to retain the original OMR draft without corrupting onset alignment.
    """
    if not body_tokens or not ocr_text.strip():
        return None

    prefix_tokens: List[str] = []
    k = 0
    while k < len(body_tokens) and _VERSE_RE.match(body_tokens[k]):
        prefix_tokens.append(body_tokens[k])
        k += 1

    # Parse @nidx slots preserving exact affix ordering (before or after syllable text)
    slots: List[Dict[str, Any]] = []
    while k < len(body_tokens):
        tok = body_tokens[k]
        if _ANCHOR_RE.match(tok):
            anchor = tok
            k += 1
            pre_affix: List[str] = []
            text_toks: List[str] = []
            post_affix: List[str] = []
            while k < len(body_tokens) and not _ANCHOR_RE.match(body_tokens[k]):
                bt = body_tokens[k]
                if bt in LYRIC_AFFIX_TOKENS:
                    if not text_toks:
                        pre_affix.append(bt)
                    else:
                        post_affix.append(bt)
                else:
                    text_toks.append(bt)
                k += 1
            slots.append(
                {
                    "anchor": anchor,
                    "pre_affix": pre_affix,
                    "text_toks": text_toks,
                    "post_affix": post_affix,
                }
            )
        else:
            # Malformed lyric body without @nidx anchors — keep OMR verbatim
            return None

    if not slots:
        return None

    # Pure melisma slots (`lyr-ext` with no text) do not consume OCR syllables
    text_slot_indices = [
        idx
        for idx, s in enumerate(slots)
        if s["text_toks"] or not (set(s["pre_affix"] + s["post_affix"]) == {"lyr-ext"})
    ]
    if not text_slot_indices:
        return None

    ocr_syls = _split_ocr_syllables(ocr_text)
    aligned_syls: Optional[List[str]] = None

    if len(ocr_syls) == len(text_slot_indices):
        aligned_syls = ocr_syls
    else:
        # Word-group fallback: group consecutive slots linked by lyr-beg / lyr-mid / lyr-end
        ocr_words = ocr_text.split()
        word_groups: List[List[int]] = []
        cur_group: List[int] = []
        for s_idx in text_slot_indices:
            affixes = set(slots[s_idx]["pre_affix"] + slots[s_idx]["post_affix"])
            if "lyr-beg" in affixes:
                if cur_group:
                    word_groups.append(cur_group)
                cur_group = [s_idx]
            elif "lyr-mid" in affixes:
                cur_group.append(s_idx)
            elif "lyr-end" in affixes:
                cur_group.append(s_idx)
                word_groups.append(cur_group)
                cur_group = []
            else:
                if cur_group:
                    word_groups.append(cur_group)
                    cur_group = []
                word_groups.append([s_idx])
        if cur_group:
            word_groups.append(cur_group)

        if len(ocr_words) == len(word_groups):
            candidate: List[str] = []
            ok = True
            for word, grp in zip(ocr_words, word_groups):
                if len(grp) == 1:
                    candidate.append(word)
                else:
                    clean_word = word.replace("-", "")
                    if len(clean_word) < len(grp):
                        ok = False
                        break
                    weights = [
                        max(1, len("".join(t[4:] if t.startswith("txt_") else t for t in slots[i]["text_toks"])))
                        for i in grp
                    ]
                    candidate.extend(_split_word_by_weights(clean_word, weights))
            if ok and len(candidate) == len(text_slot_indices):
                aligned_syls = candidate

    if aligned_syls is None:
        return None

    # Rebuild lyric body preserving every verse marker, @nidx anchor, and lyr-* affix verbatim
    slot_replacements: Dict[int, str] = {
        s_idx: syl for s_idx, syl in zip(text_slot_indices, aligned_syls)
    }
    out: List[str] = list(prefix_tokens)
    for idx, s in enumerate(slots):
        out.append(s["anchor"])
        out.extend(s["pre_affix"])
        if idx in slot_replacements:
            orig_toks = s["text_toks"]
            use_txt_prefix = bool(orig_toks) and all(t.startswith("txt_") for t in orig_toks)
            new_tok = f"txt_{slot_replacements[idx]}" if use_txt_prefix else slot_replacements[idx]
            out.append(new_tok)
        else:
            out.extend(s["text_toks"])
        out.extend(s["post_affix"])
    return out


# ---------------------------------------------------------------------------
# Main Upstream Refinement Entrypoint
# ---------------------------------------------------------------------------


def refine_bekern_with_ocr(
    tokens: Sequence[str],
    image_rgb: np.ndarray,
    ocr_regions: Sequence[Mapping[str, Any]],
    backend: OCRBackend,
    *,
    conf_thresh: float = 0.65,
    is_handwritten: bool = False,
    extract_crop_fn: Optional[Callable[..., np.ndarray]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Refine Layer-3 ``bekern`` text spans in-place using an ``OCRBackend``.

    Walks ``<dir>``, ``<tempo>``, ``<reh>``, ``<part_name>``, ``<harm>``, and
    ``<sys_lyr>`` / ``<sys_lyr:*>`` spans delimited by ``</text_span>``.
    Skips dummy corner bounding boxes, crops upright staff-cleaned images, runs
    ``backend.recognize_crop``, and replaces ONLY UTF-8 payload tokens when
    ``conf >= conf_thresh`` (preserving all tags, ``@nidx`` anchors, ``v=N``
    markers, ``lyr-*`` affixes, and ``</text_span>`` delimiters verbatim).
    """
    t0 = time.perf_counter()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    stats: Dict[str, Any] = {
        "ocr_regions_cropped": 0,
        "ocr_spans_replaced": 0,
        "ocr_spans_kept_omr": 0,
        "ocr_dummy_bbox_skipped": 0,
        "ocr_spans_total": 0,
        "ocr_ms": 0.0,
        "backend_name": backend_name,
    }

    if not tokens or backend is None:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return list(tokens), stats

    cropper = extract_crop_fn if extract_crop_fn is not None else _default_extract_crop
    regions_list = list(ocr_regions or ())
    used_region_indices: set = set()

    out_tokens: List[str] = []
    sys_idx = 0
    measure = 1
    span_idx = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok == "<sys>":
            sys_idx += 1
            out_tokens.append(tok)
            i += 1
            continue
        if tok.startswith("bar") and tok != "bar-rest":
            measure += 1
            out_tokens.append(tok)
            i += 1
            continue

        if _is_refinable_open_tag(tok):
            open_tok = tok
            j = i + 1
            body: List[str] = []
            while j < n and tokens[j] != TEXT_SPAN_CLOSE_TOKEN:
                body.append(tokens[j])
                j += 1
            has_close = j < n and tokens[j] == TEXT_SPAN_CLOSE_TOKEN
            cur_span_idx = span_idx
            span_idx += 1
            stats["ocr_spans_total"] += 1
            i = j + 1 if has_close else n

            matched = _match_region_for_span(
                cur_span_idx,
                open_tok,
                body,
                sys_idx,
                measure,
                regions_list,
                used_region_indices,
            )

            refined_body: Optional[List[str]] = None
            if matched is None:
                stats["ocr_spans_kept_omr"] += 1
            else:
                r_idx, reg = matched
                used_region_indices.add(r_idx)
                if reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
                    stats["ocr_dummy_bbox_skipped"] += 1
                    stats["ocr_spans_kept_omr"] += 1
                else:
                    raw_crop = cropper(image_rgb, reg)
                    crop_arr = np.asarray(raw_crop.image) if hasattr(raw_crop, "image") else np.asarray(raw_crop)
                    stats["ocr_regions_cropped"] += 1

                    if isinstance(backend, HybridOCRBackend):
                        ocr_text, ocr_conf = backend.recognize_crop(
                            crop_arr,
                            is_handwritten=is_handwritten,
                        )
                    else:
                        ocr_text, ocr_conf = backend.recognize_crop(crop_arr)

                    clean_text = _sanitize_ocr_text(ocr_text)
                    if clean_text and float(ocr_conf) >= float(conf_thresh):
                        if _is_lyric_open_tag(open_tok):
                            cand_body = _replace_lyric_body(body, clean_text)
                            if cand_body is not None:
                                refined_body = cand_body
                                stats["ocr_spans_replaced"] += 1
                            else:
                                stats["ocr_spans_kept_omr"] += 1
                        else:
                            refined_body = _replace_non_lyric_body(body, clean_text)
                            stats["ocr_spans_replaced"] += 1
                    else:
                        stats["ocr_spans_kept_omr"] += 1

            out_tokens.append(open_tok)
            out_tokens.extend(refined_body if refined_body is not None else body)
            if has_close:
                out_tokens.append(TEXT_SPAN_CLOSE_TOKEN)
            continue

        out_tokens.append(tok)
        i += 1

    stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out_tokens, stats


__all__ = [
    "OCRBackend",
    "RapidOCRBackend",
    "TrOCRHTRBackend",
    "HybridOCRBackend",
    "build_ocr_backend",
    "is_dummy_bbox",
    "refine_bekern_with_ocr",
]
