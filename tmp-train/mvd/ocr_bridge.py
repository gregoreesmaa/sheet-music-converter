"""Model-agnostic OCR/HTR refinement bridge for UniOMR Layer-3 `bekern` text spans.

Provides:
  - ``OCRBackend`` protocol (``recognize_crop``, ``recognize_batch``)
  - ``RapidOCRBackend`` (Apache-2.0 ``rapidocr``, PP-OCRv5 Latin mobile ONNX Rec +
    explicit PP-OCRv4 Det, supporting full-page ``detect_and_recognize_page`` ONCE per
    page plus direct rec-only crop fallback)
  - ``TrOCRHTRBackend`` (Apache-2.0/MIT HuggingFace ``transformers`` TrOCR HTR backend,
    strictly lazy-loaded on demand; note ``Kansallisarkisto/multicentury-htr-model`` is
    Finnish/Swedish-only)
  - ``PaddleOCRVLBackend`` (Apache-2.0 ``PaddlePaddle/PaddleOCR-VL`` 0.9B VLM backend,
    strictly lazy-loaded via ``transformers`` on demand; recommended GPU Tier-2 backend
    for 18c–21c multilingual EU cursive, with Kraken Party recommended on CPU)
  - ``HybridOCRBackend`` (2-tier router: fast Tier-1 RapidOCR with confidence/handwritten
    escalation to Tier-2 TrOCR or PaddleOCR-VL and graceful fallback to Tier-1, supporting
    both full-page ``detect_and_recognize_page`` and crop-level recognition)
  - ``validate_ocr_text_for_tag`` strict structural tag-specific precision validators
  - ``build_ocr_backend`` factory
  - ``refine_bekern_with_ocr`` upstream Layer-3 text-span refinement using full-page
    ``det+rec`` + tight spatial matching + per-staff subdivision + ``lyric_ocr_stitch``
    corridor stitching for ``<sys_lyr>`` spans, preserving every opening tag, ``@nidx``
    anchor, ``v=N`` verse marker, ``lyr-beg``/``lyr-mid``/``lyr-end``/``lyr-ext`` affix,
    and ``</text_span>`` delimiter verbatim.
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

# Strict chord-symbol validator for <harm> spans (rejects titles/prose/garbage)
_HARM_CHORD_RE = re.compile(
    r"^(?:"
    r"[A-G][#b♯♭]?"
    r"(?:maj|min|dim|aug|sus|add|dom|alt|m|M|Δ|°|ø|\+|-)?"
    r"(?:[0-9]{1,2}(?:sus[24]?|add[0-9]{1,2}|[#b♯♭][0-9]{1,2}|/[0-9]{1,2})*)?"
    r"(?:\([^)]{1,12}\))?"
    r"(?:/[A-G][#b♯♭]?)?"
    r"|N\.?C\.?"
    r")$"
)

_METRONOME_RE = re.compile(r"=\s*\d{2,3}\b")
_SINGLE_CHAR_DYNAMICS = frozenset({"p", "f"})
_BOILERPLATE_RE = re.compile(
    r"(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b|\bpublished\s+by\b|"
    r"\bprinted\s+in\b|\bcomposed\s+by\b|\barranged\s+by\b|\barr\.\s*by\b|"
    r"\bwords\s+by\b|\bmusic\s+by\b|\blyrics\s+by\b|\bedited\s+by\b|"
    r"\btranscribed\s+by\b|\bengraved\s+by\b|\bpublic\s+domain\b|"
    r"\bimslp\b|\bmusescore\b|\bhttp[s]?://|\bwww\.|"
    r"\bpage\s+\d+\b|\bp\.\s*\d+\b|\(\s*1[5-9]\d{2}\s*[-–—]\s*[12]\d{3}\s*\)|"
    r"\b1[5-9]\d{2}\s*[-–—]\s*[12]\d{3}\b)",
    re.IGNORECASE,
)


def validate_ocr_text_for_tag(tag: str, text: str) -> bool:
    """Strict tag-specific precision validator for OCR text before replacing a Layer-3 span.

    Rejects common OCR cross-talk (page titles/composers leaking into ``<harm>`` or
    ``<tempo>``, 1-char punctuation/digits in ``<dir>``/``<tempo>``, overly long
    rehearsal marks in ``<reh>``, and bare numbers/punctuation in ``<part_name>``).
    """
    clean = _sanitize_ocr_text(text)
    if not clean:
        return False

    canon_tag = _canonical_open_tag(tag)

    if canon_tag == "<harm>":
        if len(clean) > 16 or " " in clean:
            return False
        return bool(_HARM_CHORD_RE.match(clean))

    if canon_tag == "<reh>":
        if len(clean) > 6:
            return False
        return any(ch.isalnum() for ch in clean)

    if canon_tag == "<part_name>":
        if len(clean) > 48:
            return False
        if _BOILERPLATE_RE.search(clean):
            return False
        alpha_count = sum(1 for ch in clean if ch.isalpha())
        return alpha_count >= 2

    if canon_tag in ("<dir>", "<tempo>"):
        if len(clean) > 80:
            return False
        if _BOILERPLATE_RE.search(clean):
            return False
        if canon_tag == "<dir>" and clean in _SINGLE_CHAR_DYNAMICS:
            return True
        if canon_tag == "<tempo>" and _METRONOME_RE.search(clean):
            return True
        alnum_count = sum(1 for ch in clean if ch.isalnum())
        alpha_count = sum(1 for ch in clean if ch.isalpha())
        if alnum_count < 2 or alpha_count < 2:
            return False
        return True

    if canon_tag == "<sys_lyr>":
        if _BOILERPLATE_RE.search(clean):
            return False
        return any(ch.isalnum() for ch in clean)

    return any(ch.isalnum() for ch in clean)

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
                # Always pin Det to PPOCRV4 (RapidOCR defaults Det to unsupported PP-OCRv6 otherwise)
                params["Det.ocr_version"] = OCRVersion.PPOCRV4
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


def _parse_rapidocr_detections(
    result: Any,
    img_w: int,
    img_h: int,
) -> List[Dict[str, Any]]:
    """Convert a RapidOCR ``det+rec`` result into normalized ``[{bbox, text, conf}]`` dicts."""
    if result is None or img_w <= 0 or img_h <= 0:
        return []
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if boxes is None or txts is None or len(boxes) == 0 or len(txts) == 0:
        return []

    score_seq = list(scores) if scores is not None else []
    out: List[Dict[str, Any]] = []
    n = min(len(boxes), len(txts))
    for idx in range(n):
        clean_t = _sanitize_ocr_text(str(txts[idx]))
        if not clean_t:
            continue
        try:
            pts = np.asarray(boxes[idx], dtype=np.float64)
            if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
                continue
            x0 = _clamp01(float(pts[:, 0].min()) / float(img_w))
            y0 = _clamp01(float(pts[:, 1].min()) / float(img_h))
            x1 = _clamp01(float(pts[:, 0].max()) / float(img_w))
            y1 = _clamp01(float(pts[:, 1].max()) / float(img_h))
        except (TypeError, ValueError):
            continue
        if (x1 - x0) <= 1e-5 or (y1 - y0) <= 1e-5:
            continue
        conf = 0.0
        if idx < len(score_seq):
            try:
                conf = _clamp01(float(score_seq[idx]))
            except (TypeError, ValueError):
                conf = 0.0
        out.append({"bbox": [x0, y0, x1, y1], "text": clean_t, "conf": conf})
    return out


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

    def detect_and_recognize_page(
        self,
        image_rgb: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Run full-page RapidOCR ``det+rec`` ONCE and return tight normalized text boxes.

        Each returned dict has ``{"bbox": [x0, y0, x1, y1], "text": str, "conf": float}``
        with coordinates normalized to ``[0.0, 1.0]`` relative to ``image_rgb``.
        """
        arr = _prepare_rgb_crop(image_rgb, min_side=1)
        if arr is None:
            return []
        h_img, w_img = arr.shape[:2]
        engine = self._get_engine(use_det=True)
        res = engine(arr)
        return _parse_rapidocr_detections(res, img_w=w_img, img_h=h_img)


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

    Note: ``Kansallisarkisto/multicentury-htr-model`` (Apache-2.0) is
    **Finnish/Swedish-only**; ``microsoft/trocr-base-handwritten`` (MIT) is
    English-focused. For 18c–21c multilingual European cursive/handwritten
    text, prefer ``PaddleOCRVLBackend`` (``PaddlePaddle/PaddleOCR-VL``, 0.9B,
    Apache-2.0) on GPU or ``Kraken Party`` (Apache-2.0) on CPU. Strictly
    lazy-loaded on first recognition call so unused Tier-2 backends incur zero
    download/RAM cost.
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
# PaddleOCRVLBackend (Apache-2.0 PaddlePaddle/PaddleOCR-VL, lazy-loaded)
# ---------------------------------------------------------------------------

_PADDLEOCR_VL_SINGLETON_LOCK = threading.Lock()
_PADDLEOCR_VL_MODELS: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def _get_or_create_paddleocr_vl(model_id: str, device: str) -> Tuple[Any, Any]:
    key = (model_id, device)
    with _PADDLEOCR_VL_SINGLETON_LOCK:
        cached = _PADDLEOCR_VL_MODELS.get(key)
        if cached is not None:
            return cached

        import transformers

        processor = transformers.AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model_cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
            transformers, "AutoModelForCausalLM"
        )
        model = model_cls.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
        if device and device != "cpu":
            model.to(device)
        pair = (processor, model)
        _PADDLEOCR_VL_MODELS[key] = pair
        return pair


class PaddleOCRVLBackend:
    """Lazy-loaded HuggingFace ``PaddlePaddle/PaddleOCR-VL`` (0.9B, Apache-2.0) VLM backend.

    Recommended Tier-2 GPU backend for 18c–21c multilingual European cursive/handwritten
    text (for CPU-only multilingual historical HTR, consider ``Kraken Party``, Apache-2.0).
    Strictly lazy-loaded via ``transformers`` on first recognition call when explicitly
    requested so unused Tier-2 backends incur zero download/RAM cost.
    """

    def __init__(
        self,
        *,
        model_id: str = "PaddlePaddle/PaddleOCR-VL",
        device: str = "cpu",
        max_new_tokens: int = 64,
        prompt: str = "OCR:",
    ) -> None:
        self.model_id = str(model_id)
        self.device = str(device)
        self.max_new_tokens = int(max_new_tokens)
        self.prompt = str(prompt)
        self.name = f"paddleocr_vl:{self.model_id}"

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        arr = _prepare_rgb_crop(crop_rgb)
        if arr is None:
            return "", 0.0

        import torch
        from PIL import Image

        processor, model = _get_or_create_paddleocr_vl(self.model_id, self.device)
        pil_img = Image.fromarray(arr, mode="RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        if hasattr(processor, "apply_chat_template"):
            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[prompt_text], images=[pil_img], return_tensors="pt")
        else:
            inputs = processor(text=self.prompt, images=pil_img, return_tensors="pt")

        if self.device and self.device != "cpu":
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )

        in_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        gen_ids = outputs.sequences[:, in_len:] if in_len > 0 else outputs.sequences
        text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        clean_text = _sanitize_ocr_text(text)
        if not clean_text:
            return "", 0.0

        step_probs: List[float] = []
        for logits in (outputs.scores or ()):
            probs = torch.softmax(logits[0].float(), dim=-1)
            step_probs.append(float(probs.max().item()))
        conf = float(sum(step_probs) / len(step_probs)) if step_probs else 0.80
        return clean_text, _clamp01(conf)

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        return [self.recognize_crop(crop) for crop in crops_rgb]


# ---------------------------------------------------------------------------
# HybridOCRBackend (2-Tier Router: Tier-1 RapidOCR -> Tier-2 TrOCR / PaddleOCR-VL)
# ---------------------------------------------------------------------------


class HybridOCRBackend:
    """2-tier OCR/HTR router: fast Tier-1 RapidOCR with optional Tier-2 escalation
    (``TrOCRHTRBackend`` or ``PaddleOCRVLBackend``)."""

    def __init__(
        self,
        *,
        tier1: Optional[OCRBackend] = None,
        tier2: Optional[OCRBackend] = None,
        enable_tier2: bool = True,
        tier2_backend: str = "trocr",
        escalate_thresh: float = 0.70,
        is_handwritten: bool = False,
        rapidocr_kwargs: Optional[Dict[str, Any]] = None,
        trocr_kwargs: Optional[Dict[str, Any]] = None,
        paddleocr_vl_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tier1: OCRBackend = tier1 if tier1 is not None else RapidOCRBackend(**(rapidocr_kwargs or {}))
        self.enable_tier2 = bool(enable_tier2)
        if tier2 is not None:
            self.tier2: Optional[OCRBackend] = tier2
        elif self.enable_tier2:
            t2_kind = str(tier2_backend or "trocr").strip().lower()
            if t2_kind in ("paddleocr_vl", "paddleocr-vl", "paddle_vl"):
                self.tier2 = PaddleOCRVLBackend(**(paddleocr_vl_kwargs or {}))
            elif t2_kind == "trocr":
                self.tier2 = TrOCRHTRBackend(**(trocr_kwargs or {}))
            else:
                raise ValueError(
                    f"Unknown tier2_backend {tier2_backend!r}; expected 'trocr' or 'paddleocr_vl'."
                )
        else:
            self.tier2 = None
        self.escalate_thresh = float(escalate_thresh)
        self.is_handwritten = bool(is_handwritten)
        if self.tier2 is None:
            self.name = "hybrid:rapidocr"
        elif isinstance(self.tier2, PaddleOCRVLBackend):
            self.name = "hybrid:rapidocr+paddleocr_vl"
        else:
            self.name = "hybrid:rapidocr+trocr"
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

    def detect_and_recognize_page(
        self,
        image_rgb: np.ndarray,
        *,
        is_handwritten: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Run full-page ``det+rec`` via Tier-1, escalating low-conf/HW boxes to Tier-2."""
        tier1_fn = getattr(self.tier1, "detect_and_recognize_page", None)
        if not callable(tier1_fn):
            raise NotImplementedError(
                f"Tier-1 backend {getattr(self.tier1, 'name', type(self.tier1).__name__)} "
                "does not support detect_and_recognize_page"
            )
        dets: List[Dict[str, Any]] = list(tier1_fn(image_rgb))
        hw_flag = self.is_handwritten if is_handwritten is None else bool(is_handwritten)
        if not (self.enable_tier2 and self.tier2 is not None) or not dets:
            return dets

        arr = _prepare_rgb_crop(image_rgb, min_side=1)
        if arr is None:
            return dets
        h_img, w_img = arr.shape[:2]
        out: List[Dict[str, Any]] = []
        for det in dets:
            t1_text = str(det.get("text", ""))
            t1_conf = _clamp01(float(det.get("conf", 0.0)))
            bbox = det.get("bbox", [0.0, 0.0, 0.0, 0.0])
            need_tier2 = hw_flag or t1_conf < self.escalate_thresh or not t1_text.strip()
            if not need_tier2:
                out.append({"bbox": list(bbox), "text": t1_text, "conf": t1_conf})
                continue

            px0 = max(0, int(round(float(bbox[0]) * w_img)) - 2)
            py0 = max(0, int(round(float(bbox[1]) * h_img)) - 2)
            px1 = min(w_img, max(px0 + 1, int(round(float(bbox[2]) * w_img)) + 2))
            py1 = min(h_img, max(py0 + 1, int(round(float(bbox[3]) * h_img)) + 2))
            tight_crop = arr[py0:py1, px0:px1]

            self.tier2_escalations += 1
            try:
                t2_text, t2_conf = self.tier2.recognize_crop(tight_crop)
                t2_clean = _sanitize_ocr_text(t2_text)
                if t2_clean and (t2_conf >= t1_conf or not t1_text.strip()):
                    out.append({"bbox": list(bbox), "text": t2_clean, "conf": _clamp01(t2_conf)})
                else:
                    out.append({"bbox": list(bbox), "text": t1_text, "conf": t1_conf})
            except Exception as exc:
                self.tier2_fallbacks += 1
                logger.debug("Tier-2 HTR unavailable on page detection, falling back to Tier-1: %s", exc)
                out.append({"bbox": list(bbox), "text": t1_text, "conf": t1_conf})
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_ocr_backend(name: Optional[str], **kwargs: Any) -> Optional[OCRBackend]:
    """Instantiate an OCR backend by name (``'none'``, ``'rapidocr'``, ``'trocr'``, ``'paddleocr_vl'``, ``'hybrid'``)."""
    if name is None:
        return None
    norm = str(name).strip().lower()
    if norm in ("", "none", "off", "false", "disabled"):
        return None
    if norm == "rapidocr":
        return RapidOCRBackend(**kwargs)
    if norm == "trocr":
        return TrOCRHTRBackend(**kwargs)
    if norm in ("paddleocr_vl", "paddleocr-vl", "paddle_vl"):
        return PaddleOCRVLBackend(**kwargs)
    if norm == "hybrid":
        return HybridOCRBackend(**kwargs)
    raise ValueError(
        f"Unknown OCR backend {name!r}; expected one of 'none', 'rapidocr', 'trocr', 'paddleocr_vl', 'hybrid'."
    )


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


_RECOVERED_AFFIX_TO_BEKERN: Dict[str, Optional[str]] = {
    "single": None,
    "begin": "lyr-beg",
    "middle": "lyr-mid",
    "end": "lyr-end",
}
_HYPHEN_AFFIX_TOKENS = frozenset({"lyr-beg", "lyr-mid", "lyr-end"})


def _parse_lyric_body_slots(
    body_tokens: Sequence[str],
) -> Optional[Tuple[List[str], List[Dict[str, Any]], List[int]]]:
    """Parse a ``<sys_lyr>`` body into ``(prefix_tokens, slots, text_slot_indices)``."""
    if not body_tokens:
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
    return prefix_tokens, slots, text_slot_indices


def _are_recovered_affixes_consistent(affixes: Sequence[str]) -> bool:
    """Return True if a sequence of ``single``/``begin``/``middle``/``end`` affixes is well-formed."""
    in_word = False
    for afx in affixes:
        if afx == "single":
            if in_word:
                return False
        elif afx == "begin":
            if in_word:
                return False
            in_word = True
        elif afx == "middle":
            if not in_word:
                return False
        elif afx == "end":
            if not in_word:
                return False
            in_word = False
        else:
            return False
    return not in_word


def _replace_lyric_body_from_recovered(
    body_tokens: Sequence[str],
    recovered_syllables: Sequence[Any],
) -> Optional[List[str]]:
    """Replace ``<sys_lyr>`` syllable payloads from ``lyric_ocr_stitch.RecoveredSyllable`` items.

    Requires an exact 1-to-1 match with the span's text-bearing ``@nidx`` slots,
    preserving every ``v=N`` verse marker, ``@nidx`` anchor, and existing ``lyr-*``
    affix verbatim (and applying recovered ``lyr-beg``/``lyr-mid``/``lyr-end``
    affixes when slots do not already carry them and the sequence is consistent).
    """
    if not body_tokens or not recovered_syllables:
        return None
    parsed = _parse_lyric_body_slots(body_tokens)
    if parsed is None:
        return None
    prefix_tokens, slots, text_slot_indices = parsed

    if len(recovered_syllables) != len(text_slot_indices):
        return None

    cleaned_texts: List[str] = []
    rec_affixes: List[str] = []
    for rec in recovered_syllables:
        clean_t = _sanitize_ocr_text(str(getattr(rec, "text", "")))
        if not clean_t or not validate_ocr_text_for_tag("<sys_lyr>", clean_t):
            return None
        cleaned_texts.append(clean_t)
        rec_affixes.append(str(getattr(rec, "affix", "single")))

    affixes_ok = _are_recovered_affixes_consistent(rec_affixes)
    slot_map: Dict[int, Tuple[str, str]] = {
        s_idx: (txt, afx)
        for s_idx, txt, afx in zip(text_slot_indices, cleaned_texts, rec_affixes)
    }

    out: List[str] = list(prefix_tokens)
    for idx, s in enumerate(slots):
        out.append(s["anchor"])
        out.extend(s["pre_affix"])
        if idx in slot_map:
            new_text, rec_afx = slot_map[idx]
            orig_toks = s["text_toks"]
            use_txt_prefix = bool(orig_toks) and all(t.startswith("txt_") for t in orig_toks)
            new_tok = f"txt_{new_text}" if use_txt_prefix else new_text
            out.append(new_tok)
            post_affix = list(s["post_affix"])
            has_existing_hyphen = bool(
                _HYPHEN_AFFIX_TOKENS.intersection(s["pre_affix"])
                or _HYPHEN_AFFIX_TOKENS.intersection(post_affix)
            )
            if not has_existing_hyphen and affixes_ok:
                mapped_afx = _RECOVERED_AFFIX_TO_BEKERN.get(rec_afx)
                if mapped_afx is not None:
                    post_affix.append(mapped_afx)
            out.extend(post_affix)
        else:
            out.extend(s["text_toks"])
            out.extend(s["post_affix"])
    return out


def _resolve_lyric_verse_number(
    open_tok: str,
    body_tokens: Sequence[str],
    reg: Mapping[str, Any],
) -> int:
    """Resolve 1-indexed verse number from ``musical_anchor.verse``, tag, or ``v=N`` token."""
    anchor = reg.get("musical_anchor") or {}
    raw_v = anchor.get("verse")
    if raw_v is not None:
        try:
            v_int = int(raw_v)
            if v_int >= 1:
                return v_int
        except (TypeError, ValueError):
            pass
    if open_tok.startswith("<sys_lyr:") and open_tok.endswith(">"):
        inner = open_tok[len("<sys_lyr:") : -1].strip()
        if inner.isdigit() and int(inner) >= 1:
            return int(inner)
    for tok in body_tokens:
        if _VERSE_RE.match(tok):
            digits = tok[2:] if tok.startswith("v=") else tok[1:]
            if digits.isdigit() and int(digits) >= 1:
                return int(digits)
            break
        if _ANCHOR_RE.match(tok):
            break
    return 1


def _replace_lyric_body(body_tokens: Sequence[str], ocr_text: str) -> Optional[List[str]]:
    """Safely refine ``<sys_lyr>`` syllable payloads while preserving every ``@nidx`` and ``lyr-*`` token.

    Returns ``None`` if OCR syllables cannot be safely aligned 1-to-1 to syllable slots,
    signaling the caller to retain the original OMR draft without corrupting onset alignment.
    """
    if not body_tokens or not ocr_text.strip():
        return None
    parsed = _parse_lyric_body_slots(body_tokens)
    if parsed is None:
        return None
    prefix_tokens, slots, text_slot_indices = parsed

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
# Full-Page Detection Spatial Matching & Per-Staff Subdivision
# ---------------------------------------------------------------------------


def _backend_supports_page_det(backend: Any) -> bool:
    """Return True if ``backend`` supports full-page ``detect_and_recognize_page``."""
    if backend is None:
        return False
    if isinstance(backend, HybridOCRBackend):
        return _backend_supports_page_det(getattr(backend, "tier1", None))
    return callable(getattr(backend, "detect_and_recognize_page", None))


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _box_inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _vertical_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iy0 = max(float(a[1]), float(b[1]))
    iy1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, iy1 - iy0)
    uy0 = min(float(a[1]), float(b[1]))
    uy1 = max(float(a[3]), float(b[3]))
    union = max(1e-9, uy1 - uy0)
    return inter / union


def _analyze_token_systems(tokens: Sequence[str]) -> Tuple[Dict[int, int], Dict[int, int], bool]:
    """Pre-scan bekern tokens for per-system staff counts and ``<part_name>`` counts."""
    staves_per_sys: Dict[int, int] = {}
    part_names_per_sys: Dict[int, int] = {}
    has_refinable = False

    sys_idx = 0
    cur_measure_staves = 1
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "<sys>":
            staves_per_sys[sys_idx] = max(staves_per_sys.get(sys_idx, 1), cur_measure_staves)
            sys_idx += 1
            cur_measure_staves = 1
            i += 1
            continue
        if tok == "<staff>" or (tok.startswith("<staff:") and tok.endswith(">")):
            cur_measure_staves += 1
            i += 1
            continue
        if tok.startswith("bar") and tok != "bar-rest":
            staves_per_sys[sys_idx] = max(staves_per_sys.get(sys_idx, 1), cur_measure_staves)
            cur_measure_staves = 1
            i += 1
            continue
        if _is_refinable_open_tag(tok):
            has_refinable = True
            if tok == "<part_name>":
                part_names_per_sys[sys_idx] = part_names_per_sys.get(sys_idx, 0) + 1
            j = i + 1
            while j < n and tokens[j] != TEXT_SPAN_CLOSE_TOKEN:
                j += 1
            i = j + 1 if j < n else n
            continue
        i += 1

    staves_per_sys[sys_idx] = max(staves_per_sys.get(sys_idx, 1), cur_measure_staves)
    return staves_per_sys, part_names_per_sys, has_refinable


def _subdivide_part_name_roi(
    bbox: Sequence[float],
    *,
    staff_idx: int,
    n_staves: int,
    sibling_part_bboxes: Sequence[Sequence[float]],
) -> List[float]:
    """Subdivide a system-height ``<part_name>`` band evenly by ``n_staves`` to avoid SATB collisions."""
    rx0, ry0, rx1, ry1 = [float(v) for v in bbox]
    if n_staves <= 1:
        return [rx0, ry0, rx1, ry1]

    h = max(1e-6, ry1 - ry0)
    has_overlapping_sibling = any(
        _vertical_iou(bbox, sb) >= 0.70 for sb in sibling_part_bboxes if sb is not bbox
    )
    is_tall_system_band = h >= max(0.10, 0.055 * float(n_staves))
    if not (has_overlapping_sibling or is_tall_system_band):
        return [rx0, ry0, rx1, ry1]

    band_h = h / float(n_staves)
    clamped_idx = max(0, min(n_staves - 1, int(staff_idx)))
    sub_y0 = _clamp01(ry0 + clamped_idx * band_h)
    sub_y1 = _clamp01(ry0 + (clamped_idx + 1) * band_h)
    return [rx0, sub_y0, rx1, sub_y1]


def _is_in_page_top_header_zone(
    det_bbox: Sequence[float],
    open_tok: str,
    reg: Mapping[str, Any],
    sys_idx: int,
) -> bool:
    """Return True if ``det_bbox`` lies in the page-top title/composer zone (``y < 0.10``)
    and should be excluded for this span.
    """
    if sys_idx > 1:
        return False
    det_cy = 0.5 * (float(det_bbox[1]) + float(det_bbox[3]))
    if det_cy >= 0.10:
        return False

    canon_tag = _canonical_open_tag(open_tok)
    if canon_tag in ("<tempo>", "<reh>"):
        reg_cls = str(reg.get("cls", ""))
        if reg_cls in ("tempo_prose", "section_header"):
            is_prose_head = (
                bool(reg.get("from_prose_head"))
                or str(reg.get("source", "")).lower() == "prose_layout_head"
                or (
                    reg.get("musical_anchor") is None
                    and isinstance(reg.get("bbox"), (list, tuple))
                    and len(reg["bbox"]) == 4
                    and float(reg["bbox"][3]) <= 0.12
                )
            )
            if is_prose_head:
                return False
    return True


def _match_page_det_for_span(
    open_tok: str,
    reg: Mapping[str, Any],
    page_dets: Sequence[Mapping[str, Any]],
    *,
    sys_idx: int,
    conf_thresh: float,
    used_det_indices: set,
    part_staff_idx: int = 0,
    part_n_staves: int = 1,
    sibling_part_bboxes: Sequence[Sequence[float]] = (),
) -> Optional[Tuple[str, float, List[int]]]:
    """Match a Layer-3 span region against full-page RapidOCR detections.

    Returns ``(matched_text, matched_conf, claimed_det_indices)`` or ``None`` if no
    valid high-confidence detection matches the span's spatial ROI and tag validator.
    """
    if not page_dets:
        return None
    raw_bbox = reg.get("bbox")
    if not isinstance(raw_bbox, (list, tuple, np.ndarray)) or len(raw_bbox) != 4:
        return None

    canon_tag = _canonical_open_tag(open_tok)
    rx0, ry0, rx1, ry1 = [float(v) for v in raw_bbox]

    # 1. <part_name>: per-staff vertical subdivision + closest left-margin box
    if canon_tag == "<part_name>":
        sx0, sy0, sx1, sy1 = _subdivide_part_name_roi(
            [rx0, ry0, rx1, ry1],
            staff_idx=part_staff_idx,
            n_staves=part_n_staves,
            sibling_part_bboxes=sibling_part_bboxes,
        )
        x_left = 0.5 * (sx0 + sx1)
        y_staff = 0.5 * (sy0 + sy1)
        search_box = [
            _clamp01(sx0 - 0.02),
            _clamp01(sy0 - 0.02),
            _clamp01(sx1 + 0.05),
            _clamp01(sy1 + 0.02),
        ]
        sub_box = [sx0, sy0, sx1, sy1]

        best: Optional[Tuple[float, int, str, float]] = None
        for d_idx, det in enumerate(page_dets):
            if d_idx in used_det_indices:
                continue
            conf = float(det.get("conf", 0.0))
            if conf < conf_thresh:
                continue
            txt = str(det.get("text", ""))
            if not validate_ocr_text_for_tag(canon_tag, txt):
                continue
            db = det["bbox"]
            dcx = 0.5 * (float(db[0]) + float(db[2]))
            dcy = 0.5 * (float(db[1]) + float(db[3]))
            if sy0 >= 0.08 and dcy < 0.08:
                continue
            d_area = max(1e-9, _box_area(db))
            in_search = (
                search_box[0] <= dcx <= search_box[2] and search_box[1] <= dcy <= search_box[3]
            )
            ov_search = _box_inter_area(db, search_box) / d_area
            if not in_search and ov_search < 0.25:
                continue
            cont_sub = _box_inter_area(db, sub_box) / d_area
            dist = math.hypot((dcx - x_left) * 0.5, (dcy - y_staff) * 3.0)
            score = 1.5 * cont_sub - 2.5 * dist + 0.2 * conf
            if best is None or score > best[0]:
                best = (score, d_idx, txt, conf)

        if best is None:
            return None
        return best[2], best[3], [best[1]]

    # 2. <sys_lyr>: collect lyric-strip detections, isolate main lyric row, sort L->R
    if canon_tag == "<sys_lyr>":
        strip_cy = 0.5 * (ry0 + ry1)
        strip_h = max(0.02, ry1 - ry0)
        y_lo = _clamp01(ry0 - 0.015)
        y_hi = _clamp01(ry1 + 0.015)
        x_lo = _clamp01(rx0 - 0.02)
        x_hi = _clamp01(rx1 + 0.02)

        cands: List[Tuple[int, float, float, str, float]] = []  # (d_idx, dcx, dcy, txt, conf)
        for d_idx, det in enumerate(page_dets):
            conf = float(det.get("conf", 0.0))
            if conf < conf_thresh:
                continue
            txt = str(det.get("text", ""))
            if not validate_ocr_text_for_tag(canon_tag, txt):
                continue
            db = det["bbox"]
            dcx = 0.5 * (float(db[0]) + float(db[2]))
            dcy = 0.5 * (float(db[1]) + float(db[3]))
            if not (y_lo <= dcy <= y_hi):
                continue
            if float(db[2]) < x_lo or float(db[0]) > x_hi:
                continue
            cands.append((d_idx, dcx, dcy, txt, conf))

        if not cands:
            return None

        # Cluster by vertical y_center so chords from an adjacent system cannot cross-talk
        row_tol = max(0.022, 0.35 * strip_h)
        cands.sort(key=lambda item: item[2])
        rows: List[List[Tuple[int, float, float, str, float]]] = []
        for item in cands:
            if not rows or abs(item[2] - rows[-1][-1][2]) > row_tol:
                rows.append([item])
            else:
                rows[-1].append(item)

        best_row = min(
            rows,
            key=lambda r: abs((sum(x[2] for x in r) / len(r)) - strip_cy),
        )
        best_row.sort(key=lambda item: item[1])  # left-to-right by x_center
        joined_text = _sanitize_ocr_text(" ".join(item[3] for item in best_row))
        avg_conf = float(sum(item[4] for item in best_row) / len(best_row))
        claimed = [item[0] for item in best_row]
        if not joined_text:
            return None
        return joined_text, _clamp01(avg_conf), claimed

    # 3. <tempo>, <dir>, <reh>, <harm>: exclude page-top header + tightest overlapping box
    pad_x = 0.025 if canon_tag == "<reh>" else (0.03 if canon_tag == "<harm>" else 0.04)
    pad_y = 0.02
    exp_box = [
        _clamp01(rx0 - pad_x),
        _clamp01(ry0 - pad_y),
        _clamp01(rx1 + pad_x),
        _clamp01(ry1 + pad_y),
    ]
    raw_box = [rx0, ry0, rx1, ry1]
    anchor = reg.get("musical_anchor") or {}
    ax = float(anchor["x_norm"]) if "x_norm" in anchor else 0.5 * (rx0 + rx1)
    ay = 0.5 * (ry0 + ry1)

    best_cand: Optional[Tuple[float, int, str, float]] = None
    for d_idx, det in enumerate(page_dets):
        conf = float(det.get("conf", 0.0))
        if conf < conf_thresh:
            continue
        txt = str(det.get("text", ""))
        if not validate_ocr_text_for_tag(canon_tag, txt):
            continue
        db = det["bbox"]
        if _is_in_page_top_header_zone(db, open_tok, reg, sys_idx):
            continue
        dcx = 0.5 * (float(db[0]) + float(db[2]))
        dcy = 0.5 * (float(db[1]) + float(db[3]))
        d_area = max(1e-9, _box_area(db))
        in_exp = exp_box[0] <= dcx <= exp_box[2] and exp_box[1] <= dcy <= exp_box[3]
        ov_exp = _box_inter_area(db, exp_box) / d_area
        if not in_exp and ov_exp < 0.25:
            continue

        inter_raw = _box_inter_area(db, raw_box)
        cont_raw = inter_raw / d_area
        union_raw = max(1e-9, d_area + _box_area(raw_box) - inter_raw)
        iou_raw = inter_raw / union_raw
        dist = math.hypot(dcx - ax, (dcy - ay) * 2.0)
        reuse_penalty = 0.40 if d_idx in used_det_indices else 0.0
        score = 2.0 * cont_raw + 1.0 * iou_raw - 2.5 * dist + 0.25 * conf - reuse_penalty
        if best_cand is None or score > best_cand[0]:
            best_cand = (score, d_idx, txt, conf)

    if best_cand is None:
        return None
    return best_cand[2], best_cand[3], [best_cand[1]]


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
    use_page_det: bool = True,
) -> Tuple[List[str], Dict[str, Any]]:
    """Refine Layer-3 ``bekern`` text spans in-place using an ``OCRBackend``.

    Walks ``<dir>``, ``<tempo>``, ``<reh>``, ``<part_name>``, ``<harm>``, and
    ``<sys_lyr>`` / ``<sys_lyr:*>`` spans delimited by ``</text_span>``.
    Enforces a strict one-way OMR -> OCR handoff with zero route-back wordlists.
    For ``<sys_lyr>`` spans with a valid non-dummy bbox, first runs
    ``lyric_ocr_stitch.recognize_lyric_corridor`` (1-verse slicing -> dash-free
    compacted stitching -> OCR -> advance-weighted syllable splitting) and falls
    back cleanly to ``page_det`` / ``crop_rec`` if the corridor yields no aligned
    syllables.
    When ``use_page_det=True`` and ``backend`` supports ``detect_and_recognize_page``,
    runs full-page ``det+rec`` ONCE per page and performs tight spatial matching,
    per-staff ``<part_name>`` subdivision, page-top header exclusion, and strict
    structural tag-specific validation.
    """
    t0 = time.perf_counter()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    page_det_active = bool(use_page_det) and _backend_supports_page_det(backend) and extract_crop_fn is None
    stats: Dict[str, Any] = {
        "ocr_regions_cropped": 0,
        "ocr_spans_replaced": 0,
        "ocr_spans_kept_omr": 0,
        "ocr_dummy_bbox_skipped": 0,
        "ocr_spans_rejected_validator": 0,
        "ocr_lyric_strips_stitched": 0,
        "ocr_lyric_syllables_recovered": 0,
        "ocr_spans_total": 0,
        "ocr_page_det_boxes": 0,
        "ocr_mode": "page_det" if page_det_active else "crop_rec",
        "ocr_ms": 0.0,
        "backend_name": backend_name,
    }

    if not tokens or backend is None:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return list(tokens), stats

    staves_per_sys, part_names_per_sys, has_refinable = _analyze_token_systems(tokens)
    if not has_refinable:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return list(tokens), stats

    page_dets: List[Dict[str, Any]] = []
    if page_det_active:
        if isinstance(backend, HybridOCRBackend):
            page_dets = backend.detect_and_recognize_page(image_rgb, is_handwritten=is_handwritten)
        else:
            page_dets = backend.detect_and_recognize_page(image_rgb)
        stats["ocr_page_det_boxes"] = len(page_dets)

    cropper = extract_crop_fn if extract_crop_fn is not None else _default_extract_crop
    regions_list = list(ocr_regions or ())
    used_region_indices: set = set()
    used_det_indices: set = set()

    # Collect per-system part_label bboxes for overlap detection during subdivision
    part_bboxes_by_sys: Dict[int, List[Sequence[float]]] = {}
    for reg in regions_list:
        if str(reg.get("cls", "")) == "part_label" and not (
            reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox"))
        ):
            r_anchor = reg.get("musical_anchor") or {}
            r_sys = int(r_anchor.get("system_index", 0))
            part_bboxes_by_sys.setdefault(r_sys, []).append(reg["bbox"])

    out_tokens: List[str] = []
    sys_idx = 0
    measure = 1
    span_idx = 0
    part_ordinal_by_sys: Dict[int, int] = {}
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

            part_ord = 0
            if open_tok == "<part_name>":
                part_ord = part_ordinal_by_sys.get(sys_idx, 0)
                part_ordinal_by_sys[sys_idx] = part_ord + 1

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
                canon_tag = _canonical_open_tag(open_tok)
                if reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
                    stats["ocr_dummy_bbox_skipped"] += 1
                    stats["ocr_spans_kept_omr"] += 1
                else:
                    stats["ocr_regions_cropped"] += 1
                    handled_by_lyric_stitch = False

                    # For <sys_lyr> spans, attempt dash-free compacted corridor stitching first
                    if _is_lyric_open_tag(open_tok):
                        try:
                            import lyric_ocr_stitch as _lyric_stitch

                            raw_corr = cropper(image_rgb, reg)
                            corr_arr = (
                                np.asarray(raw_corr.image)
                                if hasattr(raw_corr, "image")
                                else np.asarray(raw_corr)
                            )
                            if isinstance(backend, HybridOCRBackend):
                                _rec_fn = lambda c: backend.recognize_crop(
                                    c, is_handwritten=is_handwritten
                                )
                            else:
                                _rec_fn = backend.recognize_crop
                            per_verse_syls, _corr_stats = _lyric_stitch.recognize_lyric_corridor(
                                corr_arr,
                                _rec_fn,
                                strip_hyphens=True,
                                conf_thresh=float(conf_thresh),
                            )
                            if per_verse_syls:
                                verse_1idx = _resolve_lyric_verse_number(open_tok, body, reg)
                                if len(per_verse_syls) == 1:
                                    chosen_syls = per_verse_syls[0]
                                elif 1 <= verse_1idx <= len(per_verse_syls):
                                    chosen_syls = per_verse_syls[verse_1idx - 1]
                                else:
                                    chosen_syls = []
                                if chosen_syls:
                                    cand_body = _replace_lyric_body_from_recovered(body, chosen_syls)
                                    if cand_body is not None:
                                        refined_body = cand_body
                                        stats["ocr_spans_replaced"] += 1
                                        stats["ocr_lyric_strips_stitched"] += 1
                                        stats["ocr_lyric_syllables_recovered"] += len(chosen_syls)
                                        handled_by_lyric_stitch = True
                        except Exception as exc:
                            logger.debug("Lyric corridor stitch fallback for %s: %s", open_tok, exc)

                    if not handled_by_lyric_stitch:
                        clean_text = ""
                        ocr_conf = 0.0
                        claimed_dets: List[int] = []

                        if page_det_active:
                            r_anchor = reg.get("musical_anchor") or {}
                            eff_sys = int(r_anchor.get("system_index", sys_idx))
                            inferred_staves = staves_per_sys.get(
                                sys_idx,
                                staves_per_sys.get(1, 1) if sys_idx == 0 else 1,
                            )
                            if sys_idx == 0 and inferred_staves == 1 and 1 in staves_per_sys:
                                inferred_staves = staves_per_sys[1]
                            n_staves_raw = r_anchor.get("staff_count", r_anchor.get("n_staves"))
                            part_n_staves = (
                                max(1, int(n_staves_raw))
                                if n_staves_raw is not None
                                else max(1, inferred_staves, part_names_per_sys.get(sys_idx, 1))
                            )
                            staff_idx_raw = r_anchor.get("staff_index")
                            part_staff_idx = int(staff_idx_raw) if staff_idx_raw is not None else part_ord
                            sib_boxes = part_bboxes_by_sys.get(eff_sys) or part_bboxes_by_sys.get(0, ())

                            det_match = _match_page_det_for_span(
                                open_tok,
                                reg,
                                page_dets,
                                sys_idx=sys_idx,
                                conf_thresh=float(conf_thresh),
                                used_det_indices=used_det_indices,
                                part_staff_idx=part_staff_idx,
                                part_n_staves=part_n_staves,
                                sibling_part_bboxes=sib_boxes,
                            )
                            if det_match is not None:
                                clean_text, ocr_conf, claimed_dets = det_match
                        else:
                            raw_crop = cropper(image_rgb, reg)
                            crop_arr = (
                                np.asarray(raw_crop.image) if hasattr(raw_crop, "image") else np.asarray(raw_crop)
                            )
                            if isinstance(backend, HybridOCRBackend):
                                ocr_text, ocr_conf = backend.recognize_crop(
                                    crop_arr,
                                    is_handwritten=is_handwritten,
                                )
                            else:
                                ocr_text, ocr_conf = backend.recognize_crop(crop_arr)
                            clean_text = _sanitize_ocr_text(ocr_text)

                        if clean_text and float(ocr_conf) >= float(conf_thresh):
                            if not validate_ocr_text_for_tag(open_tok, clean_text):
                                stats["ocr_spans_rejected_validator"] += 1
                                stats["ocr_spans_kept_omr"] += 1
                            elif _is_lyric_open_tag(open_tok):
                                cand_body = _replace_lyric_body(body, clean_text)
                                if cand_body is not None:
                                    refined_body = cand_body
                                    stats["ocr_spans_replaced"] += 1
                                    used_det_indices.update(claimed_dets)
                                else:
                                    stats["ocr_spans_kept_omr"] += 1
                            else:
                                refined_body = _replace_non_lyric_body(body, clean_text)
                                stats["ocr_spans_replaced"] += 1
                                used_det_indices.update(claimed_dets)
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
    "PaddleOCRVLBackend",
    "HybridOCRBackend",
    "build_ocr_backend",
    "is_dummy_bbox",
    "validate_ocr_text_for_tag",
    "refine_bekern_with_ocr",
]
