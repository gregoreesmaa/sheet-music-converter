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

import inspect
import logging
import math
import re
import statistics
import threading
import time
import unicodedata
from pathlib import Path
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

from bekern_canon import strip_sys_lyr_text_tokens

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
    r"[A-G][#b\u266f\u266d]?"
    r"(?:maj|min|ma|mi|dim|aug|sus|add|dom|alt|mmaj|mM|m\u0394|m\u2206|m|M|\u0394|\u2206|\u00b0|\u00f8|\+|-)?"
    r"(?:(?:sus[24]?|add[0-9]{1,2})?"
    r"(?:[0-9]{1,2}(?:alt|sus[24]?|add[0-9]{1,2}|[#b\u266f\u266d+-][0-9]{1,2}|/[0-9]{1,2})*)?)"
    r"(?:\([^)]{1,12}\))?"
    r"(?:/[A-G][#b\u266f\u266d]?)?"
    r"|N\.?C\.?"
    r")$"
)

# Explicit transposition key qualifiers in multilingual <part_name> strings
_PART_NAME_TRANSPOSITION_PREP_RE = re.compile(
    r"\b(?:in|en|em)\s+(?:"
    r"B\s*[b\u266d]|E\s*[b\u266d]|A\s*[b\u266d]|D\s*[b\u266d]|G\s*[b\u266d]|"
    r"Si\s*[b\u266d]|Mi\s*[b\u266d]|La\s*[b\u266d]|"
    r"Es|As|Des|Ges|Fa|Re|Sol|Do|"
    r"[ABDFGCH]"
    r")(?:\b|(?=\s|$|[.,;:)\]]))",
    re.IGNORECASE,
)
_PART_NAME_TRANSPOSITION_KEY_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    r"B[b\u266d]|E[b\u266d]|A[b\u266d]|D[b\u266d]|G[b\u266d]|"
    r"[Ss]i[b\u266d]|[Mm]i[b\u266d]|[Ll]a[b\u266d]"
    r")(?![A-Za-z])"
)
_SIGNED_INT_RE = re.compile(r"^[+-]?\d+$")


def _part_name_has_transposition_qualifier(text: str) -> bool:
    """Return True if an OCR-verified ``<part_name>`` contains an explicit transposition key qualifier."""
    clean = _sanitize_ocr_text(text)
    if not clean:
        return False
    return bool(
        _PART_NAME_TRANSPOSITION_PREP_RE.search(clean)
        or _PART_NAME_TRANSPOSITION_KEY_RE.search(clean)
    )


def _normalize_part_name_for_cmp(text: str) -> str:
    """Normalize a ``<part_name>`` string for OMR-vs-OCR disagreement comparison."""
    clean = _sanitize_ocr_text(text).lower()
    clean = re.sub(r"[^0-9a-z\u00c0-\u024f\u266d\u266f]+", " ", clean)
    return _WS_RE.sub(" ", clean).strip()


def _strip_transpose_tokens(tokens: Sequence[str]) -> Tuple[List[str], int]:
    """Strip ``<transpose> dia chr [oct]`` token units from ``tokens``."""
    out: List[str] = []
    stripped = 0
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] == "<transpose>":
            step = 1
            if (
                i + 2 < n
                and _SIGNED_INT_RE.match(tokens[i + 1])
                and _SIGNED_INT_RE.match(tokens[i + 2])
            ):
                step = 3
                if i + 3 < n and _SIGNED_INT_RE.match(tokens[i + 3]):
                    step = 4
            stripped += 1
            i += step
            continue
        out.append(tokens[i])
        i += 1
    return out, stripped


def _normalize_harm_chord_candidate(text: str) -> str:
    """Collapse internal whitespace in short OCR chord candidates (e.g. 'Bb 6' -> 'Bb6')."""
    clean = _sanitize_ocr_text(text)
    if not clean or len(clean) > 20:
        return ""
    compact = _WS_RE.sub("", clean)
    if not compact or len(compact) > 16:
        return ""
    return compact

_METRONOME_RE = re.compile(r"=\s*\d{2,3}\b")
_OCR_METRONOME_BPM_RE = re.compile(r"=\s*(\d{2,3})\b")
_OMR_METRONOME_TOK_RE = re.compile(
    r"^(txt_)?((?:dotted-)?(?:breve|whole|half|quarter|eighth|16th|sixteenth|32nd|thirty-second|64th)(?:-dot)*)=(\d{2,3})$",
    re.IGNORECASE,
)
_METRONOME_BPM_MIN = 24
_METRONOME_BPM_MAX = 300
_METRONOME_BPM_CONF_THRESH = 0.70
# Closed-set musical dynamics resolve natively in bekern (`dyn-*`) and must never
# be accepted into <dir>/<tempo> OCR spans.
_CLOSED_SET_DYNAMICS = frozenset(
    {
        "p",
        "pp",
        "ppp",
        "pppp",
        "f",
        "ff",
        "fff",
        "ffff",
        "mp",
        "mf",
        "fp",
        "pf",
        "sf",
        "sfz",
        "sfp",
        "sfpp",
        "sffz",
        "fz",
        "rf",
        "rfz",
    }
)
_LYRIC_SHORTHAND_RE = re.compile(r"^(?://\.?|bis\.?|etc\.?)$", re.IGNORECASE)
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
        compact = _normalize_harm_chord_candidate(clean)
        if not compact:
            return False
        return bool(_HARM_CHORD_RE.match(compact))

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
        if clean.lower() in _CLOSED_SET_DYNAMICS:
            return False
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
        if _LYRIC_SHORTHAND_RE.match(clean):
            return True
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
    # Never allow raw bekern delimiters or control tokens inside OCR payload
    out = out.replace(TEXT_SPAN_CLOSE_TOKEN, " ")
    out = re.sub(r"<[^>]*>", " ", out)
    out = re.sub(r"(?<!\S)@\d+(?!\S)", " ", out)
    out = _WS_RE.sub(" ", out).strip()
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


def _normalize_rapidocr_rec_version(
    rec_version: Optional[str],
    *,
    ocr_version: str = "PPOCRV5",
    lang: str = "LATIN",
    model_type: str = "MOBILE",
) -> Tuple[str, str, str]:
    """Normalize shorthand ``rec_version`` (``'v5'`` / ``'v6'`` / ``'v4'``) into
    ``(ocr_version, lang, model_type)`` compatible with RapidOCR.

    ``rec_version='v6'`` selects ``PP-OCRv6_small`` (``PPOCRV6``, 52-lang unified
    ``CH``, ``SMALL``). ``rec_version='v5'`` preserves ``PP-OCRv5`` Latin ``MOBILE``.
    """
    eff_ver = str(ocr_version or "PPOCRV5").strip().upper()
    eff_lang = str(lang or "LATIN").strip().upper()
    eff_model = str(model_type or "MOBILE").strip().upper()

    if rec_version is not None:
        rv = str(rec_version).strip().lower()
        if rv in ("v6", "ppocrv6", "pp-ocrv6"):
            eff_ver = "PPOCRV6"
        elif rv in ("v5", "ppocrv5", "pp-ocrv5"):
            eff_ver = "PPOCRV5"
        elif rv in ("v4", "ppocrv4", "pp-ocrv4"):
            eff_ver = "PPOCRV4"
        else:
            raise ValueError(
                f"Unknown RapidOCR rec_version {rec_version!r}; expected 'v5', 'v6', or 'v4'."
            )

    if eff_ver == "PPOCRV6":
        if eff_lang == "LATIN":
            eff_lang = "CH"
        if eff_model not in ("TINY", "SMALL", "MEDIUM"):
            eff_model = "SMALL"
    return eff_ver, eff_lang, eff_model


def _build_rapidocr_params(
    *,
    lang: str,
    ver_name: str,
    model_type: str,
    use_det: bool,
    use_cls: bool,
    EngineType: Any,
    LangRec: Any,
    ModelType: Any,
    OCRVersion: Any,
) -> Dict[str, Any]:
    """Build RapidOCR init params for PP-OCRv4/v5/v6.

    When ``ver_name == "PPOCRV6"``, enables ``PPOCRV6`` for both Rec and Det
    (using ``ModelType.SMALL`` if ``MOBILE``/``SERVER`` was passed, and mapping
    ``LATIN`` -> ``CH`` for the unified 52-language PP-OCRv6_small model). For
    ``PPOCRV5``/``PPOCRV4``, pins Det to ``PPOCRV4`` + ``MOBILE`` and ensures
    Rec uses a v4/v5-compatible model type.
    """
    ver_key = str(ver_name).strip().upper()
    ver_enum = getattr(OCRVersion, ver_key)
    raw_lang_key = str(lang or "LATIN").strip().upper()
    if ver_key == "PPOCRV6" and raw_lang_key == "LATIN":
        raw_lang_key = "CH"
    lang_enum = _resolve_rapidocr_enum(LangRec, raw_lang_key, "CH" if ver_key == "PPOCRV6" else "LATIN")
    raw_model_key = str(model_type or "MOBILE").strip().upper()

    if ver_key == "PPOCRV6":
        v6_model_key = raw_model_key if raw_model_key in ("TINY", "SMALL", "MEDIUM") else "SMALL"
        rec_model_enum = _resolve_rapidocr_enum(ModelType, v6_model_key, "SMALL")
    else:
        v45_model_key = raw_model_key if raw_model_key in ("MOBILE", "SERVER") else "MOBILE"
        rec_model_enum = _resolve_rapidocr_enum(ModelType, v45_model_key, "MOBILE")

    params: Dict[str, Any] = {
        "Global.use_det": bool(use_det),
        "Global.use_cls": bool(use_cls),
        "Global.use_rec": True,
        "Rec.lang_type": lang_enum,
        "Rec.ocr_version": ver_enum,
        "Rec.model_type": rec_model_enum,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
    }
    if use_det:
        params["Det.engine_type"] = EngineType.ONNXRUNTIME
        if ver_key == "PPOCRV6":
            params["Det.ocr_version"] = OCRVersion.PPOCRV6
            params["Det.model_type"] = rec_model_enum
        else:
            params["Det.ocr_version"] = OCRVersion.PPOCRV4
            params["Det.model_type"] = ModelType.MOBILE
    return params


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

        versions_to_try = [ocr_version.upper()]
        if "PPOCRV4" not in versions_to_try:
            versions_to_try.append("PPOCRV4")

        last_err: Optional[Exception] = None
        for ver_name in versions_to_try:
            if not hasattr(OCRVersion, ver_name):
                continue
            params = _build_rapidocr_params(
                lang=lang,
                ver_name=ver_name,
                model_type=model_type,
                use_det=use_det,
                use_cls=use_cls,
                EngineType=EngineType,
                LangRec=LangRec,
                ModelType=ModelType,
                OCRVersion=OCRVersion,
            )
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
    """Apache-2.0 RapidOCR backend using PP-OCRv5 Latin or PP-OCRv6_small ONNX on CPU."""

    def __init__(
        self,
        *,
        lang: str = "LATIN",
        ocr_version: str = "PPOCRV5",
        rec_version: Optional[str] = None,
        model_type: str = "MOBILE",
        use_det: bool = False,
        use_cls: bool = False,
    ) -> None:
        eff_ver, eff_lang, eff_model = _normalize_rapidocr_rec_version(
            rec_version,
            ocr_version=ocr_version,
            lang=lang,
            model_type=model_type,
        )
        self.lang = eff_lang
        self.ocr_version = eff_ver
        self.rec_version = (
            "v6" if eff_ver == "PPOCRV6" else ("v4" if eff_ver == "PPOCRV4" else "v5")
        )
        self.model_type = eff_model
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

    def recognize_crop_with_char_x(
        self,
        crop_rgb: np.ndarray,
    ) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Run a single PP-OCRv5 ONNX recognition pass and extract exact CTC frame-x
        coordinates ``(char, x_px)`` in the input ``crop_rgb`` pixel coordinate space.

        Applies a mild ``1.35x`` horizontal stretch for narrow/dense crops
        (``w / h <= 6.5``) and maps ``x_px`` back by ``/ 1.35`` so packed identical
        narrow characters (e.g. ``iiii``) do not collapse CTC blanks.
        """
        base = _prepare_rgb_crop(crop_rgb, min_side=1)
        if base is None:
            return "", 0.0, []

        orig_h, orig_w = base.shape[:2]
        pad_y = max(0, (12 - orig_h + 1) // 2)
        pad_x = max(0, (12 - orig_w + 1) // 2)
        if pad_y > 0 or pad_x > 0:
            bg = int(np.median(base))
            work = np.ascontiguousarray(
                np.pad(base, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="constant", constant_values=bg)
            )
        else:
            work = base

        # Mild horizontal stretch for narrow/dense crops prevents CTC blank
        # collapse on packed identical narrow glyphs (e.g. "iiii" -> "iii").
        x_stretch = 1.0
        if work.shape[0] > 0:
            aspect = float(work.shape[1]) / float(work.shape[0])
            if aspect <= 4.0:
                x_stretch = 1.50
            elif aspect <= 6.5:
                x_stretch = 1.35
        if x_stretch > 1.0:
            import cv2

            stretched_w = max(1, int(round(work.shape[1] * x_stretch)))
            work = cv2.resize(work, (stretched_w, work.shape[0]), interpolation=cv2.INTER_CUBIC)

        engine = self._get_engine(use_det=False)
        text_rec = getattr(engine, "text_rec", None)
        if text_rec is None and hasattr(engine, "_load_rec_model"):
            engine._load_rec_model()
            text_rec = getattr(engine, "text_rec", None)
        if text_rec is None:
            txt, conf = self.recognize_crop(crop_rgb)
            return txt, conf, []

        work_h, work_w = work.shape[:2]
        _img_c, img_h, img_w = text_rec.rec_image_shape[:3]
        wh_ratio = float(work_w) / float(work_h)
        max_wh_ratio = max(float(img_w) / float(img_h), wh_ratio)
        norm_img = text_rec.resize_norm_img(work, max_wh_ratio)
        batch_in = norm_img[np.newaxis, ...].astype(np.float32)

        padded_w = int(norm_img.shape[2])
        resized_w = min(int(img_h * max_wh_ratio), int(math.ceil(img_h * wh_ratio)))
        resized_w = max(1, resized_w)

        idx_batch, prob_batch = text_rec.session.infer_argmax(batch_in)
        idxs = np.asarray(idx_batch[0]).reshape(-1)
        probs = np.asarray(prob_batch[0]).reshape(-1)
        num_frames = int(idxs.shape[0])
        if num_frames <= 0:
            return "", 0.0, []

        # Exact stride = padded_w / num_frames (8.0 for PP-OCRv5 Mobile Rec)
        stride = float(padded_w) / float(num_frames)
        px_per_frame = stride * (float(work_w) / float(resized_w)) / x_stretch

        post_op = text_rec.postprocess_op
        ignored = set(post_op.get_ignored_tokens())
        char_dict = post_op.character

        chars_with_x: List[Tuple[str, float]] = []
        raw_chars: List[str] = []
        run_confs: List[float] = []

        t = 0
        while t < num_frames:
            cid = int(idxs[t])
            if cid in ignored or cid < 0 or cid >= len(char_dict):
                t += 1
                continue
            t0 = t
            frame_probs = [float(probs[t])]
            while t + 1 < num_frames and int(idxs[t + 1]) == cid:
                t += 1
                frame_probs.append(float(probs[t]))
            t1 = t + 1
            ch = str(char_dict[cid])
            raw_chars.append(ch)
            run_confs.append(_clamp01(float(sum(frame_probs) / len(frame_probs))))
            x_px = (0.5 * (t0 + t1) * px_per_frame) - float(pad_x)
            x_px = max(0.0, min(float(orig_w), x_px))
            chars_with_x.append((ch, float(x_px)))
            t += 1

        clean_text = _sanitize_ocr_text("".join(raw_chars))
        if not clean_text:
            return "", 0.0, []
        mean_conf = _clamp01(float(sum(run_confs) / len(run_confs))) if run_confs else 0.0
        return clean_text, mean_conf, chars_with_x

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
_PADDLEOCR_VL_MODELS: Dict[Tuple[str, str, str], Tuple[Any, Any]] = {}

_VLM_LOOP_CHAR_RE = re.compile(r"(.)\1{9,}")
_VLM_LOOP_SHORT_RE = re.compile(r"(.{2,3}?)\1{5,}", re.IGNORECASE)
_VLM_LOOP_LONG_RE = re.compile(r"(.{4,32}?)\1{3,}", re.IGNORECASE)


def _is_vlm_loop(text: str) -> bool:
    """Detect degenerate VLM repetition loops while allowing short musical refrains (e.g. 'la la la la')."""
    s = _sanitize_ocr_text(text)
    if not s:
        return False
    if _VLM_LOOP_CHAR_RE.search(s) or _VLM_LOOP_SHORT_RE.search(s) or _VLM_LOOP_LONG_RE.search(s):
        return True
    words = s.split()
    if len(words) >= 12:
        uniq_ratio = len({w.lower() for w in words}) / float(len(words))
        if uniq_ratio < 0.25:
            return True
    return False


def _has_ink(
    crop_rgb: np.ndarray,
    *,
    min_contrast: float = 20.0,
    min_ink_pixels: int = 8,
) -> bool:
    """Return True if ``crop_rgb`` contains actual dark ink pixels (not empty whitespace)."""
    arr = _prepare_rgb_crop(crop_rgb, min_side=1)
    if arr is None:
        return False
    luma = (
        0.299 * arr[:, :, 0].astype(np.float32)
        + 0.587 * arr[:, :, 1].astype(np.float32)
        + 0.114 * arr[:, :, 2].astype(np.float32)
    )
    bg = float(np.percentile(luma, 90))
    fg = float(np.percentile(luma, 2))
    if (bg - fg) < min_contrast:
        return False
    ink_px = int(np.count_nonzero((bg - luma) >= min_contrast))
    req_px = min(int(min_ink_pixels), max(1, luma.size // 40))
    return ink_px >= req_px


def _resolve_vl_dtype(device: str, torch_dtype: Any) -> Any:
    import torch

    if torch_dtype is not None:
        return torch_dtype
    if str(device or "").strip().lower().startswith("cuda"):
        return torch.bfloat16
    return torch.float32


def _has_local_hf_cache(model_id: str) -> bool:
    """Return True if ``model_id`` is an existing local directory or cached in the local HF hub."""
    if not model_id:
        return False
    try:
        if Path(model_id).is_dir():
            return True
    except OSError:
        pass
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=str(model_id), filename="config.json")
        return isinstance(cached, str) and Path(cached).is_file()
    except Exception:
        return False


def _get_or_create_paddleocr_vl(
    model_id: str,
    device: str,
    torch_dtype: Any = None,
    local_files_only: bool = False,
) -> Tuple[Any, Any]:
    resolved_dtype = _resolve_vl_dtype(device, torch_dtype)
    key = (model_id, device, str(resolved_dtype))
    with _PADDLEOCR_VL_SINGLETON_LOCK:
        cached = _PADDLEOCR_VL_MODELS.get(key)
        if cached is not None:
            return cached

        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError(
                f"PaddleOCRVLBackend requires 'transformers' (unavailable): {exc}"
            ) from exc

        is_local = _has_local_hf_cache(model_id)
        if local_files_only and not is_local:
            raise RuntimeError(
                f"PaddleOCRVLBackend model {model_id!r} not found in local HuggingFace cache "
                "(local_files_only=True)."
            )

        model_cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
            transformers, "AutoModelForCausalLM", None
        )
        if model_cls is None:
            raise RuntimeError(
                "PaddleOCRVLBackend requires transformers.AutoModelForImageTextToText or AutoModelForCausalLM."
            )

        load_local_only = bool(local_files_only or is_local)
        try:
            processor = transformers.AutoProcessor.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=load_local_only,
            )
            model = model_cls.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=resolved_dtype,
                local_files_only=load_local_only,
            )
        except Exception as exc:
            if isinstance(exc, ImportError) or "requires the following packages" in str(exc):
                raise
            if load_local_only and not local_files_only:
                # Local cache incomplete (e.g. missing weights/processor files): retry online once.
                try:
                    processor = transformers.AutoProcessor.from_pretrained(
                        model_id,
                        trust_remote_code=True,
                    )
                    model = model_cls.from_pretrained(
                        model_id,
                        trust_remote_code=True,
                        torch_dtype=resolved_dtype,
                    )
                except Exception as remote_exc:
                    if isinstance(remote_exc, ImportError) or "requires the following packages" in str(remote_exc):
                        raise
                    raise RuntimeError(
                        f"Failed to load PaddleOCR-VL model {model_id!r}: {remote_exc}"
                    ) from remote_exc
            else:
                raise RuntimeError(
                    f"Failed to load PaddleOCR-VL model {model_id!r}: {exc}"
                ) from exc

        try:
            model.eval()
            if device and device != "cpu":
                model.to(device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to move PaddleOCR-VL model {model_id!r} to device={device!r}: {exc}"
            ) from exc

        pair = (processor, model)
        _PADDLEOCR_VL_MODELS[key] = pair
        return pair


class PaddleOCRVLBackend:
    """Lazy-loaded HuggingFace ``PaddlePaddle/PaddleOCR-VL`` (0.9B, Apache-2.0) VLM backend.

    Recommended Tier-2 GPU backend for 18c–21c multilingual European cursive/handwritten
    text (for CPU-only multilingual historical HTR, consider ``Kraken Party``, Apache-2.0).
    Defaults to ``torch.bfloat16`` on CUDA (~1.8 GB vs ~6 GB FP32) and guards against
    autoregressive repetition loops via ``repetition_penalty=1.15`` + ``_is_vlm_loop``.
    Strictly lazy-loaded via ``transformers`` on first recognition call when explicitly
    requested so unused Tier-2 backends incur zero download/RAM cost.
    """

    def __init__(
        self,
        *,
        model_id: str = "PaddlePaddle/PaddleOCR-VL",
        device: str = "cpu",
        max_new_tokens: int = 24,
        prompt: str = "OCR:",
        torch_dtype: Any = None,
        repetition_penalty: float = 1.15,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = str(model_id)
        self.device = str(device)
        self.max_new_tokens = int(max_new_tokens)
        self.prompt = str(prompt)
        self.torch_dtype = torch_dtype
        self.repetition_penalty = float(repetition_penalty)
        self.local_files_only = bool(local_files_only)
        self.name = f"paddleocr_vl:{self.model_id}"

    def is_cached(self) -> bool:
        """Return True if ``self.model_id`` is available locally (directory or HF cache)."""
        return _has_local_hf_cache(self.model_id)

    def unload(self) -> None:
        """Unload cached VLM weights to free GPU VRAM between two-pass stages."""
        import gc

        with _PADDLEOCR_VL_SINGLETON_LOCK:
            keys = [k for k in _PADDLEOCR_VL_MODELS if k[0] == self.model_id and k[1] == self.device]
            for k in keys:
                _PADDLEOCR_VL_MODELS.pop(k, None)
        gc.collect()
        if str(self.device).strip().lower().startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def recognize_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        arr = _prepare_rgb_crop(crop_rgb)
        if arr is None or not _has_ink(arr):
            return "", 0.0

        import torch
        from PIL import Image

        processor, model = _get_or_create_paddleocr_vl(
            self.model_id,
            self.device,
            torch_dtype=self.torch_dtype,
            local_files_only=self.local_files_only,
        )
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

        eff_max_new_tokens = int(self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=eff_max_new_tokens,
                use_cache=True,
                repetition_penalty=self.repetition_penalty,
                return_dict_in_generate=True,
                output_scores=True,
            )

        in_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        gen_ids = outputs.sequences[:, in_len:] if in_len > 0 else outputs.sequences
        text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        clean_text = _sanitize_ocr_text(text)
        if not clean_text or _is_vlm_loop(clean_text):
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
        rec_version: Optional[str] = None,
        rapidocr_kwargs: Optional[Dict[str, Any]] = None,
        trocr_kwargs: Optional[Dict[str, Any]] = None,
        paddleocr_vl_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        eff_rapid_kw = dict(rapidocr_kwargs or {})
        if rec_version is not None and "rec_version" not in eff_rapid_kw:
            eff_rapid_kw["rec_version"] = rec_version
        self.tier1: OCRBackend = tier1 if tier1 is not None else RapidOCRBackend(**eff_rapid_kw)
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
        self._tier2_disabled: bool = False
        self._tier2_consec_failures: int = 0
        self._tier2_successes: int = 0
        self._tier2_accepts_max_new_tokens: bool = False
        if self.tier2 is not None:
            try:
                self._tier2_accepts_max_new_tokens = (
                    "max_new_tokens" in inspect.signature(self.tier2.recognize_crop).parameters
                )
            except (TypeError, ValueError):
                self._tier2_accepts_max_new_tokens = False

    def _tier2_available(self) -> bool:
        return bool(self.enable_tier2 and self.tier2 is not None and not self._tier2_disabled)

    def _invoke_tier2_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        assert self.tier2 is not None
        if max_new_tokens is not None and self._tier2_accepts_max_new_tokens:
            return self.tier2.recognize_crop(crop_rgb, max_new_tokens=max_new_tokens)  # type: ignore[call-arg]
        return self.tier2.recognize_crop(crop_rgb)

    def _record_tier2_success(self) -> None:
        self._tier2_successes += 1
        self._tier2_consec_failures = 0

    def _record_tier2_failure(self, exc: Exception) -> None:
        self.tier2_fallbacks += 1
        self._tier2_consec_failures += 1
        msg = str(exc)
        is_missing_dep = (
            isinstance(exc, ImportError)
            or isinstance(getattr(exc, "__cause__", None), ImportError)
            or "requires the following packages" in msg
            or "No module named" in msg
        )
        if not self._tier2_disabled and (
            is_missing_dep or (self._tier2_consec_failures >= 3 and self._tier2_successes == 0)
        ):
            self._tier2_disabled = True
            logger.warning(
                "Disabling Tier-2 OCR backend (%s) after %s: %s",
                getattr(self.tier2, "name", type(self.tier2).__name__),
                (
                    "missing dependency/ImportError"
                    if is_missing_dep
                    else f"{self._tier2_consec_failures} consecutive failures with 0 successes"
                ),
                exc,
            )

    def recognize_crop(
        self,
        crop_rgb: np.ndarray,
        *,
        is_handwritten: Optional[bool] = None,
        multiline: bool = False,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        if isinstance(self.tier1, RapidOCRBackend):
            t1_text, t1_conf = self.tier1.recognize_crop(crop_rgb, multiline=multiline)
        else:
            t1_text, t1_conf = self.tier1.recognize_crop(crop_rgb)

        hw_flag = self.is_handwritten if is_handwritten is None else bool(is_handwritten)
        need_tier2 = (
            self._tier2_available()
            and (hw_flag or t1_conf < self.escalate_thresh or not t1_text.strip())
            and _has_ink(crop_rgb)
        )
        if not need_tier2:
            return t1_text, t1_conf

        self.tier2_escalations += 1
        try:
            t2_text, t2_conf = self._invoke_tier2_crop(crop_rgb, max_new_tokens=max_new_tokens)
            self._record_tier2_success()
            if t2_text.strip() and (t2_conf >= t1_conf or not t1_text.strip()):
                return t2_text, t2_conf
            return t1_text, t1_conf
        except Exception as exc:
            self._record_tier2_failure(exc)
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

    def recognize_crop_with_char_x(
        self,
        crop_rgb: np.ndarray,
        *,
        is_handwritten: Optional[bool] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Delegate direct CTC frame-x extraction to Tier-1, escalating to Tier-2 on HW/low-conf."""
        t1_fn = getattr(self.tier1, "recognize_crop_with_char_x", None)
        if callable(t1_fn):
            t1_text, t1_conf, t1_chars = t1_fn(crop_rgb)
        else:
            t1_text, t1_conf = self.tier1.recognize_crop(crop_rgb)
            t1_chars = []

        hw_flag = self.is_handwritten if is_handwritten is None else bool(is_handwritten)
        need_tier2 = (
            self._tier2_available()
            and (hw_flag or t1_conf < self.escalate_thresh or not t1_text.strip())
            and _has_ink(crop_rgb)
        )
        if not need_tier2:
            return t1_text, t1_conf, t1_chars

        self.tier2_escalations += 1
        try:
            t2_text, t2_conf = self._invoke_tier2_crop(crop_rgb, max_new_tokens=max_new_tokens)
            self._record_tier2_success()
            if t2_text.strip() and (t2_conf >= t1_conf or not t1_text.strip()):
                return t2_text, t2_conf, []
            return t1_text, t1_conf, t1_chars
        except Exception as exc:
            self._record_tier2_failure(exc)
            logger.debug("Tier-2 HTR unavailable in recognize_crop_with_char_x, falling back to Tier-1: %s", exc)
            return t1_text, t1_conf, t1_chars

    def detect_and_recognize_page(
        self,
        image_rgb: np.ndarray,
        *,
        is_handwritten: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Run full-page ``det+rec`` via Tier-1 ONLY.

        Tier-2 escalation is intentionally skipped on raw unfiltered full-page
        DBNet detections; ``refine_bekern_with_ocr()`` escalates strictly on
        real non-dummy Layer-3 span ROIs (missed or low-confidence).
        """
        del is_handwritten
        tier1_fn = getattr(self.tier1, "detect_and_recognize_page", None)
        if not callable(tier1_fn):
            raise NotImplementedError(
                f"Tier-1 backend {getattr(self.tier1, 'name', type(self.tier1).__name__)} "
                "does not support detect_and_recognize_page"
            )
        return list(tier1_fn(image_rgb))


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

    # 1. Exact span_index / span_idx match (top-level or inside musical_anchor)
    for r_idx, reg in enumerate(ocr_regions):
        if r_idx in used_indices:
            continue
        anchor = reg.get("musical_anchor") or {}
        reg_span_idx = reg.get("span_index")
        if reg_span_idx is None:
            reg_span_idx = reg.get("span_idx")
        anchor_span_idx = anchor.get("span_index")
        if anchor_span_idx is None:
            anchor_span_idx = anchor.get("span_idx")
        if reg_span_idx == span_idx or anchor_span_idx == span_idx:
            return r_idx, reg

    # Extract draft text (non-lyric spans only) & note indices for disambiguation
    if canon_tag == "<sys_lyr>":
        draft_str = ""
    else:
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
        if canon_tag != "<sys_lyr>":
            reg_draft = str(reg.get("omr_draft", "")).strip().lower()
            if draft_str and reg_draft and reg_draft == draft_str:
                score += 5

        if best_cand is None or score > best_cand[0]:
            best_cand = (score, r_idx, reg)

    if best_cand is not None:
        return best_cand[1], best_cand[2]
    return None


def _strip_lyric_text_tokens(body_tokens: Sequence[str]) -> List[str]:
    """Retain ONLY structural lyric tokens (verse markers, ``@nidx`` anchors, and ``lyr-*`` affixes)."""
    return [
        tok
        for tok in body_tokens
        if _VERSE_RE.match(tok) or _ANCHOR_RE.match(tok) or tok in LYRIC_AFFIX_TOKENS
    ]


def _has_omr_metronome_token(body_tokens: Sequence[str]) -> bool:
    """Return True if ``body_tokens`` contains a closed-set OMR metronome mark (e.g. ``quarter=120``)."""
    return any(_OMR_METRONOME_TOK_RE.match(tok) is not None for tok in body_tokens)


def _refine_metronome_tempo_body(
    body_tokens: Sequence[str],
    ocr_text: str,
    ocr_conf: float,
    *,
    bpm_conf_thresh: float = _METRONOME_BPM_CONF_THRESH,
) -> Optional[Tuple[List[str], bool]]:
    """Preserve closed-set OMR metronome note-unit tokens (e.g. ``quarter=120``) in ``<tempo>``.

    Never lets OCR overwrite ``quarter=120`` with literal ``= 120`` (which drops the note-unit
    glyph). Only updates the numeric BPM digits when OCR matches ``=\\s*(\\d{2,3})`` with
    confidence ``>= bpm_conf_thresh`` and ``24 <= bpm <= 300``.

    Returns ``None`` if ``body_tokens`` does not contain a metronome token; otherwise returns
    ``(updated_body, changed)``.
    """
    if not _has_omr_metronome_token(body_tokens):
        return None
    orig = list(body_tokens)
    if float(ocr_conf) < float(bpm_conf_thresh):
        return orig, False
    m_bpm = _OCR_METRONOME_BPM_RE.search(str(ocr_text or ""))
    if m_bpm is None:
        return orig, False
    bpm = int(m_bpm.group(1))
    if not (_METRONOME_BPM_MIN <= bpm <= _METRONOME_BPM_MAX):
        return orig, False

    updated: List[str] = []
    for tok in orig:
        m_tok = _OMR_METRONOME_TOK_RE.match(tok)
        if m_tok is not None:
            prefix = m_tok.group(1) or ""
            unit = m_tok.group(2)
            updated.append(f"{prefix}{unit}={bpm}")
        else:
            updated.append(tok)
    return updated, (updated != orig)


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
_LEADING_VERSE_NUM_RE = re.compile(r"^\d+[.)]\s*")


def _fold_syllable_for_sim(text: str) -> str:
    """Fold case and combining diacritics so 'Blüm' vs 'Blum' scores 1.0."""
    decomp = unicodedata.normalize("NFKD", str(text or ""))
    base = "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn")
    return base.lower().strip()


def _syllable_similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in ``[0.0, 1.0]`` between two syllable strings."""
    sa = _fold_syllable_for_sim(a)
    sb = _fold_syllable_for_sim(b)
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    la, lb = len(sa), len(sb)
    prev = list(range(lb + 1))
    for i, ca in enumerate(sa, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(sb, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - (float(prev[lb]) / float(max(la, lb)))


def _minmax_normalize_coords(coords: Sequence[float]) -> List[float]:
    if not coords:
        return []
    lo = min(coords)
    hi = max(coords)
    span = hi - lo
    if span <= 1e-6:
        return [float(x) for x in coords]
    return [(float(x) - lo) / span for x in coords]


def _extract_slot_x_norms_with_flag(
    text_slot_indices: Sequence[int],
    slots: Sequence[Mapping[str, Any]],
    musical_anchor: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[float], bool]:
    """Resolve per-slot normalized x-positions and whether all values are synthetic uniform fallback."""
    n_slots = len(text_slot_indices)
    if n_slots == 0:
        return [], True
    fallback = [(float(j) + 0.5) / float(n_slots) for j in range(n_slots)]
    if not isinstance(musical_anchor, Mapping):
        return fallback, True
    anchor_syls = musical_anchor.get("syllables")
    if not isinstance(anchor_syls, Sequence) or isinstance(anchor_syls, (str, bytes)):
        return fallback, True

    # Try note_index lookup first, then positional index
    by_nidx: Dict[int, float] = {}
    pos_xs: List[Optional[float]] = []
    for entry in anchor_syls:
        if not isinstance(entry, Mapping):
            pos_xs.append(None)
            continue
        raw_x = entry.get("x_norm")
        x_val: Optional[float] = None
        if raw_x is not None:
            try:
                xf = float(raw_x)
                if math.isfinite(xf):
                    x_val = xf
            except (TypeError, ValueError):
                x_val = None
        pos_xs.append(x_val)
        raw_ni = entry.get("note_index")
        if raw_ni is not None and x_val is not None:
            try:
                by_nidx[int(raw_ni)] = x_val
            except (TypeError, ValueError):
                pass

    out: List[float] = []
    any_real = False
    for j, s_idx in enumerate(text_slot_indices):
        anchor_tok = str(slots[s_idx].get("anchor", ""))
        x_found: Optional[float] = None
        if anchor_tok.startswith("@") and anchor_tok[1:].isdigit():
            x_found = by_nidx.get(int(anchor_tok[1:]))
        if x_found is None and j < len(pos_xs) and pos_xs[j] is not None:
            x_found = pos_xs[j]
        if x_found is None:
            out.append(fallback[j])
        else:
            any_real = True
            out.append(float(x_found))
    return out, (not any_real)


def _extract_slot_x_norms(
    text_slot_indices: Sequence[int],
    slots: Sequence[Mapping[str, Any]],
    musical_anchor: Optional[Mapping[str, Any]] = None,
) -> List[float]:
    """Resolve per-slot normalized x-positions from ``musical_anchor['syllables']``
    or uniform fallback ``(j + 0.5) / N``.
    """
    xs, _ = _extract_slot_x_norms_with_flag(text_slot_indices, slots, musical_anchor)
    return xs


def _align_syllables_monotonic_dp(
    ocr_syllables: Sequence[Tuple[str, float]],
    omr_slots: Sequence[Tuple[str, float]],
    *,
    corridor_x_range: Optional[Tuple[float, float]] = None,
    x_note_is_synthetic: bool = False,
) -> Optional[Dict[int, str]]:
    """Monotonic Needleman-Wunsch DP aligner for ``M != N`` lyric syllable recovery.

    Inputs:
      - ``ocr_syllables``: sequence of ``(ocr_text, x_ocr)``
      - ``omr_slots``: sequence of ``(slot_text, x_note)`` (empty string under Always-OCR)

    Returns ``{slot_j: ocr_text}`` for committed matched slots (leaving unmatched
    slots empty under Always-OCR), or ``None`` if any anti-shift safety guard
    aborts the line.
    """
    if not ocr_syllables or not omr_slots:
        return None

    ocr_items: List[Tuple[str, float]] = [
        (_sanitize_ocr_text(str(txt)), float(x)) for txt, x in ocr_syllables
    ]
    # Strip leading verse numbers (e.g. "1.", "2)") from the first OCR token
    if ocr_items:
        stripped_first = _LEADING_VERSE_NUM_RE.sub("", ocr_items[0][0]).strip()
        if stripped_first:
            ocr_items[0] = (stripped_first, ocr_items[0][1])
        else:
            ocr_items = ocr_items[1:]
    ocr_items = [(txt, x) for txt, x in ocr_items if txt]

    m = len(ocr_items)
    n = len(omr_slots)
    if m == 0 or n == 0:
        return None

    # Anti-shift guard 1: reject excessive syllable-count divergence
    if abs(m - n) > max(3, math.ceil(0.35 * n)):
        return None

    x_ocr = [float(x) for _, x in ocr_items]
    x_note = [float(x) for _, x in omr_slots]
    if (
        corridor_x_range is not None
        and not x_note_is_synthetic
        and len(corridor_x_range) == 2
        and float(corridor_x_range[1]) > float(corridor_x_range[0])
    ):
        rx0, rx1 = float(corridor_x_range[0]), float(corridor_x_range[1])
        span_x = rx1 - rx0
        x_ocr = [rx0 + x * span_x for x in x_ocr]
    elif x_note_is_synthetic and corridor_x_range is None and min(m, n) >= 3:
        x_ocr = _minmax_normalize_coords(x_ocr)
        x_note = _minmax_normalize_coords(x_note)

    anchor_only = all(not str(t or "").strip() for t, _ in omr_slots)

    # Precompute pair scores S(i, j) and |dx|
    pair_scores: List[List[float]] = [[0.0] * n for _ in range(m)]
    pair_dxs: List[List[float]] = [[0.0] * n for _ in range(m)]
    for i in range(m):
        txt_i = ocr_items[i][0]
        xi = x_ocr[i]
        for j in range(n):
            dx = abs(xi - x_note[j])
            pair_dxs[i][j] = dx
            if anchor_only:
                if dx > 0.25:
                    pair_scores[i][j] = -math.inf
                else:
                    pair_scores[i][j] = 1.0 - dx / 0.18
            else:
                sim = _syllable_similarity(txt_i, omr_slots[j][0])
                if dx > 0.25 and sim < 0.50:
                    pair_scores[i][j] = -math.inf
                else:
                    pair_scores[i][j] = 0.55 * (1.0 - dx / 0.18) + 0.45 * sim

    # Needleman-Wunsch DP with gap penalty -0.15
    gap = -0.15
    dp: List[List[float]] = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt: List[List[int]] = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up, 2=left
    for i in range(1, m + 1):
        dp[i][0] = i * gap
        bt[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j * gap
        bt[0][j] = 2

    for i in range(1, m + 1):
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        row_sc = pair_scores[i - 1]
        for j in range(1, n + 1):
            best = prev_dp[j] + gap
            move = 1
            cand_left = row_dp[j - 1] + gap
            if cand_left > best:
                best = cand_left
                move = 2
            s_ij = row_sc[j - 1]
            if math.isfinite(s_ij):
                cand_diag = prev_dp[j - 1] + s_ij
                if cand_diag >= best:
                    best = cand_diag
                    move = 0
            row_dp[j] = best
            row_bt[j] = move

    # Backtrack matched pairs
    matched: List[Tuple[int, int, float, float]] = []
    ci, cj = m, n
    while ci > 0 or cj > 0:
        move = bt[ci][cj]
        if move == 0 and ci > 0 and cj > 0:
            matched.append((ci - 1, cj - 1, pair_scores[ci - 1][cj - 1], pair_dxs[ci - 1][cj - 1]))
            ci -= 1
            cj -= 1
        elif move == 1 and ci > 0:
            ci -= 1
        elif cj > 0:
            cj -= 1
        else:
            break
    matched.reverse()

    # Anti-shift guard 2: minimum matched fraction
    if len(matched) < math.ceil(0.5 * min(m, n)):
        return None

    # Anti-shift guard 3: offset consistency around median_dx
    signed_dxs = [x_ocr[i] - x_note[j] for i, j, _, _ in matched]
    median_dx = float(statistics.median(signed_dxs))
    n_viol = sum(1 for d in signed_dxs if abs(d - median_dx) > 0.16)
    if (float(n_viol) / float(len(matched))) > 0.30:
        return None

    # Commit only confident/well-aligned matched pairs; unmatched slots remain empty
    committed: Dict[int, str] = {}
    for i, j, score, dx in matched:
        if score >= 0.35 or dx <= 0.12:
            committed[j] = ocr_items[i][0]

    return committed if committed else None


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

    if all(not s["text_toks"] for s in slots):
        # Lyrics-free OMR structural anchors: every slot (including `@k lyr-ext`
        # single-syllable extenders) receives OCR text.
        text_slot_indices = list(range(len(slots)))
    else:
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
    *,
    musical_anchor: Optional[Mapping[str, Any]] = None,
    corridor_bbox: Optional[Sequence[float]] = None,
) -> Optional[List[str]]:
    """Replace ``<sys_lyr>`` syllable payloads from ``lyric_ocr_stitch.RecoveredSyllable`` items.

    Uses exact 1-to-1 replacement when ``M == N``, and falls back to the monotonic
    Needleman-Wunsch DP aligner (``_align_syllables_monotonic_dp``) with anti-shift
    guards when ``M != N``, preserving every ``v=N`` verse marker, ``@nidx`` anchor,
    and existing ``lyr-*`` affix while omitting text on unmatched slots (Always-OCR).
    """
    if not body_tokens or not recovered_syllables:
        return None
    parsed = _parse_lyric_body_slots(body_tokens)
    if parsed is None:
        return None
    prefix_tokens, slots, text_slot_indices = parsed

    if len(recovered_syllables) == len(text_slot_indices):
        cleaned_texts: List[str] = []
        rec_affixes: List[str] = []
        for rec in recovered_syllables:
            clean_t = _sanitize_ocr_text(str(getattr(rec, "text", "")))
            if not clean_t or not validate_ocr_text_for_tag("<sys_lyr>", clean_t):
                return None
            cleaned_texts.append(clean_t)
            rec_affixes.append(str(getattr(rec, "affix", "single")))

        affixes_ok = _are_recovered_affixes_consistent(rec_affixes)
        slot_map: Dict[int, Tuple[str, Optional[str]]] = {
            s_idx: (txt, afx if affixes_ok else None)
            for s_idx, txt, afx in zip(text_slot_indices, cleaned_texts, rec_affixes)
        }
    else:
        n_rec = len(recovered_syllables)
        ocr_pairs: List[Tuple[str, float]] = []
        for idx, rec in enumerate(recovered_syllables):
            raw_t = _sanitize_ocr_text(str(getattr(rec, "text", "")))
            raw_x = getattr(rec, "x_center_norm", None)
            x_val = (float(idx) + 0.5) / float(n_rec)
            if raw_x is not None:
                try:
                    xf = float(raw_x)
                    if math.isfinite(xf):
                        x_val = xf
                except (TypeError, ValueError):
                    pass
            if raw_t:
                ocr_pairs.append((raw_t, x_val))

        slot_x_norms, x_note_is_synthetic = _extract_slot_x_norms_with_flag(
            text_slot_indices, slots, musical_anchor
        )
        omr_pairs: List[Tuple[str, float]] = [
            ("", slot_x_norms[j])
            for j in range(len(text_slot_indices))
        ]
        corridor_x_range: Optional[Tuple[float, float]] = None
        if (
            corridor_bbox is not None
            and len(corridor_bbox) >= 4
            and float(corridor_bbox[2]) > float(corridor_bbox[0])
        ):
            corridor_x_range = (float(corridor_bbox[0]), float(corridor_bbox[2]))
        committed = _align_syllables_monotonic_dp(
            ocr_pairs,
            omr_pairs,
            corridor_x_range=corridor_x_range,
            x_note_is_synthetic=x_note_is_synthetic,
        )
        if not committed:
            return None

        slot_map = {}
        for j, txt in committed.items():
            clean_t = _sanitize_ocr_text(txt)
            if clean_t and validate_ocr_text_for_tag("<sys_lyr>", clean_t):
                slot_map[text_slot_indices[j]] = (clean_t, None)
        if not slot_map:
            return None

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
            if not has_existing_hyphen and rec_afx is not None:
                mapped_afx = _RECOVERED_AFFIX_TO_BEKERN.get(rec_afx)
                if mapped_afx is not None:
                    post_affix.append(mapped_afx)
            out.extend(post_affix)
        else:
            # Always-OCR policy: never leak OMR lyric text on unmatched slots.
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
        if inner.startswith("v="):
            inner = inner[2:]
        elif inner.startswith("v"):
            inner = inner[1:]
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


def _replace_lyric_body(
    body_tokens: Sequence[str],
    ocr_text: str,
    *,
    musical_anchor: Optional[Mapping[str, Any]] = None,
    ocr_x_norms: Optional[Sequence[float]] = None,
) -> Optional[List[str]]:
    """Safely refine ``<sys_lyr>`` syllable payloads while preserving every ``@nidx`` and ``lyr-*`` token.

    Uses exact 1-to-1 matching, word-group hyphen splitting, or monotonic
    Needleman-Wunsch DP alignment (``_align_syllables_monotonic_dp``) with anti-shift
    guards when ``M != N``. Returns ``None`` if alignment is unsafe, signaling the
    caller to omit lyric text (retaining only structural anchors under Always-OCR).
    """
    if not body_tokens or not ocr_text.strip():
        return None
    parsed = _parse_lyric_body_slots(body_tokens)
    if parsed is None:
        return None
    prefix_tokens, slots, text_slot_indices = parsed

    ocr_syls = _split_ocr_syllables(ocr_text)
    slot_replacements: Optional[Dict[int, str]] = None

    if len(ocr_syls) == len(text_slot_indices):
        slot_replacements = {
            s_idx: syl for s_idx, syl in zip(text_slot_indices, ocr_syls)
        }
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

        if len(ocr_words) == len(word_groups) and any(len(g) > 1 for g in word_groups):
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
                    weights = [1] * len(grp)
                    candidate.extend(_split_word_by_weights(clean_word, weights))
            if ok and len(candidate) == len(text_slot_indices):
                slot_replacements = {
                    s_idx: syl for s_idx, syl in zip(text_slot_indices, candidate)
                }

        # Monotonic NW DP fallback when M != N: REQUIRE real per-token ocr_x_norms
        # so melismatic bars never misalign on synthetic uniform x-coordinates.
        if slot_replacements is None and ocr_syls:
            if ocr_x_norms is not None and len(ocr_x_norms) == len(ocr_syls):
                ocr_xs = [float(x) for x in ocr_x_norms]
                slot_xs, x_note_is_synthetic = _extract_slot_x_norms_with_flag(
                    text_slot_indices, slots, musical_anchor
                )
                omr_pairs = [
                    ("", slot_xs[j])
                    for j in range(len(text_slot_indices))
                ]
                committed = _align_syllables_monotonic_dp(
                    list(zip(ocr_syls, ocr_xs)),
                    omr_pairs,
                    x_note_is_synthetic=x_note_is_synthetic,
                )
                if committed:
                    filtered = {
                        text_slot_indices[j]: txt
                        for j, txt in committed.items()
                        if validate_ocr_text_for_tag("<sys_lyr>", txt)
                    }
                    if filtered:
                        slot_replacements = filtered

    if not slot_replacements:
        return None

    # Rebuild lyric body preserving every verse marker, @nidx anchor, and lyr-* affix verbatim
    out: List[str] = list(prefix_tokens)
    for idx, s in enumerate(slots):
        out.append(s["anchor"])
        out.extend(s["pre_affix"])
        if idx in slot_replacements:
            orig_toks = s["text_toks"]
            use_txt_prefix = bool(orig_toks) and all(t.startswith("txt_") for t in orig_toks)
            new_tok = f"txt_{slot_replacements[idx]}" if use_txt_prefix else slot_replacements[idx]
            out.append(new_tok)
        # Always-OCR policy: never emit s["text_toks"] on unmatched slots.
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
    seen_non_header = False
    cur_measure_staves = 1
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.startswith("<schema:"):
            i += 1
            continue
        if tok == "<sys>":
            if seen_non_header:
                staves_per_sys[sys_idx] = max(staves_per_sys.get(sys_idx, 1), cur_measure_staves)
                sys_idx += 1
                cur_measure_staves = 1
            i += 1
            continue
        seen_non_header = True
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
    if canon_tag == "<harm>":
        # Chord symbols above system 0 can legitimately sit at y < 0.10; strict
        # _HARM_CHORD_RE validation already excludes page titles and composer lines.
        raw_bb = reg.get("bbox")
        if isinstance(raw_bb, (list, tuple, np.ndarray)) and len(raw_bb) == 4 and float(raw_bb[1]) < 0.12:
            return False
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


_SYS_LYR_PURE_NUMERIC_RE = re.compile(r"\d{1,3}")
_SYS_LYR_FRETBOARD_GLYPH_RE = re.compile(r"[o0xX\s]{1,6}")


def _is_sys_lyr_page_det_artifact(
    txt: str,
    det_bbox: Sequence[float],
    *,
    part_label_bboxes: Sequence[Sequence[float]] = (),
    staff_left_margin: Optional[float] = None,
) -> bool:
    """Return True if a ``page_det`` box is a non-lyric layout artifact for ``<sys_lyr>``.

    Excludes left-margin part-label boxes (``x0 < 0.08 and x1 < 0.16``,
    ``x1 < staff_left_margin``, or ``>= 20%`` area overlap with any ``part_label`` box),
    bare measure numbers (``\\d{1,3}``), and bare guitar-fretboard open/muted string
    markers (``[o0xX\\s]{1,6}``).
    """
    bx0, bx1 = float(det_bbox[0]), float(det_bbox[2])
    if bx0 < 0.08 and bx1 < 0.16:
        return True
    if staff_left_margin is not None and bx1 < float(staff_left_margin):
        return True
    if part_label_bboxes:
        d_area = max(1e-9, _box_area(det_bbox))
        for pb in part_label_bboxes:
            if len(pb) >= 4 and (_box_inter_area(det_bbox, pb) / d_area) >= 0.20:
                return True
    clean_txt = _sanitize_ocr_text(txt)
    if not clean_txt:
        return True
    if _SYS_LYR_PURE_NUMERIC_RE.fullmatch(clean_txt):
        return True
    if _SYS_LYR_FRETBOARD_GLYPH_RE.fullmatch(clean_txt):
        return True
    if clean_txt.lower() in _CLOSED_SET_DYNAMICS:
        return True
    return False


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
    lyric_corridor_bboxes: Sequence[Sequence[float]] = (),
    sys_y_band: Optional[Tuple[float, float]] = None,
    lyric_verse: Optional[int] = None,
    staff_left_margin: Optional[float] = None,
    anchor_x_override: Optional[float] = None,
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

        cands: List[Tuple[int, float, float, str, float, float, float]] = []  # (d_idx, dcx, dcy, txt, conf, bx0, bx1)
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
            if _is_sys_lyr_page_det_artifact(
                txt,
                db,
                part_label_bboxes=sibling_part_bboxes,
                staff_left_margin=staff_left_margin,
            ):
                continue
            bx0, bx1 = float(db[0]), float(db[2])
            dcx = 0.5 * (bx0 + bx1)
            dcy = 0.5 * (float(db[1]) + float(db[3]))
            if not (y_lo <= dcy <= y_hi):
                continue
            if bx1 < x_lo or bx0 > x_hi:
                continue
            cands.append((d_idx, dcx, dcy, txt, conf, bx0, bx1))

        if cands:
            # Cluster by vertical y_center (capped tol + x-overlap guard so stacked verses stay separate)
            row_tol = min(0.028, max(0.020, 0.30 * strip_h))
            cands.sort(key=lambda item: item[2])
            rows: List[List[Tuple[int, float, float, str, float, float, float]]] = []
            for item in cands:
                _, _, dcy, _, _, bx0, bx1 = item
                if (
                    not rows
                    or abs(dcy - rows[-1][-1][2]) > row_tol
                    or any(min(bx1, p[6]) - max(bx0, p[5]) > 0.02 for p in rows[-1])
                ):
                    rows.append([item])
                else:
                    rows[-1].append(item)

            interior_rows = [
                r for r in rows if ry0 <= (sum(x[2] for x in r) / len(r)) <= ry1
            ]
            cand_rows = interior_rows if interior_rows else rows
            eff_verse = (
                int(lyric_verse)
                if lyric_verse is not None and int(lyric_verse) >= 1
                else _resolve_lyric_verse_number(open_tok, (), reg)
            )
            if len(cand_rows) == 1:
                chosen_row = cand_rows[0]
            elif len(interior_rows) >= 2:
                # Multiple distinct lyric lines inside the corridor: assign top-to-bottom by verse
                # (earlier verses already claimed via used_det_indices, so eff_verse==1 takes [0]).
                chosen_row = cand_rows[min(len(cand_rows) - 1, max(0, eff_verse - 1))]
            else:
                chosen_row = min(
                    cand_rows,
                    key=lambda r: abs((sum(x[2] for x in r) / len(r)) - strip_cy),
                )
            best_row = [item[:5] for item in chosen_row]
        elif sys_y_band is not None:
            # Expanded fallback across the full system y-band (+-0.05) using already-computed
            # page_dets so tilted/shifted vocal lyric lines inside the system band are captured.
            sb_y0 = _clamp01(float(sys_y_band[0]))
            sb_y1 = max(sb_y0 + 0.02, _clamp01(float(sys_y_band[1])))
            exp_y_lo = _clamp01(min(ry0, sb_y0) - 0.05)
            exp_y_hi = _clamp01(max(ry1, sb_y1) + 0.05)

            exp_cands: List[Tuple[int, float, float, str, float, float, float]] = []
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
                if _is_in_page_top_header_zone(db, open_tok, reg, sys_idx):
                    continue
                if _is_sys_lyr_page_det_artifact(
                    txt,
                    db,
                    part_label_bboxes=sibling_part_bboxes,
                    staff_left_margin=staff_left_margin,
                ):
                    continue
                bx0, bx1 = float(db[0]), float(db[2])
                dcx = 0.5 * (bx0 + bx1)
                dcy = 0.5 * (float(db[1]) + float(db[3]))
                if not (exp_y_lo <= dcy <= exp_y_hi):
                    continue
                if bx1 < x_lo or bx0 > x_hi:
                    continue
                exp_cands.append((d_idx, dcx, dcy, txt, conf, bx0, bx1))

            if not exp_cands:
                return None

            exp_cands.sort(key=lambda item: item[2])
            exp_rows: List[List[Tuple[int, float, float, str, float, float, float]]] = []
            for item in exp_cands:
                _, dcx, dcy, _, _, bx0, bx1 = item
                best_r_idx = -1
                best_r_dy = float("inf")
                for r_i, r in enumerate(exp_rows):
                    # Stacked verses overlap horizontally; words on one tilted line are x-disjoint.
                    if any(min(bx1, p[6]) - max(bx0, p[5]) > 0.02 for p in r):
                        continue
                    nearest_p = min(r, key=lambda p: abs(dcx - p[1]))
                    dy = abs(dcy - nearest_p[2])
                    dx = abs(dcx - nearest_p[1])
                    slope_tol = max(0.025, 0.12 * dx)
                    if dy <= slope_tol and dy < best_r_dy:
                        best_r_dy = dy
                        best_r_idx = r_i
                if best_r_idx >= 0:
                    exp_rows[best_r_idx].append(item)
                else:
                    exp_rows.append([item])

            best_exp_row = max(
                exp_rows,
                key=lambda r: (
                    min(len(r), 4) * 0.25
                    + (max(x[6] for x in r) - min(x[5] for x in r))
                    - 0.30 * abs((sum(x[2] for x in r) / len(r)) - strip_cy)
                ),
            )
            best_row = [item[:5] for item in best_exp_row]
        else:
            return None

        best_row.sort(key=lambda item: item[1])  # left-to-right by x_center
        joined_text = _sanitize_ocr_text(" ".join(item[3] for item in best_row))
        avg_conf = float(sum(item[4] for item in best_row) / len(best_row))
        claimed = [item[0] for item in best_row]
        if not joined_text:
            return None
        return joined_text, _clamp01(avg_conf), claimed

    # 3. <tempo>, <dir>, <reh>, <harm>: exclude page-top header + tightest overlapping box
    is_dir_or_tempo = canon_tag in ("<dir>", "<tempo>")
    if (
        canon_tag == "<tempo>"
        and sys_idx <= 1
        and ry0 < 0.03
        and (ry1 - ry0) < 0.05
        and not bool(reg.get("from_prose_head"))
        and str(reg.get("source", "")).lower() != "prose_layout_head"
    ):
        ry0 = _clamp01(max(0.0, ry0 - 0.04))
        ry1 = _clamp01(min(1.0, max(ry0 + 0.08, 0.18)))
    pad_x = 0.08 if canon_tag == "<harm>" else (0.025 if (canon_tag == "<reh>" or is_dir_or_tempo) else 0.03)
    pad_y = 0.04 if canon_tag == "<harm>" else (0.015 if is_dir_or_tempo else 0.02)
    exp_box = [
        _clamp01(rx0 - pad_x),
        _clamp01(ry0 - pad_y),
        _clamp01(rx1 + pad_x),
        _clamp01(ry1 + pad_y),
    ]
    raw_box = [rx0, ry0, rx1, ry1]
    anchor = reg.get("musical_anchor") or {}
    if anchor_x_override is not None and math.isfinite(float(anchor_x_override)):
        ax = float(anchor_x_override)
    elif "x_norm" in anchor:
        ax = float(anchor["x_norm"])
    else:
        ax = 0.5 * (rx0 + rx1)
    ay = 0.5 * (ry0 + ry1)

    best_cand: Optional[Tuple[float, int, str, float]] = None
    for d_idx, det in enumerate(page_dets):
        if is_dir_or_tempo and d_idx in used_det_indices:
            continue
        conf = float(det.get("conf", 0.0))
        if conf < conf_thresh:
            continue
        txt = str(det.get("text", ""))
        if not validate_ocr_text_for_tag(canon_tag, txt):
            continue
        db = det["bbox"]
        if _is_in_page_top_header_zone(db, open_tok, reg, sys_idx):
            continue
        # Strictly geometric guard: exclude left part-name margin boxes from <dir>/<tempo>
        if is_dir_or_tempo and float(db[0]) < 0.08 and float(db[2]) < 0.16:
            continue
        dcx = 0.5 * (float(db[0]) + float(db[2]))
        dcy = 0.5 * (float(db[1]) + float(db[3]))
        # Strictly geometric guard: exclude boxes inside known lyric corridors from <dir>/<tempo>
        if is_dir_or_tempo and lyric_corridor_bboxes:
            in_lyric_corr = any(
                float(lb[1]) <= dcy <= float(lb[3])
                and float(db[2]) > float(lb[0])
                and float(db[0]) < float(lb[2])
                for lb in lyric_corridor_bboxes
            )
            if in_lyric_corr:
                continue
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
        if is_dir_or_tempo and dist > 0.18 and cont_raw < 0.50:
            continue
        reuse_penalty = 0.40 if d_idx in used_det_indices else 0.0
        score = 2.0 * cont_raw + 1.0 * iou_raw - 2.5 * dist + 0.25 * conf - reuse_penalty
        if best_cand is None or score > best_cand[0]:
            best_cand = (score, d_idx, txt, conf)

    if best_cand is None:
        return None
    return best_cand[2], best_cand[3], [best_cand[1]]


def _extract_page_det_lyric_x_norms(
    page_dets: Sequence[Mapping[str, Any]],
    claimed_dets: Sequence[int],
) -> Optional[List[float]]:
    """Compute per-syllable normalized x-centers from L->R ``page_det`` lyric boxes.

    For single-syllable boxes, returns the exact box ``x_center``; for multi-syllable
    boxes (e.g. ``"Blüm-lein"`` or ``"foo bar"``), interpolates linearly across
    ``[x0, x1]`` proportional to syllable character length.
    """
    if not claimed_dets:
        return None
    xs: List[float] = []
    for d_idx in claimed_dets:
        if d_idx < 0 or d_idx >= len(page_dets):
            return None
        det = page_dets[d_idx]
        db = det.get("bbox")
        if not isinstance(db, (list, tuple, np.ndarray)) or len(db) != 4:
            return None
        bx0, bx1 = float(db[0]), float(db[2])
        box_txt = _sanitize_ocr_text(str(det.get("text", "")))
        box_syls = _split_ocr_syllables(box_txt)
        if not box_syls:
            continue
        if len(box_syls) == 1:
            xs.append(0.5 * (bx0 + bx1))
        else:
            lens = [max(1, len(s)) for s in box_syls]
            tot = float(sum(lens))
            acc = 0.0
            for ln in lens:
                center_frac = (acc + 0.5 * float(ln)) / tot
                xs.append(bx0 + center_frac * (bx1 - bx0))
                acc += float(ln)
    return xs if xs else None


# ---------------------------------------------------------------------------
# Musical Topology, Staff Routing & Intra-Bar X-to-Onset Alignment
# ---------------------------------------------------------------------------

_WORD_DUR_BEATS: Dict[str, float] = {
    "longa": 16.0,
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}
_COMPACT_KERN_RE = re.compile(r"^(\d+)(\.*)(.*)$")
_TIME_SIG_RE = re.compile(r"^time-(\d+)-(\d+)$")
_VOICE_TOK_RE = re.compile(r"^voice-(\d+)$")
_PITCH_STEPS = frozenset({"A", "B", "C", "D", "E", "F", "G"})


class _NoteEvent:
    """Single pitched note anchor inside a ``bekern`` system."""

    __slots__ = (
        "nidx",
        "sys_idx",
        "meas_idx",
        "staff_idx",
        "part_idx",
        "onset_beats",
        "dur_beats",
        "is_chord",
        "x_norm",
    )

    def __init__(
        self,
        *,
        nidx: int,
        sys_idx: int,
        meas_idx: int,
        staff_idx: int,
        part_idx: int,
        onset_beats: float,
        dur_beats: float,
        is_chord: bool = False,
        x_norm: float = 0.5,
    ) -> None:
        self.nidx = int(nidx)
        self.sys_idx = int(sys_idx)
        self.meas_idx = int(meas_idx)
        self.staff_idx = int(staff_idx)
        self.part_idx = int(part_idx)
        self.onset_beats = float(onset_beats)
        self.dur_beats = float(dur_beats)
        self.is_chord = bool(is_chord)
        self.x_norm = float(x_norm)


class _SystemGeometry:
    """Parsed musical structure and estimated horizontal measure bounds for one ``<sys>``."""

    __slots__ = (
        "sys_idx",
        "n_measures",
        "n_staves",
        "staff_to_part",
        "notes",
        "note_by_nidx",
        "measure_durations",
        "measure_event_counts",
        "measure_x_bounds",
        "explicit_mbounds",
    )

    def __init__(
        self,
        *,
        sys_idx: int,
        n_measures: int,
        n_staves: int,
        staff_to_part: Dict[int, int],
        notes: List[_NoteEvent],
        measure_durations: List[float],
        measure_event_counts: List[int],
        measure_x_bounds: List[Tuple[float, float]],
        explicit_mbounds: bool = False,
    ) -> None:
        self.sys_idx = int(sys_idx)
        self.n_measures = int(n_measures)
        self.n_staves = int(n_staves)
        self.staff_to_part = dict(staff_to_part)
        self.notes = list(notes)
        self.note_by_nidx: Dict[int, _NoteEvent] = {n.nidx: n for n in self.notes}
        self.measure_durations = list(measure_durations)
        self.measure_event_counts = list(measure_event_counts)
        self.measure_x_bounds = list(measure_x_bounds)
        self.explicit_mbounds = bool(explicit_mbounds)


def estimate_system_measure_x_bounds(
    measure_durations: Sequence[float],
    measure_event_counts: Sequence[int],
    *,
    sys_x0: float = 0.08,
    sys_x1: float = 0.96,
) -> List[Tuple[float, float]]:
    """Estimate proportional normalized ``[(mx0, mx1), ...]`` bounds for measures in a system.

    Handles single-bar systems (spanning ``[sys_x0, sys_x1]``) and empty/``bar-rest``
    measures (preserving a minimum width floor so subsequent bars do not shift left).
    """
    n_meas = max(len(measure_durations), len(measure_event_counts))
    if n_meas <= 0:
        return []
    x0 = _clamp01(float(sys_x0))
    x1 = _clamp01(float(sys_x1))
    if x1 <= x0 + 1e-4:
        x0, x1 = 0.08, 0.96
    if n_meas == 1:
        return [(x0, x1)]

    raw_weights: List[float] = []
    for m in range(n_meas):
        dur = float(measure_durations[m]) if m < len(measure_durations) else 4.0
        ev = int(measure_event_counts[m]) if m < len(measure_event_counts) else 0
        if ev <= 0:
            raw_weights.append(0.0)
        else:
            w = max(1.0, 0.45 * max(1.0, dur) + 0.55 * float(ev))
            raw_weights.append(w)

    pos_weights = [w for w in raw_weights if w > 0.0]
    mean_pos = float(sum(pos_weights) / len(pos_weights)) if pos_weights else 2.5
    empty_floor = max(1.0, 0.65 * mean_pos)

    eff_weights: List[float] = []
    for m, rw in enumerate(raw_weights):
        w = rw if rw > 0.0 else empty_floor
        if m == 0:
            w += 0.35  # clef/key/time prefix inside first measure of system
        eff_weights.append(w)

    total_w = max(1e-6, sum(eff_weights))
    span = x1 - x0
    bounds: List[Tuple[float, float]] = []
    acc = 0.0
    for m, w in enumerate(eff_weights):
        bx0 = x0 + (acc / total_w) * span
        acc += w
        bx1 = x1 if m == n_meas - 1 else (x0 + (acc / total_w) * span)
        bounds.append((bx0, bx1))
    return bounds


def _parse_bekern_systems_geometry(
    tokens: Sequence[str],
    *,
    measure_x_bounds_by_sys: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None,
) -> Dict[int, _SystemGeometry]:
    """Parse ``bekern`` tokens per ``<sys>`` into pitched-note anchors and measure geometry."""
    if not tokens:
        return {}

    # Split tokens into per-system slices identically to _analyze_token_systems
    sys_slices: Dict[int, List[str]] = {}
    cur_sys = 0
    seen_non_header = False
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.startswith("<schema:"):
            i += 1
            continue
        if tok == "<sys>":
            if seen_non_header:
                cur_sys += 1
            i += 1
            continue
        seen_non_header = True
        sys_slices.setdefault(cur_sys, []).append(tok)
        i += 1

    out: Dict[int, _SystemGeometry] = {}
    for s_idx, s_toks in sys_slices.items():
        staff_to_part: Dict[int, int] = {}
        cur_part = -1
        staff_defs_seen = 0
        part_seen = False

        notes: List[_NoteEvent] = []
        meas_dur_map: Dict[int, float] = {}
        meas_onsets_map: Dict[int, set] = {}
        nidx = 0
        meas_idx = 0
        staff_idx = 0
        max_staff_seen = 0
        has_meas_content = False
        time_sig_beats = 4.0

        voice_cursors: Dict[Tuple[int, int], float] = {}
        last_onset: Dict[Tuple[int, int], float] = {}
        cur_voice = 1
        pending_chord = False
        pending_grace = False

        def _commit_measure_tail() -> None:
            if meas_idx not in meas_dur_map:
                meas_dur_map[meas_idx] = max(0.0, max((v for v in voice_cursors.values()), default=0.0))

        k = 0
        m_len = len(s_toks)
        while k < m_len:
            tk = s_toks[k]
            if _is_refinable_open_tag(tk):
                k += 1
                while k < m_len and s_toks[k] != TEXT_SPAN_CLOSE_TOKEN:
                    k += 1
                k += 1
                continue

            if tk == "<part>":
                if part_seen:
                    cur_part += 1
                else:
                    part_seen = True
                    cur_part = 0
                k += 1
                continue

            if tk == "<staff-def>":
                if not part_seen:
                    cur_part = 0
                staff_to_part[staff_defs_seen] = max(0, cur_part)
                staff_defs_seen += 1
                k += 1
                continue

            tm = _TIME_SIG_RE.match(tk)
            if tm is not None:
                num = max(1, int(tm.group(1)))
                den = max(1, int(tm.group(2)))
                time_sig_beats = float(num) * (4.0 / float(den))
                k += 1
                continue

            if tk == "<staff>" or (tk.startswith("<staff:") and tk.endswith(">")):
                staff_idx += 1
                max_staff_seen = max(max_staff_seen, staff_idx)
                cur_voice = 1
                pending_chord = False
                pending_grace = False
                has_meas_content = True
                k += 1
                continue

            if tk.startswith("bar") and tk != "bar-rest":
                _commit_measure_tail()
                # Check if another non-span musical token follows before end of system
                look = k + 1
                more_music = False
                while look < m_len:
                    ltk = s_toks[look]
                    if _is_refinable_open_tag(ltk):
                        look += 1
                        while look < m_len and s_toks[look] != TEXT_SPAN_CLOSE_TOKEN:
                            look += 1
                        look += 1
                        continue
                    more_music = True
                    break
                if more_music:
                    meas_idx += 1
                    staff_idx = 0
                    cur_voice = 1
                    voice_cursors.clear()
                    last_onset.clear()
                    pending_chord = False
                    pending_grace = False
                    has_meas_content = False
                k += 1
                continue

            vm = _VOICE_TOK_RE.match(tk)
            if vm is not None:
                cur_voice = max(1, int(vm.group(1)))
                pending_chord = False
                k += 1
                continue

            if tk == "<chord>":
                pending_chord = True
                k += 1
                continue

            if tk == "grace":
                pending_grace = True
                k += 1
                continue

            if tk == "bar-rest":
                has_meas_content = True
                meas_dur_map[meas_idx] = max(meas_dur_map.get(meas_idx, 0.0), time_sig_beats)
                pending_chord = False
                pending_grace = False
                k += 1
                continue

            if tk in _WORD_DUR_BEATS:
                has_meas_content = True
                base_dur = _WORD_DUR_BEATS[tk]
                # Scan contiguous event tokens up to next structural/duration/event boundary
                scan = k + 1
                n_dots = 0
                is_rest = False
                is_pitched = False
                while scan < m_len:
                    stk = s_toks[scan]
                    if (
                        stk in _WORD_DUR_BEATS
                        or stk in ("<chord>", "<staff>", "bar-rest", "<part>", "<staff-def>")
                        or (stk.startswith("<staff:") and stk.endswith(">"))
                        or (stk.startswith("bar") and stk != "bar-rest")
                        or _VOICE_TOK_RE.match(stk) is not None
                        or _is_refinable_open_tag(stk)
                        or stk == TEXT_SPAN_CLOSE_TOKEN
                    ):
                        break
                    if stk == "dot":
                        n_dots += 1
                    elif stk == "rest":
                        is_rest = True
                    elif stk in _PITCH_STEPS:
                        is_pitched = True
                    scan += 1

                dur = base_dur * (2.0 - (0.5 ** n_dots)) if n_dots > 0 else base_dur
                sv_key = (staff_idx, cur_voice)
                cursor = voice_cursors.get(sv_key, 0.0)
                if pending_chord:
                    onset = last_onset.get(sv_key, cursor)
                else:
                    onset = cursor
                if not pending_chord and not pending_grace:
                    voice_cursors[sv_key] = cursor + dur
                    last_onset[sv_key] = onset
                    meas_dur_map[meas_idx] = max(meas_dur_map.get(meas_idx, 0.0), cursor + dur)
                elif pending_grace and not pending_chord:
                    last_onset[sv_key] = onset

                if is_pitched and not is_rest:
                    part_idx = staff_to_part.get(staff_idx, staff_idx if not staff_to_part else 0)
                    notes.append(
                        _NoteEvent(
                            nidx=nidx,
                            sys_idx=s_idx,
                            meas_idx=meas_idx,
                            staff_idx=staff_idx,
                            part_idx=part_idx,
                            onset_beats=onset,
                            dur_beats=dur,
                            is_chord=pending_chord,
                        )
                    )
                    meas_onsets_map.setdefault(meas_idx, set()).add(round(onset, 4))
                    nidx += 1

                pending_chord = False
                pending_grace = False
                k = scan
                continue

            # Compact kern note/rest (e.g. "4c", "8.g#", "4r")
            cm = _COMPACT_KERN_RE.match(tk)
            if cm is not None and cm.group(3):
                denom = max(1, int(cm.group(1)))
                dots = len(cm.group(2))
                rest_body = cm.group(3)
                is_rest = "r" in rest_body.lower() and not any(ch in rest_body for ch in "abcdefgABCDEFG")
                is_pitched = any(ch in rest_body for ch in "abcdefgABCDEFG")
                if is_rest or is_pitched:
                    has_meas_content = True
                    base_dur = 4.0 / float(denom)
                    dur = base_dur * (2.0 - (0.5 ** dots)) if dots > 0 else base_dur
                    sv_key = (staff_idx, cur_voice)
                    cursor = voice_cursors.get(sv_key, 0.0)
                    onset = last_onset.get(sv_key, cursor) if pending_chord else cursor
                    if not pending_chord and not pending_grace:
                        voice_cursors[sv_key] = cursor + dur
                        last_onset[sv_key] = onset
                        meas_dur_map[meas_idx] = max(meas_dur_map.get(meas_idx, 0.0), cursor + dur)
                    if is_pitched and not is_rest:
                        part_idx = staff_to_part.get(staff_idx, staff_idx if not staff_to_part else 0)
                        notes.append(
                            _NoteEvent(
                                nidx=nidx,
                                sys_idx=s_idx,
                                meas_idx=meas_idx,
                                staff_idx=staff_idx,
                                part_idx=part_idx,
                                onset_beats=onset,
                                dur_beats=dur,
                                is_chord=pending_chord,
                            )
                        )
                        meas_onsets_map.setdefault(meas_idx, set()).add(round(onset, 4))
                        nidx += 1
                    pending_chord = False
                    pending_grace = False
                    k += 1
                    continue

            k += 1

        _commit_measure_tail()
        n_measures = meas_idx + 1 if (has_meas_content or meas_idx == 0 or meas_dur_map) else meas_idx
        n_measures = max(1, n_measures)
        n_staves = max(1, max_staff_seen + 1, staff_defs_seen)
        if not staff_to_part:
            staff_to_part = {st: st for st in range(n_staves)}
        else:
            for st in range(n_staves):
                staff_to_part.setdefault(st, cur_part if cur_part >= 0 else st)

        measure_durations: List[float] = []
        measure_event_counts: List[int] = []
        for m in range(n_measures):
            md = float(meas_dur_map.get(m, 0.0))
            measure_durations.append(md if md > 1e-6 else time_sig_beats)
            measure_event_counts.append(len(meas_onsets_map.get(m, set())))

        explicit_mb = False
        m_bounds: List[Tuple[float, float]] = []
        if measure_x_bounds_by_sys and s_idx in measure_x_bounds_by_sys:
            cand_mb = list(measure_x_bounds_by_sys[s_idx])
            if len(cand_mb) == n_measures:
                m_bounds = [(float(a), float(b)) for a, b in cand_mb]
                explicit_mb = True
        if not m_bounds:
            m_bounds = estimate_system_measure_x_bounds(measure_durations, measure_event_counts)

        # Assign page-normalized x_norm to every note event from its (measure, onset)
        for note in notes:
            m = max(0, min(n_measures - 1, note.meas_idx))
            mx0, mx1 = m_bounds[m]
            mw = max(1e-6, mx1 - mx0)
            dur_m = max(1e-6, measure_durations[m])
            pad_l = (0.08 if (m == 0 and not explicit_mb) else 0.03) * mw
            u = _clamp01(note.onset_beats / dur_m)
            note.x_norm = _clamp01(mx0 + pad_l + u * max(1e-6, mw - pad_l - 0.03 * mw))

        out[s_idx] = _SystemGeometry(
            sys_idx=s_idx,
            n_measures=n_measures,
            n_staves=n_staves,
            staff_to_part=staff_to_part,
            notes=notes,
            measure_durations=measure_durations,
            measure_event_counts=measure_event_counts,
            measure_x_bounds=m_bounds,
            explicit_mbounds=explicit_mb,
        )

    return out


def _infer_system_y_bands(
    image_rgb: Optional[np.ndarray],
    ocr_regions: Sequence[Mapping[str, Any]],
    n_systems: int,
    *,
    sys_y_norms: Optional[Sequence[Any]] = None,
) -> List[Tuple[float, float]]:
    """Resolve normalized ``(y_top, y_bot)`` bands for ``n_systems`` systems."""
    if n_systems <= 0:
        return []

    if sys_y_norms:
        first = sys_y_norms[0]
        if isinstance(first, (tuple, list)) and len(first) >= 2:
            bands = [
                (_clamp01(float(item[0])), max(_clamp01(float(item[0])) + 0.02, _clamp01(float(item[1]))))
                for item in sys_y_norms
            ]
            return bands[:n_systems]
        centers = [_clamp01(float(v)) for v in sys_y_norms[:n_systems]]
        half_h = 0.06 if len(centers) <= 1 else min(0.08, 0.35 * float(np.median(np.diff(centers))))
        return [(_clamp01(c - half_h), _clamp01(c + half_h)) for c in centers]

    # Try fast 1D horizontal ink projection from image_rgb when page has real ink
    arr = _prepare_rgb_crop(image_rgb, min_side=1) if image_rgb is not None else None
    if arr is not None and _has_ink(arr):
        h_orig, w_orig = arr.shape[:2]
        x0 = int(round(0.08 * w_orig))
        x1 = max(x0 + 1, int(round(0.92 * w_orig)))
        gray = (
            0.299 * arr[:, x0:x1, 0].astype(np.float32)
            + 0.587 * arr[:, x0:x1, 1].astype(np.float32)
            + 0.114 * arr[:, x0:x1, 2].astype(np.float32)
        ) / 255.0
        bg = float(np.quantile(gray, 0.90))
        ink = np.clip(bg - gray, 0.0, 1.0)
        row_cover = (ink >= 0.12).mean(axis=1).astype(np.float32)
        k_win = max(3, int(round(h_orig * 0.025)))
        if k_win % 2 == 0:
            k_win += 1
        if h_orig >= k_win:
            row_cover = np.convolve(row_cover, np.ones(k_win, dtype=np.float32) / float(k_win), mode="same")
        peak = float(row_cover.max()) if h_orig > 0 else 0.0
        if peak >= 0.05:
            thr = max(0.02, 0.22 * peak)
            active = row_cover >= thr
            min_band = max(3, int(round(h_orig * 0.015)))
            min_gap = max(2, int(round(h_orig * 0.010)))
            img_bands: List[Tuple[float, float]] = []
            in_b = False
            b0 = 0
            gap = min_gap
            for r in range(h_orig):
                if active[r]:
                    if not in_b:
                        if img_bands and gap < min_gap:
                            b0 = int(round(img_bands.pop()[0] * h_orig))
                        else:
                            b0 = r
                        in_b = True
                    gap = 0
                else:
                    if in_b:
                        if (r - b0) >= min_band:
                            img_bands.append((float(b0) / float(h_orig), float(r) / float(h_orig)))
                        in_b = False
                    gap += 1
            if in_b and (h_orig - b0) >= min_band:
                img_bands.append((float(b0) / float(h_orig), 1.0))
            while len(img_bands) > n_systems:
                best_k = min(range(len(img_bands) - 1), key=lambda k: img_bands[k + 1][0] - img_bands[k][1])
                img_bands[best_k : best_k + 2] = [(img_bands[best_k][0], img_bands[best_k + 1][1])]
            if len(img_bands) == n_systems:
                return img_bands

    # Fallback: infer from ocr_regions part_label / lyric / directive boxes per system_index
    by_sys: Dict[int, List[Tuple[float, float]]] = {}
    for reg in ocr_regions or ():
        if reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
            continue
        anchor = reg.get("musical_anchor") or {}
        if "system_index" not in anchor:
            continue
        s_i = int(anchor["system_index"])
        bb = reg["bbox"]
        cls_name = str(reg.get("cls", ""))
        if cls_name == "part_label":
            by_sys.setdefault(s_i, []).append((float(bb[1]), float(bb[3])))
    if len(by_sys) >= 1:
        out_bands: List[Tuple[float, float]] = []
        for s_i in range(n_systems):
            if s_i in by_sys:
                ys = by_sys[s_i]
                out_bands.append((min(a for a, _ in ys), max(b for _, b in ys)))
            else:
                step = 0.80 / float(n_systems)
                out_bands.append((0.08 + s_i * step, 0.08 + (s_i + 0.8) * step))
        return out_bands

    step = 0.80 / float(n_systems)
    return [(0.08 + s_i * step, 0.08 + (s_i + 0.8) * step) for s_i in range(n_systems)]


def _detect_staff_y_bands_in_system(
    image_rgb: Optional[np.ndarray],
    sys_band: Tuple[float, float],
    n_staves: int,
) -> Tuple[List[Tuple[float, float]], bool]:
    """Detect individual ``n_staves`` vertical ``(sy0, sy1)`` bands inside ``sys_band``.

    Returns ``(bands, from_image_ink)``. When ``image_rgb`` has crisp staff-line ink peaks
    spanning ``x in [0.10, 0.92]``, returns exact detected staff bands with
    ``from_image_ink=True``; otherwise falls back to uniform subdivision with
    ``from_image_ink=False``.
    """
    y_top = _clamp01(float(sys_band[0]))
    y_bot = max(y_top + 0.02, _clamp01(float(sys_band[1])))
    ns = max(1, int(n_staves))
    if ns == 1:
        arr_1 = _prepare_rgb_crop(image_rgb, min_side=1) if image_rgb is not None else None
        return [(y_top, y_bot)], bool(arr_1 is not None and _has_ink(arr_1))

    arr = _prepare_rgb_crop(image_rgb, min_side=1) if image_rgb is not None else None
    if arr is not None and _has_ink(arr):
        h_img, w_img = arr.shape[:2]
        r0 = max(0, int(round(y_top * h_img)))
        r1 = min(h_img, max(r0 + 1, int(round(y_bot * h_img))))
        c0 = max(0, int(round(0.10 * w_img)))
        c1 = min(w_img, max(c0 + 1, int(round(0.92 * w_img))))
        crop = arr[r0:r1, c0:c1]
        band_h = r1 - r0
        if band_h >= ns * 4 and crop.shape[1] >= 8:
            gray = (
                0.299 * crop[:, :, 0].astype(np.float32)
                + 0.587 * crop[:, :, 1].astype(np.float32)
                + 0.114 * crop[:, :, 2].astype(np.float32)
            ) / 255.0
            bg = float(np.quantile(gray, 0.90))
            ink = np.clip(bg - gray, 0.0, 1.0)
            row_cover = (ink >= 0.15).mean(axis=1).astype(np.float32)
            k = max(3, int(round(float(band_h) / max(1.0, float(ns) * 3.2))))
            if k % 2 == 0:
                k += 1
            sm = np.convolve(row_cover, np.ones(k, dtype=np.float32) / float(k), mode="same")
            min_sep = max(3, int(round(float(band_h) / max(1.0, float(ns) * 1.45))))
            order = np.argsort(-sm)
            peaks: List[int] = []
            for idx in order:
                if float(sm[idx]) < 0.08:
                    break
                if all(abs(int(idx) - p) >= min_sep for p in peaks):
                    peaks.append(int(idx))
                    if len(peaks) == ns:
                        break
            if len(peaks) == ns:
                peaks.sort()
                half_h = 0.5 * float(k) / float(h_img)
                bands = [
                    (
                        _clamp01(float(r0 + p) / float(h_img) - half_h),
                        _clamp01(float(r0 + p) / float(h_img) + half_h),
                    )
                    for p in peaks
                ]
                return bands, True

    slot_h = (y_bot - y_top) / float(ns)
    uniform = [
        (
            _clamp01(y_top + (k + 0.22) * slot_h),
            _clamp01(y_top + (k + 0.78) * slot_h),
        )
        for k in range(ns)
    ]
    return uniform, False


def route_box_to_staff(
    bbox: Sequence[float],
    tag: str,
    staff_bands: Sequence[Tuple[float, float]],
    *,
    staff_to_part: Optional[Mapping[int, int]] = None,
    below_limit: float = 1.0,
) -> int:
    """Route an OCR bounding box ``[x0, y0, x1, y1]`` to its target 0-based staff index.

    Purely geometric (zero wordlists) engraving placement conventions:
      - ``<tempo>``, ``<reh>``: system-level top markings -> staff ``0``.
      - ``<harm>``: chord symbols sit above their staff -> nearest staff at/below ``y_center``.
      - ``<sys_lyr>``: lyrics sit below their vocal staff -> closest staff ``k`` **above**
        ``y_center`` (never misrouting vocal lyrics to a Piano staff below).
      - ``<dir>``: above top staff -> ``0``; below bottom staff -> ``n_staves - 1``;
        between grand-staff staves (same ``part``) -> upper staff ``k`` unless hugging
        lower staff ``k+1`` (``rel >= 0.70``); between distinct parts -> closer staff
        with a mild below-staff bias (``rel <= 0.58`` -> ``k``, else ``k+1``).
    """
    del below_limit
    ns = len(staff_bands)
    if ns <= 1 or len(bbox) < 4:
        return 0

    canon_tag = _canonical_open_tag(tag)
    if canon_tag in ("<tempo>", "<reh>"):
        return 0

    y_cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
    centers = [0.5 * (float(a) + float(b)) for a, b in staff_bands]
    heights = [max(0.008, float(b) - float(a)) for a, b in staff_bands]

    if canon_tag == "<harm>":
        if y_cy <= centers[0]:
            return 0
        for k in range(ns):
            if y_cy <= float(staff_bands[k][1]) + 0.35 * heights[k]:
                return k
        return min(range(ns), key=lambda k: abs(y_cy - centers[k]))

    if canon_tag == "<sys_lyr>":
        # Lyrics sit below their own vocal staff: pick the lowest staff k whose center
        # lies above (or at the bottom edge of) the lyric box.
        if y_cy < centers[0]:
            return 0
        candidates = [k for k in range(ns) if centers[k] <= y_cy + 0.25 * heights[k]]
        if not candidates:
            return 0
        chosen = candidates[-1]
        # In Vocal + Piano (or Choir + Piano) where the bottom two staves form a grand staff
        # (same part_id), a lyric box below the bottom grand-staff staff is unusual unless
        # there is no vocal part above; if chosen is strictly inside a grand-staff gap
        # below an upper vocal part while y_cy < centers[chosen + 1], chosen is already right.
        if (
            staff_to_part is not None
            and chosen == ns - 1
            and ns >= 2
            and staff_to_part.get(ns - 2) == staff_to_part.get(ns - 1)
            and y_cy <= float(staff_bands[-1][1]) + 0.4 * heights[-1]
        ):
            # Inside lower grand-staff region -> still avoid stealing from solo vocal above
            # if a vocal staff exists above and y_cy is above staff (ns-1) bottom
            pass
        return chosen

    # <dir>: directives, expression text, dynamics
    if y_cy <= float(staff_bands[0][0]) + 0.25 * heights[0]:
        return 0
    if y_cy >= float(staff_bands[-1][1]) - 0.15 * heights[-1]:
        return ns - 1

    for k in range(ns - 1):
        if centers[k] <= y_cy <= centers[k + 1]:
            span = max(1e-6, centers[k + 1] - centers[k])
            rel = (y_cy - centers[k]) / span
            same_part_grand_staff = (
                staff_to_part is not None
                and k in staff_to_part
                and (k + 1) in staff_to_part
                and staff_to_part[k] == staff_to_part[k + 1]
            )
            if same_part_grand_staff:
                return k if rel < 0.70 else (k + 1)
            return k if rel <= 0.58 else (k + 1)

    return min(range(ns), key=lambda k: abs(y_cy - centers[k]))


def map_box_x_to_note_anchor(
    bbox: Sequence[float],
    notes: Sequence[_NoteEvent],
    measure_x_bounds: Sequence[Tuple[float, float]],
    measure_durations: Sequence[float],
    *,
    target_staff: int = 0,
    prefer_center: bool = False,
    allow_cross_staff_on_empty_bar: bool = False,
) -> Optional[_NoteEvent]:
    """Map an OCR box ``[x0, y0, x1, y1]`` proportionally onto the nearest pitched note onset."""
    if not notes or not measure_x_bounds or len(bbox) < 4:
        return None

    bx0, _, bx1, _ = [float(v) for v in bbox[:4]]
    bw = max(0.0, bx1 - bx0)
    x_anchor = (0.5 * (bx0 + bx1)) if prefer_center else (bx0 + min(0.018, 0.40 * bw))

    n_meas = len(measure_x_bounds)
    m_target = 0
    best_m_dist = math.inf
    for m, (mx0, mx1) in enumerate(measure_x_bounds):
        if mx0 <= x_anchor <= mx1:
            m_target = m
            best_m_dist = 0.0
            break
        d = (mx0 - x_anchor) if x_anchor < mx0 else (x_anchor - mx1)
        if d < best_m_dist:
            best_m_dist = d
            m_target = m

    mx0, mx1 = measure_x_bounds[m_target]
    mw = max(1e-6, mx1 - mx0)
    pad_l = (0.08 if m_target == 0 else 0.03) * mw
    eff_w = max(1e-6, mw - pad_l - 0.03 * mw)
    u_bar = _clamp01((x_anchor - (mx0 + pad_l)) / eff_w)
    dur_m = float(measure_durations[m_target]) if m_target < len(measure_durations) else 4.0
    target_onset = u_bar * max(1e-6, dur_m)

    cands = [n for n in notes if n.meas_idx == m_target and n.staff_idx == target_staff and not n.is_chord]
    if not cands:
        cands = [n for n in notes if n.meas_idx == m_target and n.staff_idx == target_staff]
    if not cands and allow_cross_staff_on_empty_bar:
        cands = [n for n in notes if n.meas_idx == m_target and not n.is_chord]
        if not cands:
            cands = [n for n in notes if n.meas_idx == m_target]
    if not cands:
        # Empty / bar-rest measure on target_staff: nearest pitched note on target_staff by x_norm
        staff_notes = [n for n in notes if n.staff_idx == target_staff and not n.is_chord]
        if not staff_notes:
            staff_notes = [n for n in notes if n.staff_idx == target_staff]
        if not staff_notes:
            staff_notes = [n for n in notes if not n.is_chord] or list(notes)
        return min(staff_notes, key=lambda n: (abs(n.x_norm - x_anchor), n.nidx))

    return min(
        cands,
        key=lambda n: (round(abs(n.onset_beats - target_onset), 5), n.onset_beats, n.nidx),
    )


def _reanchor_non_lyric_span_tokens(body_tokens: Sequence[str], new_nidx: int) -> List[str]:
    """Update the ``@nidx`` anchor inside a non-lyric span body while preserving payload."""
    out: List[str] = []
    replaced = False
    for tok in body_tokens:
        if not replaced and _ANCHOR_RE.match(tok):
            out.append(f"@{int(new_nidx)}")
            replaced = True
        else:
            out.append(tok)
    if not replaced:
        out.insert(0, f"@{int(new_nidx)}")
    return out


def _reanchor_lyric_span_body(
    body_tokens: Sequence[str],
    target_notes: Sequence[_NoteEvent],
    syllable_x_norms: Optional[Sequence[float]] = None,
) -> Optional[List[str]]:
    """Monotonically re-anchor ``<sys_lyr>`` ``@nidx`` slots onto ``target_notes`` by ``x_norm``.

    Assigns each lyric slot strictly 1-to-1 in ascending order onto distinct non-chord
    notes of ``target_notes`` whenever ``n_active <= len(target_notes)``, preserving
    ``v=N`` prefix, ``lyr-*`` affixes, and OCR syllable tokens verbatim. When the OMR
    model hallucinated more slots than pitched notes on ``target_staff``, prioritizes
    text-bearing slots so two syllables in the same verse never collapse onto ``@0``.
    """
    if not body_tokens or not target_notes:
        return None
    parsed = _parse_lyric_body_slots(body_tokens)
    if parsed is None:
        return None
    prefix_tokens, slots, text_slot_indices = parsed

    notes_sorted = sorted([n for n in target_notes if not n.is_chord], key=lambda n: n.nidx)
    if not notes_sorted:
        notes_sorted = sorted(target_notes, key=lambda n: n.nidx)
    k_cnt = len(notes_sorted)
    if k_cnt == 0:
        return None

    # Prefer text-bearing slots if total slots exceed target_notes on the vocal staff
    populated_indices = [idx for idx in text_slot_indices if slots[idx]["text_toks"]]
    if len(text_slot_indices) > k_cnt and populated_indices:
        active_indices = populated_indices[:k_cnt]
    else:
        active_indices = list(text_slot_indices)

    m_cnt = len(active_indices)
    if m_cnt == 0:
        return None

    if syllable_x_norms is not None and len(syllable_x_norms) == m_cnt:
        slot_xs = [float(x) for x in syllable_x_norms]
    else:
        slot_xs = [(float(j) + 0.5) / float(max(1, m_cnt)) for j in range(m_cnt)]

    # Strict 1-to-1 monotonic DP mapping m_cnt slots -> k_cnt target notes minimizing x distance
    if m_cnt <= k_cnt:
        inf = 1e9
        dp = [[inf] * (k_cnt + 1) for _ in range(m_cnt + 1)]
        bt = [[-1] * (k_cnt + 1) for _ in range(m_cnt + 1)]
        for j in range(k_cnt + 1):
            dp[0][j] = 0.0
        for i in range(1, m_cnt + 1):
            xi = slot_xs[i - 1]
            for j in range(i, k_cnt + 1):
                best = dp[i][j - 1]
                move = 0
                cand = dp[i - 1][j - 1] + abs(xi - notes_sorted[j - 1].x_norm)
                if cand < best:
                    best = cand
                    move = 1
                dp[i][j] = best
                bt[i][j] = move
        assigned_note_idx: List[int] = [0] * m_cnt
        ci, cj = m_cnt, k_cnt
        while ci > 0 and cj > 0:
            if bt[ci][cj] == 1:
                assigned_note_idx[ci - 1] = notes_sorted[cj - 1].nidx
                ci -= 1
                cj -= 1
            else:
                cj -= 1
        if ci > 0:
            return None
    else:
        # Fallback if even populated syllables > k_cnt: advance strictly until remaining == remaining
        assigned_note_idx = []
        min_j = 0
        for idx_s, xi in enumerate(slot_xs):
            rem_slots = m_cnt - idx_s
            max_j = k_cnt - 1 if rem_slots >= (k_cnt - min_j) else (k_cnt - 1)
            best_j = min(range(min_j, max_j + 1), key=lambda j: abs(xi - notes_sorted[j].x_norm))
            assigned_note_idx.append(notes_sorted[best_j].nidx)
            if min_j < k_cnt - 1 and (k_cnt - best_j - 1) >= 1:
                min_j = best_j + 1
            else:
                min_j = best_j

    slot_new_anchor: Dict[int, str] = {
        s_idx: f"@{nidx_val}" for s_idx, nidx_val in zip(active_indices, assigned_note_idx)
    }
    active_set = set(active_indices)
    out: List[str] = list(prefix_tokens)
    for idx, s in enumerate(slots):
        if idx not in active_set and len(text_slot_indices) > k_cnt:
            continue
        out.append(slot_new_anchor.get(idx, s["anchor"]))
        out.extend(s["pre_affix"])
        out.extend(s["text_toks"])
        out.extend(s["post_affix"])
    return out


# ---------------------------------------------------------------------------
# Main Upstream Refinement Entrypoint
# ---------------------------------------------------------------------------


def _is_degenerate_1char_dir_span(canon_tag: str, body_tokens: Sequence[str]) -> bool:
    """Return True for 1-character ``<dir>`` sticking/fingering tokens (e.g. ``"L"``, ``"R"``, ``"a"``, ``"F"``).

    Percussion and guitar/harp scores can emit hundreds of 1-char ``<dir>`` spans per page;
    escalating each to Tier-2 VLM wastes minutes without notation gain.
    """
    if canon_tag != "<dir>":
        return False
    payload = [
        (tok[4:] if tok.startswith("txt_") else tok).strip()
        for tok in body_tokens
        if not (_ANCHOR_RE.match(tok) or _VERSE_RE.match(tok))
    ]
    joined = "".join(p for p in payload if p)
    return len(joined) == 1


def _is_prose_head_lyric_region(reg: Mapping[str, Any]) -> bool:
    """Return True if ``reg`` is a real ``ProseLayoutHead`` ``lyric_block`` box."""
    if str(reg.get("cls", "")) != "lyric_block":
        return False
    if reg.get("is_boilerplate") or reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
        return False
    if bool(reg.get("from_prose_head")) or str(reg.get("source", "")).lower() == "prose_layout_head":
        return True
    if reg.get("musical_anchor") is None and reg.get("span_idx") is None and reg.get("span_index") is None:
        return float(reg.get("conf", 1.0)) >= 0.35
    return False


def _resolve_lyric_corridor_reg(
    reg: Mapping[str, Any],
    *,
    prose_lyric_boxes: Sequence[Mapping[str, Any]],
    used_prose_lyric_indices: set,
    sys_y_band: Optional[Tuple[float, float]],
    part_label_bboxes: Sequence[Sequence[float]],
    staff_left_margin: Optional[float],
    min_synth_height: float = 0.08,
) -> Dict[str, Any]:
    """Resolve the effective ``<sys_lyr>`` corridor bbox.

    1. Prefer an unused actual ``ProseLayoutHead`` ``lyric_block`` box near the
       system/corridor band when ``reg`` itself is a synthetic fallback corridor.
    2. Otherwise, if the synthetic fallback corridor height is narrower than
       ``min_synth_height`` (e.g. ``3.9%`` on 3-staff Voice+Piano pages), widen it
       to ``~8%`` vertical band below the active staff.
    3. Clip the corridor's left edge ``x0`` past any vertically overlapping
       left-margin ``part_label`` box and ``staff_left_margin`` so fragments like
       ``"ano"`` from ``"Piano"`` never enter the lyric crop.
    """
    eff_reg = dict(reg)
    rx0, ry0, rx1, ry1 = [float(v) for v in reg["bbox"][:4]]
    reg_cy = 0.5 * (ry0 + ry1)
    is_already_prose = bool(reg.get("from_prose_head")) or (
        str(reg.get("source", "")).lower() == "prose_layout_head"
    )

    adopted_prose = False
    if not is_already_prose and prose_lyric_boxes:
        best_p: Optional[Tuple[float, int, List[float]]] = None
        for p_idx, preg in enumerate(prose_lyric_boxes):
            if p_idx in used_prose_lyric_indices:
                continue
            pbb = [float(v) for v in preg["bbox"][:4]]
            pcy = 0.5 * (pbb[1] + pbb[3])
            in_band = (
                sys_y_band is not None
                and (float(sys_y_band[0]) - 0.05) <= pcy <= (float(sys_y_band[1]) + 0.06)
            )
            dy = abs(pcy - reg_cy)
            if not in_band and dy > 0.06:
                continue
            if best_p is None or dy < best_p[0]:
                best_p = (dy, p_idx, pbb)
        if best_p is not None:
            _, chosen_p_idx, pbb = best_p
            used_prose_lyric_indices.add(chosen_p_idx)
            rx0, ry0, rx1, ry1 = pbb
            adopted_prose = True

    if not is_already_prose and not adopted_prose:
        cur_h = max(0.0, ry1 - ry0)
        # Widen narrow synthetic fallback corridors (e.g. 3.9% on 3-staff Voice+Piano)
        # to ~8% vertical band below the active staff without disturbing already-generous boxes.
        if cur_h < 0.055:
            target_h = float(min_synth_height)
            up_pad = min(0.012, 0.25 * (target_h - cur_h))
            ry0 = _clamp01(ry0 - up_pad)
            ry1 = _clamp01(ry0 + target_h)
            if (ry1 - ry0) < target_h - 1e-6:
                ry0 = _clamp01(ry1 - target_h)

    min_x0 = rx0
    for pb in part_label_bboxes:
        if len(pb) < 4:
            continue
        pb_x1, pb_y0, pb_y1 = float(pb[2]), float(pb[1]), float(pb[3])
        if pb_x1 <= 0.28 and pb_y1 > ry0 and pb_y0 < ry1:
            min_x0 = max(min_x0, pb_x1 + 0.004)
    if staff_left_margin is not None and 0.0 < float(staff_left_margin) <= 0.28:
        min_x0 = max(min_x0, float(staff_left_margin))
    if rx1 - min_x0 >= 0.05:
        rx0 = max(rx0, min_x0)

    eff_reg["bbox"] = [_clamp01(rx0), _clamp01(ry0), _clamp01(rx1), _clamp01(ry1)]
    return eff_reg


def _extract_non_lyric_payload_text(body_tokens: Sequence[str]) -> str:
    """Extract plain UTF-8 payload text from a non-lyric Layer-3 span body."""
    words = [
        tok[4:] if tok.startswith("txt_") else tok
        for tok in body_tokens
        if not (_ANCHOR_RE.match(tok) or _VERSE_RE.match(tok) or tok in LYRIC_AFFIX_TOKENS)
    ]
    return _sanitize_ocr_text(" ".join(words))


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
    max_tier2_crops_per_page: int = 24,
    sys_y_norms: Optional[Sequence[Any]] = None,
    measure_x_bounds_by_sys: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None,
    staff_bands_by_sys: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None,
    prose_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    prose_layout_trained: Optional[bool] = None,
    prose_conf_thresh: float = 0.75,
    max_untrained_boxes: int = 15,
    promote_prose: bool = True,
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
    per-staff ``<part_name>`` subdivision, page-top header exclusion, strict
    structural tag-specific validation, proportional intra-bar x-to-onset re-anchoring,
    and multi-staff Voice-vs-Piano / grand-staff vertical routing.
    """
    t0 = time.perf_counter()
    backend_name = str(getattr(backend, "name", type(backend).__name__))
    page_det_active = bool(use_page_det) and _backend_supports_page_det(backend) and extract_crop_fn is None
    stats: Dict[str, Any] = {
        "ocr_regions_cropped": 0,
        "ocr_spans_replaced": 0,
        "ocr_spans_kept_omr": 0,
        "ocr_lyric_spans_omitted": 0,
        "ocr_prose_spans_omitted": 0,
        "ocr_transpose_stripped": 0,
        "ocr_dummy_bbox_skipped": 0,
        "ocr_spans_rejected_validator": 0,
        "ocr_lyric_strips_stitched": 0,
        "ocr_lyric_syllables_recovered": 0,
        "ocr_spans_reanchored": 0,
        "ocr_lyric_staff_rerouted": 0,
        "ocr_prose_boxes_promoted": 0,
        "ocr_spans_total": 0,
        "ocr_page_det_boxes": 0,
        "ocr_mode": "page_det" if page_det_active else "crop_rec",
        "ocr_ms": 0.0,
        "backend_name": backend_name,
    }

    if not tokens:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return [], stats
    if backend is None:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return strip_sys_lyr_text_tokens(tokens), stats

    regions_list = list(ocr_regions or ())
    raw_prose_source = list(prose_regions) if prose_regions is not None else regions_list
    can_try_promote = bool(
        promote_prose
        and prose_layout_trained is not False
        and raw_prose_source
        and any(
            not r.get("is_boilerplate")
            and not r.get("is_dummy_bbox")
            and not is_dummy_bbox(r.get("bbox"))
            and r.get("musical_anchor") is None
            and r.get("span_idx") is None
            and str(r.get("cls", "")) in _PROMOTABLE_PROSE_CLS_TO_TAG
            and float(r.get("conf", 0.0)) >= float(prose_conf_thresh)
            for r in raw_prose_source
        )
    )

    staves_per_sys, part_names_per_sys, has_refinable = _analyze_token_systems(tokens)
    if not has_refinable and not can_try_promote:
        stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return list(tokens), stats

    used_region_indices: set = set()
    used_det_indices: set = set()

    out_tokens: List[str] = list(tokens) if not has_refinable else []
    page_dets: List[Dict[str, Any]] = []
    cropper = extract_crop_fn if extract_crop_fn is not None else _default_extract_crop
    sys_geoms: Dict[int, _SystemGeometry] = {}
    staff_bands_resolved: Dict[int, Tuple[List[Tuple[float, float]], bool]] = {}
    claimed_non_lyric_anchors: Dict[Tuple[int, str], set] = {}
    part_bboxes_by_sys: Dict[int, List[Sequence[float]]] = {}
    all_part_label_bboxes: List[Sequence[float]] = []
    lyric_corridor_bboxes: List[Sequence[float]] = []
    prose_lyric_boxes: List[Mapping[str, Any]] = [
        r for r in raw_prose_source if _is_prose_head_lyric_region(r)
    ]
    used_prose_lyric_indices: set = set()
    verified_part_names: List[Tuple[str, str]] = []
    sys_idx = 0
    seen_non_header = False
    measure = 1
    span_idx = 0
    tier2_crops_used = 0
    tier2_crop_cap = max(0, int(max_tier2_crops_per_page))
    part_ordinal_by_sys: Dict[int, int] = {}
    i = 0 if has_refinable else len(tokens)
    n = len(tokens)

    if has_refinable:
        if page_det_active:
            if isinstance(backend, HybridOCRBackend):
                page_dets = backend.detect_and_recognize_page(image_rgb, is_handwritten=is_handwritten)
            else:
                page_dets = backend.detect_and_recognize_page(image_rgb)
            stats["ocr_page_det_boxes"] = len(page_dets)

        # Parse system musical geometry & detect per-system / per-staff vertical bands
        sys_geoms = _parse_bekern_systems_geometry(
            tokens, measure_x_bounds_by_sys=measure_x_bounds_by_sys
        )
        n_total_sys = max(len(sys_geoms), (max(staves_per_sys.keys()) + 1) if staves_per_sys else 1)
        inferred_sys_bands = _infer_system_y_bands(
            image_rgb, regions_list, n_total_sys, sys_y_norms=sys_y_norms
        )
        for s_k in range(n_total_sys):
            ns_k = staves_per_sys.get(s_k, 1)
            if staff_bands_by_sys and s_k in staff_bands_by_sys:
                sb_explicit = [(float(a), float(b)) for a, b in staff_bands_by_sys[s_k]]
                staff_bands_resolved[s_k] = (sb_explicit, True)
            elif s_k < len(inferred_sys_bands):
                staff_bands_resolved[s_k] = _detect_staff_y_bands_in_system(
                    image_rgb, inferred_sys_bands[s_k], ns_k
                )
            else:
                staff_bands_resolved[s_k] = ([(0.1, 0.9)], False)

        # Collect per-system part_label bboxes and lyric_block corridors for geometric isolation
        for reg in regions_list:
            if reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
                continue
            r_cls = str(reg.get("cls", ""))
            if r_cls == "part_label":
                r_anchor = reg.get("musical_anchor") or {}
                r_sys = int(r_anchor.get("system_index", 0))
                part_bboxes_by_sys.setdefault(r_sys, []).append(reg["bbox"])
                all_part_label_bboxes.append(reg["bbox"])
            elif r_cls == "lyric_block":
                lyric_corridor_bboxes.append(reg["bbox"])
        for preg in raw_prose_source:
            if preg.get("is_dummy_bbox") or is_dummy_bbox(preg.get("bbox")):
                continue
            if str(preg.get("cls", "")) == "part_label":
                all_part_label_bboxes.append(preg["bbox"])

    while i < n:
        tok = tokens[i]
        if tok.startswith("<schema:"):
            out_tokens.append(tok)
            i += 1
            continue
        if tok == "<sys>":
            if seen_non_header:
                sys_idx += 1
            out_tokens.append(tok)
            i += 1
            continue
        seen_non_header = True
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

            is_lyric = _is_lyric_open_tag(open_tok)
            canon_tag_outer = _canonical_open_tag(open_tok)
            is_open_vocab_prose = (
                canon_tag_outer in ("<dir>", "<tempo>")
                and not (canon_tag_outer == "<tempo>" and _has_omr_metronome_token(body))
                and not _is_degenerate_1char_dir_span(canon_tag_outer, body)
            )
            omit_unmatched_prose = False
            refined_body: Optional[List[str]] = None
            if matched is None:
                if page_det_active and is_open_vocab_prose:
                    omit_unmatched_prose = True
                elif not is_lyric:
                    stats["ocr_spans_kept_omr"] += 1
            else:
                r_idx, reg = matched
                used_region_indices.add(r_idx)
                canon_tag = _canonical_open_tag(open_tok)
                if reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
                    stats["ocr_dummy_bbox_skipped"] += 1
                    if page_det_active and is_open_vocab_prose:
                        omit_unmatched_prose = True
                    elif not is_lyric:
                        stats["ocr_spans_kept_omr"] += 1
                else:
                    stats["ocr_regions_cropped"] += 1
                    handled_by_lyric_stitch = False
                    stitched_syl_page_xs: Optional[List[float]] = None
                    claimed_dets: List[int] = []

                    r_anchor_meta = reg.get("musical_anchor") or {}
                    span_sys = int(r_anchor_meta.get("system_index", sys_idx))
                    if span_sys not in sys_geoms:
                        span_sys = sys_idx
                    sys_geom = sys_geoms.get(span_sys)
                    cur_staff_bands, staff_bands_evidenced = staff_bands_resolved.get(
                        span_sys, ([(0.1, 0.9)], False)
                    )
                    if 0 <= span_sys < len(inferred_sys_bands):
                        span_sys_band: Optional[Tuple[float, float]] = inferred_sys_bands[span_sys]
                    elif (
                        inferred_sys_bands
                        and span_sys == len(inferred_sys_bands)
                        and 0 in sys_geoms
                        and not sys_geoms[0].notes
                    ):
                        span_sys_band = inferred_sys_bands[-1]
                    elif n_total_sys > 0:
                        span_sys_band = (
                            _clamp01(float(span_sys) / float(n_total_sys)),
                            _clamp01(float(span_sys + 1) / float(n_total_sys)),
                        )
                    else:
                        span_sys_band = None

                    eff_sys_for_parts = int(r_anchor_meta.get("system_index", sys_idx))
                    sib_boxes = part_bboxes_by_sys.get(eff_sys_for_parts) or part_bboxes_by_sys.get(0, ())
                    lyr_part_boxes = list(sib_boxes) if sib_boxes else list(all_part_label_bboxes)
                    staff_left_margin: Optional[float] = None
                    if (
                        sys_geom is not None
                        and sys_geom.explicit_mbounds
                        and sys_geom.measure_x_bounds
                    ):
                        staff_left_margin = float(sys_geom.measure_x_bounds[0][0])

                    work_reg: Mapping[str, Any] = reg
                    if is_lyric:
                        work_reg = _resolve_lyric_corridor_reg(
                            reg,
                            prose_lyric_boxes=prose_lyric_boxes,
                            used_prose_lyric_indices=used_prose_lyric_indices,
                            sys_y_band=span_sys_band,
                            part_label_bboxes=lyr_part_boxes,
                            staff_left_margin=staff_left_margin,
                        )

                    # Build geometry-grounded musical_anchor copy for <sys_lyr> DP alignment
                    # when ca_xy_stats was absent (synthetic x_norms) or syllables list was omitted.
                    eff_lyric_anchor = work_reg.get("musical_anchor")
                    if is_lyric and sys_geom is not None and sys_geom.notes:
                        lyr_bbox = work_reg.get("bbox")
                        est_lyr_staff = (
                            route_box_to_staff(
                                lyr_bbox,
                                "<sys_lyr>",
                                cur_staff_bands,
                                staff_to_part=sys_geom.staff_to_part,
                            )
                            if (isinstance(lyr_bbox, (list, tuple, np.ndarray)) and len(lyr_bbox) >= 4)
                            else 0
                        )
                        raw_anchor_dict = dict(eff_lyric_anchor) if isinstance(eff_lyric_anchor, Mapping) else {}
                        raw_syls = raw_anchor_dict.get("syllables")
                        if isinstance(raw_syls, Sequence) and not isinstance(raw_syls, (str, bytes)) and len(raw_syls) > 0:
                            updated_syls: List[Dict[str, Any]] = []
                            for sy_ent in raw_syls:
                                if not isinstance(sy_ent, Mapping):
                                    continue
                                sy_copy = dict(sy_ent)
                                ni_val = sy_copy.get("note_index")
                                if ni_val is not None:
                                    try:
                                        ni_int = int(ni_val)
                                        ne = sys_geom.note_by_nidx.get(ni_int)
                                        if ne is not None:
                                            sy_copy["x_norm"] = float(ne.x_norm)
                                    except (TypeError, ValueError):
                                        pass
                                updated_syls.append(sy_copy)
                            raw_anchor_dict["syllables"] = updated_syls
                            raw_anchor_dict.setdefault("target_staff_est", est_lyr_staff)
                            eff_lyric_anchor = raw_anchor_dict
                        else:
                            synth_syls: List[Dict[str, Any]] = []
                            for bt in body:
                                if _ANCHOR_RE.match(bt):
                                    ni_int = int(bt[1:])
                                    ne = sys_geom.note_by_nidx.get(ni_int)
                                    if ne is not None:
                                        synth_syls.append(
                                            {"note_index": ni_int, "x_norm": float(ne.x_norm)}
                                        )
                            if synth_syls:
                                raw_anchor_dict["syllables"] = synth_syls
                                raw_anchor_dict.setdefault("target_staff_est", est_lyr_staff)
                                eff_lyric_anchor = raw_anchor_dict

                    # For <sys_lyr> spans, attempt dash-free compacted corridor stitching first
                    if is_lyric:
                        try:
                            import lyric_ocr_stitch as _lyric_stitch

                            raw_corr = cropper(image_rgb, work_reg)
                            corr_arr = (
                                np.asarray(raw_corr.image)
                                if hasattr(raw_corr, "image")
                                else np.asarray(raw_corr)
                            )
                            if isinstance(backend, HybridOCRBackend):
                                _rec_fn = lambda c: backend.recognize_crop(
                                    c, is_handwritten=is_handwritten, max_new_tokens=32
                                )
                                _char_x_fn = lambda c: backend.recognize_crop_with_char_x(
                                    c, is_handwritten=is_handwritten, max_new_tokens=32
                                )
                            else:
                                _rec_fn = backend.recognize_crop
                                _char_x_fn = getattr(backend, "recognize_crop_with_char_x", None)
                                if not callable(_char_x_fn):
                                    _char_x_fn = None
                            corridor_kwargs: Dict[str, Any] = {
                                "strip_hyphens": True,
                                "conf_thresh": float(conf_thresh),
                            }
                            if _char_x_fn is not None:
                                try:
                                    _corr_sig = inspect.signature(_lyric_stitch.recognize_lyric_corridor)
                                    if "recognize_char_x_fn" in _corr_sig.parameters:
                                        corridor_kwargs["recognize_char_x_fn"] = _char_x_fn
                                except (TypeError, ValueError):
                                    pass
                            per_verse_syls, _corr_stats = _lyric_stitch.recognize_lyric_corridor(
                                corr_arr,
                                _rec_fn,
                                **corridor_kwargs,
                            )
                            if per_verse_syls:
                                verse_1idx = _resolve_lyric_verse_number(open_tok, body, work_reg)
                                non_empty_verses = [v for v in per_verse_syls if v]
                                chosen_syls: List[Any] = []
                                if 1 <= verse_1idx <= len(per_verse_syls) and per_verse_syls[verse_1idx - 1]:
                                    chosen_syls = per_verse_syls[verse_1idx - 1]
                                elif 1 <= verse_1idx <= len(non_empty_verses):
                                    chosen_syls = non_empty_verses[verse_1idx - 1]
                                elif non_empty_verses and verse_1idx > len(non_empty_verses):
                                    # Never assign verse 1 (per_verse_syls[0]) to verse 2+ when
                                    # the corridor yielded fewer verse strips than verse_1idx.
                                    chosen_syls = []
                                    handled_by_lyric_stitch = True
                                if chosen_syls and (lyr_part_boxes or staff_left_margin is not None):
                                    c_bb_f = work_reg.get("bbox")
                                    if isinstance(c_bb_f, (list, tuple, np.ndarray)) and len(c_bb_f) >= 4:
                                        fcx0, fcy0, fcx1, fcy1 = [float(v) for v in c_bb_f[:4]]
                                        fc_span = max(1e-6, fcx1 - fcx0)
                                        filtered_syls: List[Any] = []
                                        for rs in chosen_syls:
                                            rx_page = fcx0 + float(getattr(rs, "x_center_norm", 0.5)) * fc_span
                                            if staff_left_margin is not None and rx_page < float(staff_left_margin):
                                                continue
                                            in_part = any(
                                                len(pb) >= 4
                                                and float(pb[0]) <= rx_page <= float(pb[2])
                                                and float(pb[3]) > fcy0
                                                and float(pb[1]) < fcy1
                                                for pb in lyr_part_boxes
                                            )
                                            if in_part:
                                                continue
                                            filtered_syls.append(rs)
                                        chosen_syls = filtered_syls
                                if chosen_syls:
                                    cand_body = _replace_lyric_body_from_recovered(
                                        body,
                                        chosen_syls,
                                        musical_anchor=eff_lyric_anchor,
                                        corridor_bbox=work_reg.get("bbox"),
                                    )
                                    if cand_body is not None:
                                        refined_body = cand_body
                                        stats["ocr_spans_replaced"] += 1
                                        stats["ocr_lyric_strips_stitched"] += 1
                                        stats["ocr_lyric_syllables_recovered"] += len(chosen_syls)
                                        handled_by_lyric_stitch = True
                                        c_bb = work_reg.get("bbox")
                                        if isinstance(c_bb, (list, tuple, np.ndarray)) and len(c_bb) >= 4:
                                            cx0, cx1 = float(c_bb[0]), float(c_bb[2])
                                            stitched_syl_page_xs = [
                                                cx0 + float(getattr(rs, "x_center_norm", 0.5)) * max(1e-6, cx1 - cx0)
                                                for rs in chosen_syls
                                            ]
                        except Exception as exc:
                            logger.debug("Lyric corridor stitch fallback for %s: %s", open_tok, exc)

                    if not handled_by_lyric_stitch:
                        clean_text = ""
                        ocr_conf = 0.0
                        claimed_dets: List[int] = []

                        if page_det_active:
                            r_anchor = work_reg.get("musical_anchor") or {}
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

                            harm_anchor_x: Optional[float] = None
                            if canon_tag == "<harm>" and sys_geom is not None and sys_geom.note_by_nidx:
                                for bt in body:
                                    if _ANCHOR_RE.match(bt):
                                        ne_h = sys_geom.note_by_nidx.get(int(bt[1:]))
                                        if ne_h is not None:
                                            harm_anchor_x = float(ne_h.x_norm)
                                        break

                            det_match = _match_page_det_for_span(
                                open_tok,
                                work_reg,
                                page_dets,
                                sys_idx=sys_idx,
                                conf_thresh=float(conf_thresh),
                                used_det_indices=used_det_indices,
                                part_staff_idx=part_staff_idx,
                                part_n_staves=part_n_staves,
                                sibling_part_bboxes=(lyr_part_boxes if is_lyric else sib_boxes),
                                lyric_corridor_bboxes=lyric_corridor_bboxes,
                                sys_y_band=span_sys_band,
                                lyric_verse=(
                                    _resolve_lyric_verse_number(open_tok, body, work_reg)
                                    if is_lyric
                                    else None
                                ),
                                staff_left_margin=(staff_left_margin if is_lyric else None),
                                anchor_x_override=harm_anchor_x,
                            )
                            if det_match is not None:
                                clean_text, ocr_conf, claimed_dets = det_match
                            elif canon_tag == "<harm>" and not (
                                isinstance(backend, HybridOCRBackend) and backend._tier2_available()
                            ):
                                # Small isolated jazz chord symbols (e.g. "G7", "Am", "Dm7/G") can be
                                # dropped by full-page PP-OCRv4 Det; run fast rec-only crop fallback.
                                raw_crop_h = cropper(image_rgb, work_reg)
                                crop_arr_h = (
                                    np.asarray(raw_crop_h.image)
                                    if hasattr(raw_crop_h, "image")
                                    else np.asarray(raw_crop_h)
                                )
                                if _has_ink(crop_arr_h):
                                    try:
                                        if isinstance(backend, HybridOCRBackend):
                                            h_txt, h_conf = backend.recognize_crop(
                                                crop_arr_h, is_handwritten=is_handwritten
                                            )
                                        else:
                                            h_txt, h_conf = backend.recognize_crop(crop_arr_h)
                                        h_clean = _sanitize_ocr_text(h_txt)
                                        if h_clean and validate_ocr_text_for_tag("<harm>", h_clean):
                                            clean_text = h_clean
                                            ocr_conf = float(h_conf)
                                    except Exception as exc:
                                        logger.debug("Harm crop fallback error: %s", exc)
                            need_span_tier2 = (
                                isinstance(backend, HybridOCRBackend)
                                and backend._tier2_available()
                                and tier2_crops_used < tier2_crop_cap
                                and not _is_degenerate_1char_dir_span(canon_tag, body)
                                and not _is_in_page_top_header_zone(
                                    work_reg["bbox"], open_tok, work_reg, sys_idx
                                )
                                and (
                                    det_match is None
                                    or is_handwritten
                                    or float(ocr_conf) < float(backend.escalate_thresh)
                                )
                            )
                            if need_span_tier2:
                                # Escalate ONLY real non-dummy Layer-3 span ROIs (missed by Tier-1
                                # page_det, or low-conf / handwritten matched span ROIs), capped at
                                # max_tier2_crops_per_page and skipping 1-char <dir> sticking spam.
                                raw_crop = cropper(image_rgb, work_reg)
                                crop_arr = (
                                    np.asarray(raw_crop.image)
                                    if hasattr(raw_crop, "image")
                                    else np.asarray(raw_crop)
                                )
                                if _has_ink(crop_arr):
                                    tier2_crops_used += 1
                                    try:
                                        esc_text, esc_conf = backend.recognize_crop(
                                            crop_arr,
                                            is_handwritten=is_handwritten,
                                            max_new_tokens=32 if is_lyric else None,
                                        )
                                        esc_clean = _sanitize_ocr_text(esc_text)
                                        if esc_clean and (
                                            det_match is None
                                            or float(esc_conf) >= float(ocr_conf)
                                            or not clean_text
                                        ):
                                            clean_text = esc_clean
                                            ocr_conf = float(esc_conf)
                                    except Exception as exc:
                                        logger.debug(
                                            "Hybrid Tier-2 crop escalation error for %s: %s",
                                            open_tok,
                                            exc,
                                        )
                                        if det_match is None:
                                            clean_text = ""
                                            ocr_conf = 0.0
                        else:
                            raw_crop = cropper(image_rgb, work_reg)
                            crop_arr = (
                                np.asarray(raw_crop.image) if hasattr(raw_crop, "image") else np.asarray(raw_crop)
                            )
                            try:
                                if isinstance(backend, HybridOCRBackend):
                                    ocr_text, ocr_conf = backend.recognize_crop(
                                        crop_arr,
                                        is_handwritten=is_handwritten,
                                    )
                                else:
                                    ocr_text, ocr_conf = backend.recognize_crop(crop_arr)
                                clean_text = _sanitize_ocr_text(ocr_text)
                            except Exception as exc:
                                logger.debug("Crop OCR fallback error for %s: %s", open_tok, exc)
                                clean_text = ""
                                ocr_conf = 0.0

                        if clean_text and float(ocr_conf) >= float(conf_thresh):
                            if not validate_ocr_text_for_tag(open_tok, clean_text):
                                stats["ocr_spans_rejected_validator"] += 1
                                if page_det_active and is_open_vocab_prose:
                                    omit_unmatched_prose = True
                                elif not is_lyric:
                                    stats["ocr_spans_kept_omr"] += 1
                            elif is_lyric:
                                lyric_ocr_x_norms = (
                                    _extract_page_det_lyric_x_norms(page_dets, claimed_dets)
                                    if page_det_active and claimed_dets
                                    else None
                                )
                                cand_body = _replace_lyric_body(
                                    body,
                                    clean_text,
                                    musical_anchor=eff_lyric_anchor,
                                    ocr_x_norms=lyric_ocr_x_norms,
                                )
                                if cand_body is not None:
                                    refined_body = cand_body
                                    stitched_syl_page_xs = lyric_ocr_x_norms
                                    stats["ocr_spans_replaced"] += 1
                                    used_det_indices.update(claimed_dets)
                            elif canon_tag == "<tempo>" and _has_omr_metronome_token(body):
                                metro_res = _refine_metronome_tempo_body(
                                    body,
                                    clean_text,
                                    float(ocr_conf),
                                    bpm_conf_thresh=_METRONOME_BPM_CONF_THRESH,
                                )
                                if metro_res is not None and metro_res[1]:
                                    refined_body = metro_res[0]
                                    stats["ocr_spans_replaced"] += 1
                                else:
                                    stats["ocr_spans_kept_omr"] += 1
                                used_det_indices.update(claimed_dets)
                            else:
                                inject_text = (
                                    _normalize_harm_chord_candidate(clean_text) or clean_text
                                    if canon_tag == "<harm>"
                                    else clean_text
                                )
                                refined_body = _replace_non_lyric_body(body, inject_text)
                                stats["ocr_spans_replaced"] += 1
                                used_det_indices.update(claimed_dets)
                                if canon_tag == "<part_name>":
                                    verified_part_names.append(
                                        (_extract_non_lyric_payload_text(body), inject_text)
                                    )
                        else:
                            if page_det_active and is_open_vocab_prose:
                                omit_unmatched_prose = True
                            elif not is_lyric:
                                stats["ocr_spans_kept_omr"] += 1

                    # Geometric re-anchoring & Voice-vs-Piano / multi-staff routing
                    if is_lyric and refined_body is not None and sys_geom is not None and sys_geom.notes:
                        lyr_parsed = _parse_lyric_body_slots(refined_body)
                        if lyr_parsed is not None and sys_geom.n_staves >= 2:
                            _, lyr_slots, lyr_tidxs = lyr_parsed
                            # Determine geometric corridor bbox (prefer matched page_dets span)
                            corr_bb = reg.get("bbox")
                            if page_det_active and claimed_dets:
                                det_bbs = [page_dets[di]["bbox"] for di in claimed_dets if 0 <= di < len(page_dets)]
                                if det_bbs:
                                    corr_bb = [
                                        min(float(b[0]) for b in det_bbs),
                                        min(float(b[1]) for b in det_bbs),
                                        max(float(b[2]) for b in det_bbs),
                                        max(float(b[3]) for b in det_bbs),
                                    ]
                            if isinstance(corr_bb, (list, tuple, np.ndarray)) and len(corr_bb) >= 4:
                                target_lyr_staff = route_box_to_staff(
                                    corr_bb,
                                    "<sys_lyr>",
                                    cur_staff_bands,
                                    staff_to_part=sys_geom.staff_to_part,
                                )
                                orig_staves: List[int] = []
                                pop_lyr_tidxs = [
                                    s_i_l for s_i_l in lyr_tidxs if lyr_slots[s_i_l]["text_toks"]
                                ]
                                check_tidxs = pop_lyr_tidxs if pop_lyr_tidxs else lyr_tidxs
                                for s_i_l in check_tidxs:
                                    at = str(lyr_slots[s_i_l]["anchor"])
                                    if at.startswith("@") and at[1:].isdigit():
                                        ne = sys_geom.note_by_nidx.get(int(at[1:]))
                                        if ne is not None:
                                            orig_staves.append(ne.staff_idx)
                                distinct_parts = len(set(sys_geom.staff_to_part.values()))
                                sys_y_band = (
                                    inferred_sys_bands[span_sys]
                                    if span_sys < len(inferred_sys_bands)
                                    else (0.0, 1.0)
                                )
                                corr_cy = 0.5 * (float(corr_bb[1]) + float(corr_bb[3]))
                                in_internal_gap = (
                                    sys_geom.n_staves >= 3
                                    and distinct_parts >= 2
                                    and sys_y_band[0] <= corr_cy <= sys_y_band[1]
                                )
                                if orig_staves and (staff_bands_evidenced or in_internal_gap):
                                    wrong_staff_cnt = sum(1 for st in orig_staves if st != target_lyr_staff)
                                    if wrong_staff_cnt > (len(orig_staves) // 2):
                                        target_staff_notes = [
                                            n for n in sys_geom.notes if n.staff_idx == target_lyr_staff
                                        ]
                                        if target_staff_notes:
                                            rerouted_body = _reanchor_lyric_span_body(
                                                refined_body,
                                                target_staff_notes,
                                                syllable_x_norms=stitched_syl_page_xs,
                                            )
                                            if rerouted_body is not None and rerouted_body != refined_body:
                                                refined_body = rerouted_body
                                                stats["ocr_lyric_staff_rerouted"] += 1
                                                stats["ocr_spans_reanchored"] += 1

                    elif (
                        not is_lyric
                        and not omit_unmatched_prose
                        and canon_tag in ("<dir>", "<harm>", "<tempo>", "<reh>")
                        and sys_geom is not None
                        and sys_geom.notes
                    ):
                        # Only re-anchor when we have a real spatial box (matched page_det box,
                        # or explicit region bbox with explicit measure/staff bounds).
                        spatial_bbox: Optional[Sequence[float]] = None
                        if page_det_active and claimed_dets:
                            di0 = claimed_dets[0]
                            if 0 <= di0 < len(page_dets):
                                spatial_bbox = page_dets[di0].get("bbox")
                        elif sys_geom.explicit_mbounds or (
                            staff_bands_by_sys is not None and span_sys in staff_bands_by_sys
                        ):
                            spatial_bbox = reg.get("bbox")

                        cur_body_for_anchor = refined_body if refined_body is not None else body
                        orig_nidx: Optional[int] = None
                        for bt in cur_body_for_anchor:
                            if _ANCHOR_RE.match(bt):
                                orig_nidx = int(bt[1:])
                                break

                        if spatial_bbox is not None and len(spatial_bbox) >= 4:
                            target_st = route_box_to_staff(
                                spatial_bbox,
                                canon_tag,
                                cur_staff_bands,
                                staff_to_part=sys_geom.staff_to_part,
                            )
                            mapped_note = map_box_x_to_note_anchor(
                                spatial_bbox,
                                sys_geom.notes,
                                sys_geom.measure_x_bounds,
                                sys_geom.measure_durations,
                                target_staff=target_st,
                                prefer_center=(canon_tag in ("<harm>", "<reh>")),
                                allow_cross_staff_on_empty_bar=(canon_tag in ("<tempo>", "<reh>")),
                            )
                            if mapped_note is not None:
                                orig_note = (
                                    sys_geom.note_by_nidx.get(orig_nidx)
                                    if orig_nidx is not None
                                    else None
                                )
                                bx0_s, _, bx1_s, _ = [float(v) for v in spatial_bbox[:4]]
                                x_anc = (
                                    0.5 * (bx0_s + bx1_s)
                                    if canon_tag in ("<harm>", "<reh>")
                                    else (bx0_s + min(0.018, 0.40 * max(0.0, bx1_s - bx0_s)))
                                )
                                claim_key = (span_sys, canon_tag)
                                claimed_set = claimed_non_lyric_anchors.setdefault(claim_key, set())
                                is_collision = orig_nidx is not None and orig_nidx in claimed_set

                                should_reanchor = False
                                if orig_note is None:
                                    should_reanchor = True
                                elif is_collision and mapped_note.nidx != orig_note.nidx:
                                    should_reanchor = True
                                elif (
                                    staff_bands_evidenced
                                    and canon_tag in ("<dir>", "<harm>")
                                    and mapped_note.staff_idx != orig_note.staff_idx
                                ):
                                    should_reanchor = True
                                elif mapped_note.meas_idx != orig_note.meas_idx:
                                    omx0, omx1 = sys_geom.measure_x_bounds[
                                        min(orig_note.meas_idx, len(sys_geom.measure_x_bounds) - 1)
                                    ]
                                    if sys_geom.explicit_mbounds or x_anc < omx0 - 0.03 or x_anc > omx1 + 0.03:
                                        should_reanchor = True
                                elif mapped_note.nidx != orig_note.nidx:
                                    meas_dur = max(
                                        1e-6,
                                        sys_geom.measure_durations[
                                            min(orig_note.meas_idx, len(sys_geom.measure_durations) - 1)
                                        ],
                                    )
                                    omx0, omx1 = sys_geom.measure_x_bounds[
                                        min(orig_note.meas_idx, len(sys_geom.measure_x_bounds) - 1)
                                    ]
                                    mw = max(1e-6, omx1 - omx0)
                                    if sys_geom.explicit_mbounds:
                                        if abs(mapped_note.onset_beats - orig_note.onset_beats) > 1e-3:
                                            should_reanchor = True
                                    elif (
                                        abs(mapped_note.onset_beats - orig_note.onset_beats) >= 0.24 * meas_dur
                                        and abs(x_anc - orig_note.x_norm) >= 0.18 * mw
                                    ):
                                        should_reanchor = True

                                if should_reanchor and (orig_nidx is None or mapped_note.nidx != orig_nidx):
                                    refined_body = _reanchor_non_lyric_span_tokens(
                                        cur_body_for_anchor, mapped_note.nidx
                                    )
                                    stats["ocr_spans_reanchored"] += 1
                                    claimed_set.add(mapped_note.nidx)
                                elif orig_nidx is not None:
                                    claimed_set.add(orig_nidx)

            if omit_unmatched_prose and refined_body is None:
                stats["ocr_prose_spans_omitted"] += 1
                continue

            out_tokens.append(open_tok)
            if refined_body is not None:
                out_tokens.extend(refined_body)
            elif is_lyric:
                out_tokens.extend(_strip_lyric_text_tokens(body))
                stats["ocr_lyric_spans_omitted"] += 1
            else:
                out_tokens.extend(body)
            if has_close:
                out_tokens.append(TEXT_SPAN_CLOSE_TOKEN)
            continue

        out_tokens.append(tok)
        i += 1

    # Single-staff <transpose> OCR consistency guard: if OCR-verified <part_name>
    # has no explicit transposition key qualifier (e.g. "Clarinet") AND OMR's
    # original <part_name> disagreed (e.g. hallucinated "Clarinete en Sib"),
    # strip the hallucinated <transpose> token so concert-pitch parts aren't shifted.
    if (
        verified_part_names
        and max(staves_per_sys.values(), default=1) == 1
        and "<transpose>" in out_tokens
    ):
        should_strip_transpose = any(
            not _part_name_has_transposition_qualifier(ocr_pn)
            and _normalize_part_name_for_cmp(omr_pn) != _normalize_part_name_for_cmp(ocr_pn)
            for omr_pn, ocr_pn in verified_part_names
        )
        if should_strip_transpose:
            out_tokens, n_tr_stripped = _strip_transpose_tokens(out_tokens)
            stats["ocr_transpose_stripped"] = n_tr_stripped

    if can_try_promote:
        existing_l3_for_promo = [
            reg
            for r_idx, reg in enumerate(regions_list)
            if (
                r_idx in used_region_indices
                or reg.get("musical_anchor") is not None
                or reg.get("span_idx") is not None
            )
        ]
        if prose_regions is not None:
            cand_prose_regions = [
                reg for reg in raw_prose_source if reg.get("span_idx") is None
            ]
        else:
            cand_prose_regions = [
                reg
                for r_idx, reg in enumerate(regions_list)
                if (r_idx not in used_region_indices and reg.get("span_idx") is None)
            ]
        promoted = promote_unanchored_prose_boxes(
            cand_prose_regions,
            out_tokens,
            image_rgb,
            backend,
            existing_l3_regions=existing_l3_for_promo,
            prose_layout_trained=prose_layout_trained,
            conf_thresh=float(prose_conf_thresh),
            ocr_conf_thresh=float(conf_thresh),
            max_untrained_boxes=int(max_untrained_boxes),
            is_handwritten=is_handwritten,
            extract_crop_fn=extract_crop_fn,
            sys_y_norms=sys_y_norms,
            measure_x_bounds_by_sys=measure_x_bounds_by_sys,
            staff_bands_by_sys=staff_bands_by_sys,
        )
        if promoted:
            out_tokens = _insert_promoted_prose_spans(out_tokens, promoted)
            stats["ocr_prose_boxes_promoted"] = len(promoted)

    stats["ocr_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out_tokens, stats


def _insert_promoted_prose_spans(
    tokens: Sequence[str],
    promoted: Sequence[Mapping[str, Any]],
) -> List[str]:
    """Insert promoted ``bekern_tokens`` at the end of their target ``<sys>`` block."""
    if not promoted:
        return list(tokens)

    # Count systems identically to _parse_bekern_systems_geometry
    n_sys = 1
    seen_non_header = False
    for tok in tokens:
        if tok.startswith("<schema:"):
            continue
        if tok == "<sys>":
            if seen_non_header:
                n_sys += 1
            continue
        if tok == "<eos>":
            break
        seen_non_header = True
    max_sys_idx = max(0, n_sys - 1)

    by_sys: Dict[int, List[Mapping[str, Any]]] = {}
    for p in promoted:
        anchor = p.get("musical_anchor") or {}
        s_i = max(0, min(max_sys_idx, int(anchor.get("system_index", 0) or 0)))
        by_sys.setdefault(s_i, []).append(p)

    for s_i, items in by_sys.items():
        items.sort(
            key=lambda it: (
                int(((it.get("musical_anchor") or {}).get("note_index")) or 0),
                str(it.get("tag", "")),
                float((it.get("bbox") or [0.0, 0.0])[1]),
                float((it.get("bbox") or [0.0, 0.0])[0]),
            )
        )

    out: List[str] = []
    cur_sys = 0
    seen_non_header = False
    flushed_last = False
    for tok in tokens:
        if tok == "<eos>":
            for p in by_sys.get(cur_sys, ()):
                out.extend(p.get("bekern_tokens") or ())
            flushed_last = True
            out.append(tok)
            continue
        if tok.startswith("<schema:"):
            out.append(tok)
            continue
        if tok == "<sys>":
            if seen_non_header:
                for p in by_sys.get(cur_sys, ()):
                    out.extend(p.get("bekern_tokens") or ())
                cur_sys += 1
            out.append(tok)
            continue
        seen_non_header = True
        out.append(tok)

    if not flushed_last:
        for p in by_sys.get(cur_sys, ()):
            out.extend(p.get("bekern_tokens") or ())
    return out


_PROMOTABLE_PROSE_CLS_TO_TAG: Dict[str, str] = {
    "tempo_prose": "<tempo>",
    "verbal_directive_comment": "<dir>",
    "section_header": "<reh>",
}


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _box_inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 1e-12 else 0.0


def promote_unanchored_prose_boxes(
    prose_regions: Sequence[Mapping[str, Any]],
    tokens: Sequence[str],
    image_rgb: np.ndarray,
    backend: Optional[OCRBackend],
    *,
    existing_l3_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    prose_layout_trained: Optional[bool] = None,
    conf_thresh: float = 0.75,
    ocr_conf_thresh: float = 0.65,
    max_iou: float = 0.35,
    max_untrained_boxes: int = 15,
    is_handwritten: bool = False,
    extract_crop_fn: Optional[Callable[..., np.ndarray]] = None,
    sys_y_norms: Optional[Sequence[Any]] = None,
    measure_x_bounds_by_sys: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None,
    staff_bands_by_sys: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None,
) -> List[Dict[str, Any]]:
    """Promote high-confidence unanchored ``ProseLayoutHead`` boxes to anchored Layer-3 spans.

    Filters ``prose_regions`` to unanchored (``musical_anchor is None``), non-boilerplate,
    non-dummy boxes with ``cls in {"tempo_prose", "verbal_directive_comment", "section_header"}``,
    ``conf >= conf_thresh`` (0.75), and ``IoU < max_iou`` (0.35) against existing OMR L3 spans.
    Rejects explicitly untrained heads (``prose_layout_trained is False``) and guards
    unverified heads (``prose_layout_trained is None``) against noisy random-head spam
    (``>= max_untrained_boxes`` unanchored boxes -> ``[]``). Runs OCR on surviving boxes,
    validates via ``validate_ocr_text_for_tag`` (zero dynamic leakage, zero route-back
    wordlists), and maps each promoted span to the nearest system and note onset.
    """
    if backend is None or not prose_regions:
        return []
    if prose_layout_trained is False:
        return []

    unanchored_prose: List[Mapping[str, Any]] = []
    existing_l3_boxes: List[List[float]] = []

    for reg in prose_regions:
        if reg.get("is_boilerplate") or reg.get("is_dummy_bbox") or is_dummy_bbox(reg.get("bbox")):
            continue
        bb = [float(v) for v in reg["bbox"][:4]]
        if reg.get("musical_anchor") is not None:
            existing_l3_boxes.append(bb)
        else:
            unanchored_prose.append(reg)

    if existing_l3_regions:
        for l3 in existing_l3_regions:
            if l3.get("is_dummy_bbox") or is_dummy_bbox(l3.get("bbox")):
                continue
            existing_l3_boxes.append([float(v) for v in l3["bbox"][:4]])

    if prose_layout_trained is None and len(unanchored_prose) >= int(max_untrained_boxes):
        return []

    candidates: List[Mapping[str, Any]] = []
    for reg in unanchored_prose:
        cls_name = str(reg.get("cls", ""))
        if cls_name not in _PROMOTABLE_PROSE_CLS_TO_TAG:
            continue
        if float(reg.get("conf", 0.0)) < float(conf_thresh):
            continue
        bb = [float(v) for v in reg["bbox"][:4]]
        if any(_box_iou_xyxy(bb, l3_bb) >= float(max_iou) for l3_bb in existing_l3_boxes):
            continue
        candidates.append(reg)

    if not candidates:
        return []

    candidates.sort(
        key=lambda r: (
            -float(r.get("conf", 0.0)),
            float(r["bbox"][1]),
            float(r["bbox"][0]),
        )
    )

    staves_per_sys, _, _ = _analyze_token_systems(tokens)
    sys_geoms = _parse_bekern_systems_geometry(
        tokens, measure_x_bounds_by_sys=measure_x_bounds_by_sys
    )
    n_total_sys = max(len(sys_geoms), (max(staves_per_sys.keys()) + 1) if staves_per_sys else 1)
    inferred_sys_bands = _infer_system_y_bands(
        image_rgb, prose_regions, n_total_sys, sys_y_norms=sys_y_norms
    )
    staff_bands_cache: Dict[int, List[Tuple[float, float]]] = {}
    cropper = extract_crop_fn if extract_crop_fn is not None else _default_extract_crop

    promoted: List[Dict[str, Any]] = []
    for reg in candidates:
        cls_name = str(reg["cls"])
        target_tag = _PROMOTABLE_PROSE_CLS_TO_TAG[cls_name]
        bb = [float(v) for v in reg["bbox"][:4]]

        raw_crop = cropper(image_rgb, reg)
        crop_arr = np.asarray(raw_crop.image) if hasattr(raw_crop, "image") else np.asarray(raw_crop)
        try:
            if isinstance(backend, HybridOCRBackend):
                raw_text, ocr_conf = backend.recognize_crop(crop_arr, is_handwritten=is_handwritten)
            else:
                raw_text, ocr_conf = backend.recognize_crop(crop_arr)
        except Exception as exc:
            logger.debug("Unanchored prose box OCR error for %s: %s", cls_name, exc)
            continue

        clean_text = _sanitize_ocr_text(raw_text)
        if not clean_text or float(ocr_conf) < float(ocr_conf_thresh):
            continue
        if not validate_ocr_text_for_tag(target_tag, clean_text):
            continue

        cy = 0.5 * (bb[1] + bb[3])
        if inferred_sys_bands:
            best_sys = min(
                range(len(inferred_sys_bands)),
                key=lambda s_i: (
                    0.0
                    if inferred_sys_bands[s_i][0] <= cy <= inferred_sys_bands[s_i][1]
                    else min(abs(cy - inferred_sys_bands[s_i][0]), abs(cy - inferred_sys_bands[s_i][1])),
                    abs(cy - 0.5 * (inferred_sys_bands[s_i][0] + inferred_sys_bands[s_i][1])),
                ),
            )
        else:
            best_sys = 0

        sys_geom = sys_geoms.get(best_sys)
        anchor_nidx: Optional[int] = None
        anchor_staff = 0
        anchor_part = 0
        anchor_measure = 1
        anchor_onset = 0.0
        anchor_x_norm = _clamp01(0.5 * (bb[0] + bb[2]))

        if sys_geom is not None and sys_geom.notes:
            if best_sys not in staff_bands_cache:
                if staff_bands_by_sys and best_sys in staff_bands_by_sys:
                    staff_bands_cache[best_sys] = [
                        (float(a), float(b)) for a, b in staff_bands_by_sys[best_sys]
                    ]
                elif best_sys < len(inferred_sys_bands):
                    sb_list, _ = _detect_staff_y_bands_in_system(
                        image_rgb, inferred_sys_bands[best_sys], sys_geom.n_staves
                    )
                    staff_bands_cache[best_sys] = sb_list
                else:
                    staff_bands_cache[best_sys] = [(0.1, 0.9)]
            cur_staff_bands = staff_bands_cache[best_sys]
            target_st = route_box_to_staff(
                bb,
                target_tag,
                cur_staff_bands,
                staff_to_part=sys_geom.staff_to_part,
            )
            mapped_note = map_box_x_to_note_anchor(
                bb,
                sys_geom.notes,
                sys_geom.measure_x_bounds,
                sys_geom.measure_durations,
                target_staff=target_st,
                prefer_center=(target_tag == "<reh>"),
                allow_cross_staff_on_empty_bar=(target_tag in ("<tempo>", "<reh>")),
            )
            if mapped_note is not None:
                anchor_nidx = int(mapped_note.nidx)
                anchor_staff = int(mapped_note.staff_idx)
                anchor_part = int(mapped_note.part_idx)
                anchor_measure = int(mapped_note.meas_idx) + 1
                anchor_onset = float(mapped_note.onset_beats)
                anchor_x_norm = float(mapped_note.x_norm)

        bekern_tokens = [target_tag]
        if anchor_nidx is not None:
            bekern_tokens.append(f"@{anchor_nidx}")
        bekern_tokens.extend(clean_text.split())
        bekern_tokens.append(TEXT_SPAN_CLOSE_TOKEN)

        promoted.append(
            {
                "cls": cls_name,
                "tag": target_tag,
                "text": clean_text,
                "ocr_conf": _clamp01(float(ocr_conf)),
                "conf": _clamp01(float(reg.get("conf", 0.0))),
                "bbox": bb,
                "orientation_deg": int(reg.get("orientation_deg", 0) or 0),
                "source": "prose_layout_head_promoted",
                "musical_anchor": {
                    "system_index": int(best_sys),
                    "staff_index": int(anchor_staff),
                    "part_id": f"P{anchor_part + 1}",
                    "measure": int(anchor_measure),
                    "note_index": anchor_nidx,
                    "onset_beats": float(anchor_onset),
                    "x_norm": float(anchor_x_norm),
                    "tag": target_tag,
                },
                "bekern_tokens": bekern_tokens,
            }
        )

    return promoted


__all__ = [
    "OCRBackend",
    "RapidOCRBackend",
    "TrOCRHTRBackend",
    "PaddleOCRVLBackend",
    "HybridOCRBackend",
    "build_ocr_backend",
    "is_dummy_bbox",
    "validate_ocr_text_for_tag",
    "estimate_system_measure_x_bounds",
    "route_box_to_staff",
    "map_box_x_to_note_anchor",
    "refine_bekern_with_ocr",
    "promote_unanchored_prose_boxes",
]
