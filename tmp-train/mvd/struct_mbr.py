"""Confidence-Gated Multi-Contrast x Multi-Scale Structural-MBR Reranker (EXP-INF-03).

Pure CPU (PIL + numpy; optional OpenCV CLAHE; zero torch dependency) module for
eliminating tail catastrophic OMR failures (truncation, dropped systems,
runaway repetition loops, iron-gall/low-contrast photo derailment) with 0%
latency overhead on clean high-confidence pages.
"""

from __future__ import annotations

import difflib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback when OpenCV is absent
    cv2 = None

_ABSTENTION_SPECIAL_TOKENS = frozenset(
    {
        "<bos>",
        "<eos>",
        "<pad>",
        "<sys>",
        "<schema:v1>",
        "<schema:v2a>",
        "<schema:full>",
    }
)

# Trigger thresholds (Pass 1 -> MBR gating)
TRIGGER_MEAN_LOGPROB_THR = -0.10
TRIGGER_MTP_ACC_THR = 0.90
TRIGGER_SYS_PRED_MIN = 1.5
TRIGGER_SYS_DIFF_MIN = 0.85
TRIGGER_RBE_MAX = 2
TRIGGER_CONSEC_REST_BARS_MIN = 4

# Negative-control clean abstention guard
NC_ABSTAIN_MIN_LOGPROB = -0.05
NC_ABSTAIN_MAX_SYS_PRED = 0.5

# Structural-MBR candidate scoring weights
WEIGHT_EOS_BONUS = 0.35
WEIGHT_SYS_MISMATCH = -0.25
WEIGHT_RBE_PENALTY = -0.08
RBE_CAP = 10
WEIGHT_LOGPROB = 1.5
WEIGHT_PAIRWISE_LCS = 0.40
REPEAT_RATIO_THR = 0.35
WEIGHT_REPEAT_PENALTY = -1.0
WEIGHT_SYS_OVERRUN = -0.40
SWAP_MARGIN_CLEAN_PASS1 = 0.025

# View generation defaults
HIRES_SCALE = 1.18
HIRES_CAP_DIM = 2048
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
BG_FLAT_TARGET = 245.0
BG_FLAT_GAMMA = 1.12
BG_FLAT_DOWNSAMPLE = 4
BG_FLAT_CLOSE_SIZE = 7
BG_FLAT_BLUR_RADIUS = 12.0
BG_FLAT_MIN_BG = 32.0
DEFAULT_MBR_VIEWS: Tuple[str, ...] = ("hires",)


def _round_mult16(val: float, *, min_val: int = 16, max_val: int = 2048) -> int:
    rounded = int(round(float(val) / 16.0)) * 16
    return max(int(min_val), min(int(max_val), rounded))


def _resize_to_max_dim(
    img: Image.Image,
    max_dim: int,
    *,
    allow_upscale: bool = False,
    max_upscale: float = 1.0,
) -> Image.Image:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    orig_w, orig_h = rgb.size
    max_side = max(orig_w, orig_h, 1)
    if allow_upscale:
        scale = min(float(max_upscale), float(max_dim) / float(max_side))
    else:
        scale = min(1.0, float(max_dim) / float(max_side))
    target_w = _round_mult16(orig_w * scale, min_val=16, max_val=max_dim)
    target_h = _round_mult16(orig_h * scale, min_val=16, max_val=max_dim)
    if (orig_w, orig_h) == (target_w, target_h):
        return rgb.copy()
    return rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)


def is_empty_abstention(tokens: Sequence[str]) -> bool:
    """Return True when ``tokens`` contain no musical content (clean abstention)."""
    for tok in tokens:
        t = str(tok).strip()
        if not t or t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        return False
    return True


def count_emitted_systems(tokens: Sequence[str]) -> int:
    """Count emitted non-empty musical systems separated by ``<sys>``."""
    if is_empty_abstention(tokens):
        return 0
    systems = 0
    has_musical = False
    for tok in tokens:
        t = str(tok).strip()
        if t == "<sys>":
            if has_musical:
                systems += 1
                has_musical = False
        elif t and t not in _ABSTENTION_SPECIAL_TOKENS:
            has_musical = True
    if has_musical:
        systems += 1
    return systems


def max_consecutive_rest_bars(tokens: Sequence[str]) -> int:
    """Return the longest run of consecutive full-bar rests (``bar-rest``) in ``tokens``.

    Barlines (``bar`` / ``bar-*`` except ``bar-rest``) and structural tags
    (``<staff>``, ``<sys>``, ``<bos>``, ``<eos>``, ``<pad>``, ``<schema:*>``)
    do not break a run; any pitched note or other musical token resets the run.
    """
    best = 0
    cur = 0
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        if t == "bar-rest":
            cur += 1
            if cur > best:
                best = cur
        elif t == "bar" or t.startswith("bar-") or t == "<staff>" or t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        else:
            cur = 0
    return best


def measure_repeat_ratio(tokens: Sequence[str]) -> float:
    """Return the fraction of repeated consecutive measure bigrams in ``tokens``.

    Measures are delimited by barlines (``bar`` / ``bar-*`` except ``bar-rest``)
    and system breaks (``<sys>``). Returns ``0.0`` when fewer than 2 non-empty
    measures are present. High values (e.g. ``> 0.35``) indicate runaway
    measure/system repetition loops that otherwise inflate ``mean_logprob``.
    """
    measures: List[Tuple[str, ...]] = []
    cur: List[str] = []
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        if t == "<sys>" or t == "bar" or (t.startswith("bar-") and t != "bar-rest"):
            if cur:
                measures.append(tuple(cur))
                cur = []
            continue
        if t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        cur.append(t)
    if cur:
        measures.append(tuple(cur))

    if len(measures) < 2:
        return 0.0

    bigrams = [(measures[i], measures[i + 1]) for i in range(len(measures) - 1)]
    n_total = len(bigrams)
    n_unique = len(set(bigrams))
    return float(n_total - n_unique) / float(n_total)


def should_trigger_struct_mbr(
    pass1_meta: Mapping[str, Any],
    *,
    rest_bar_excess_unreferenced: Optional[bool] = None,
) -> bool:
    """Return True iff Pass 1 shows a low-confidence or structural anomaly.

    Clean high-confidence pages return ``False`` (0% latency overhead).
    Triggers when ANY of the following hold:
      1. ``not hit_eos`` (truncated)
      2. ``mean_logprob < -0.10``
      3. ``mtp_acc < 0.90``
      4. ``sys_count_pred >= 1.5`` and ``abs(emitted_sys - sys_count_pred) >= 0.85``
      5. Referenced: ``rest_bar_excess > 2``.
         Unreferenced (``rest_bar_excess_unreferenced=True``, e.g. NorthStar
         where no beKern GT exists): ``max_consecutive_rest_bars(toks) >= 4``
         (does NOT trigger on raw scattered ``rest_bar_hyp > 2``).
    """
    hit_eos = bool(pass1_meta.get("hit_eos", True))
    if not hit_eos:
        return True

    mean_lp = pass1_meta.get("mean_logprob")
    sys_pred = pass1_meta.get("sys_count_pred")

    # Guard: clean high-confidence negative-control abstentions ([BOS, EOS]) must NOT
    # trigger 3x MBR decoding even if mtp_acc is None or 0.0 (no drafts proposed).
    has_empty_abstention = (
        ("toks" in pass1_meta and is_empty_abstention(pass1_meta.get("toks") or ()))
        or (
            "toks" not in pass1_meta
            and pass1_meta.get("emitted_sys") is not None
            and int(pass1_meta["emitted_sys"]) == 0
        )
    )
    if (
        has_empty_abstention
        and (mean_lp is None or float(mean_lp) > NC_ABSTAIN_MIN_LOGPROB)
        and (sys_pred is None or float(sys_pred) < NC_ABSTAIN_MAX_SYS_PRED)
    ):
        return False

    if mean_lp is not None and float(mean_lp) < TRIGGER_MEAN_LOGPROB_THR:
        return True

    mtp_acc = pass1_meta.get("mtp_acc")
    if mtp_acc is not None and float(mtp_acc) < TRIGGER_MTP_ACC_THR:
        return True

    if sys_pred is not None and float(sys_pred) >= TRIGGER_SYS_PRED_MIN:
        emitted_sys = pass1_meta.get("emitted_sys")
        if emitted_sys is None:
            emitted_sys = count_emitted_systems(pass1_meta.get("toks") or ())
        if abs(int(emitted_sys) - float(sys_pred)) >= TRIGGER_SYS_DIFF_MIN - 1e-9:
            return True

    if rest_bar_excess_unreferenced is None:
        unreferenced = bool(pass1_meta.get("rest_bar_excess_unreferenced", False))
    else:
        unreferenced = bool(rest_bar_excess_unreferenced)

    if unreferenced:
        toks = pass1_meta.get("toks") or pass1_meta.get("hyp_toks") or ()
        if max_consecutive_rest_bars(toks) >= TRIGGER_CONSEC_REST_BARS_MIN:
            return True
    else:
        rbe = pass1_meta.get("rest_bar_excess")
        if rbe is not None and int(rbe) > TRIGGER_RBE_MAX:
            return True

    return False


def apply_clahe_rgb(
    img_pil: Image.Image,
    *,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID,
) -> Image.Image:
    """Apply adaptive local contrast normalization (CLAHE on LAB L-channel)."""
    rgb = img_pil if img_pil.mode == "RGB" else img_pil.convert("RGB")
    if cv2 is None:  # pragma: no cover
        return ImageOps.autocontrast(rgb, cutoff=1)
    arr = np.asarray(rgb, dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    out_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(out_rgb, mode="RGB")


def apply_bg_flat_rgb(
    img_pil: Image.Image,
    *,
    target_bg: float = BG_FLAT_TARGET,
    gamma: float = BG_FLAT_GAMMA,
    downsample: int = BG_FLAT_DOWNSAMPLE,
    close_size: int = BG_FLAT_CLOSE_SIZE,
    blur_radius: float = BG_FLAT_BLUR_RADIUS,
    min_bg: float = BG_FLAT_MIN_BG,
) -> Image.Image:
    """Illumination-divided (background-flattened) view in pure PIL + NumPy.

    Estimates the slowly-varying paper background via downsampled morphological
    closing (``MaxFilter`` -> ``MinFilter``) + large-kernel Gaussian blur,
    divides luminance by the estimated background (``clip(img / bg * 245, 0, 255)``),
    and applies a gentle gamma curve. Flattens uneven lighting, aged parchment,
    and iron-gall bleed-through without amplifying high-frequency paper grain.
    """
    luma_im = img_pil if img_pil.mode == "L" else img_pil.convert("L")
    w, h = luma_im.size
    ds = max(1, int(downsample))
    ds_w = max(8, w // ds)
    ds_h = max(8, h // ds)

    c_size = int(close_size)
    if c_size < 3:
        c_size = 3
    if c_size % 2 == 0:
        c_size += 1
    erode_size = max(3, c_size - 2)
    if erode_size % 2 == 0:
        erode_size -= 1

    bg_small = luma_im.resize((ds_w, ds_h), Image.Resampling.BILINEAR)
    bg_small = bg_small.filter(ImageFilter.MaxFilter(size=c_size))
    bg_small = bg_small.filter(ImageFilter.MinFilter(size=erode_size))
    if float(blur_radius) > 0.0:
        bg_small = bg_small.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    bg_full = bg_small.resize((w, h), Image.Resampling.BILINEAR)

    luma = np.asarray(luma_im, dtype=np.float32)
    bg = np.maximum(np.asarray(bg_full, dtype=np.float32), float(min_bg))
    flat = np.clip(luma / bg * float(target_bg), 0.0, 255.0)
    if abs(float(gamma) - 1.0) > 1e-6:
        flat = np.clip(255.0 * np.power(flat / 255.0, float(gamma)), 0.0, 255.0)
    out_u8 = np.rint(flat).astype(np.uint8)
    out_rgb = np.repeat(out_u8[:, :, None], 3, axis=2)
    return Image.fromarray(out_rgb, mode="RGB")


DEFAULT_AUTO_BG_FLAT_BGR_THR = 0.26
DEFAULT_AUTO_BG_FLAT_DYN_THR = 0.55
DEFAULT_AUTO_BG_FLAT_SPARSE_WHITE_P5 = 0.85


def should_auto_bg_flat(
    img_pil: Image.Image,
    *,
    bg_range_thr: float = DEFAULT_AUTO_BG_FLAT_BGR_THR,
    dyn_range_thr: float = DEFAULT_AUTO_BG_FLAT_DYN_THR,
    proxy_max_dim: int = 512,
    grid_n: int = 8,
) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether a page needs illumination flattening (``EXP-V3-10 Phase A2``).

    Measures two normalized ``[0, 1]`` luma statistics on a fast ``<= 512px``
    grayscale proxy:
      - ``bgR``: 8x8 block background luma range
        ``(p95_bg - p5_bg) / max(p95_bg, 1e-3)``, where each block's local
        paper background is its 85th-percentile luma (ignoring notation ink).
      - ``dyn_range``: global ``(p95 - p5)`` luma spread.

    Triggers iff BOTH ``bgR > bg_range_thr`` (default ``0.26``) AND
    ``dyn_range < dyn_range_thr`` (default ``0.55``) (and not a clean white
    sparse page), preventing false triggers on flat thin-line digital renders
    (``bgR=0``) and high-contrast photos (``dyn_range >= 0.55``).
    """
    luma_im = img_pil if img_pil.mode == "L" else img_pil.convert("L")
    w, h = luma_im.size
    if w < 16 or h < 16:
        return False, {
            "bg_flat_triggered": False,
            "bgR": 0.0,
            "dyn_range": 1.0,
            "p5": 0.0,
            "p95": 1.0,
            "reason": "too_small",
        }
    max_side = max(w, h)
    # Use strided subsampling (never bilinear blur!) for p5/p95 so thin 1-2px
    # crisp black staff lines on clean printed pages are not blurred into gray.
    full_luma = np.asarray(luma_im, dtype=np.float32) * (1.0 / 255.0)
    stride = max(1, int(max_side // max(1, proxy_max_dim)))
    luma_sharp = full_luma[::stride, ::stride]
    p1, p5, p95 = np.percentile(luma_sharp, [1.0, 5.0, 95.0])
    p1_f, p5_f, p95_f = float(p1), float(p5), float(p95)
    dyn_range = p95_f - p5_f

    if proxy_max_dim > 0 and max_side > proxy_max_dim:
        scale = float(proxy_max_dim) / float(max_side)
        pw = max(16, int(round(w * scale)))
        ph = max(16, int(round(h * scale)))
        luma = np.asarray(
            luma_im.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32
        ) * (1.0 / 255.0)
    else:
        pw, ph = w, h
        luma = full_luma

    gn = max(2, int(grid_n))
    ys = np.linspace(0, ph, gn + 1, dtype=np.int32)
    xs = np.linspace(0, pw, gn + 1, dtype=np.int32)
    block_bgs: List[float] = []
    for r in range(gn):
        y0, y1 = int(ys[r]), int(ys[r + 1])
        if y1 <= y0:
            continue
        for c in range(gn):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if x1 <= x0:
                continue
            blk = luma[y0:y1, x0:x1]
            block_bgs.append(float(np.percentile(blk, 85.0)))

    if block_bgs:
        p5_bg, p95_bg = np.percentile(np.asarray(block_bgs, dtype=np.float32), [5.0, 95.0])
        bg_r = float((p95_bg - p5_bg) / max(float(p95_bg), 1e-3))
    else:
        bg_r = 0.0

    # Clean high-contrast sparse printed page guard: bright white paper (p95 >= 0.90)
    # with either crisp black ink (p1 <= 0.25) or mostly white blank page (p5 >= 0.85).
    is_clean_white_sparse = (p95_f >= 0.90) and (p5_f >= DEFAULT_AUTO_BG_FLAT_SPARSE_WHITE_P5 or p1_f <= 0.25)
    trig_bgr = bg_r > float(bg_range_thr)
    trig_dyn = (dyn_range < float(dyn_range_thr)) and (not is_clean_white_sparse)
    triggered = bool(trig_bgr and trig_dyn)
    if triggered:
        reason = "bgR+dyn_range"
    elif trig_bgr:
        reason = "skip_high_contrast"
    elif trig_dyn:
        reason = "skip_flat_bg"
    else:
        reason = "clean_skip"
    return triggered, {
        "bg_flat_triggered": triggered,
        "bgR": round(bg_r, 4),
        "dyn_range": round(dyn_range, 4),
        "p5": round(p5_f, 4),
        "p95": round(p95_f, 4),
        "reason": reason,
    }


def auto_bg_flat_rgb(
    img_pil: Image.Image,
    *,
    bg_range_thr: float = DEFAULT_AUTO_BG_FLAT_BGR_THR,
    dyn_range_thr: float = DEFAULT_AUTO_BG_FLAT_DYN_THR,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Auto-gated ``apply_bg_flat_rgb``: strictly NO-OP (bit-identical) on clean flat pages."""
    triggered, meta = should_auto_bg_flat(
        img_pil, bg_range_thr=bg_range_thr, dyn_range_thr=dyn_range_thr
    )
    if not triggered:
        return img_pil, meta
    return apply_bg_flat_rgb(img_pil), meta


def generate_mbr_views(
    img_pil: Image.Image,
    base_max_dim: int = 1536,
    *,
    view_names: Sequence[str] = DEFAULT_MBR_VIEWS,
) -> List[Dict[str, Any]]:
    """Produce complementary views on top of Pass 1 (``orig @ base_max_dim``).

    Default views (``DEFAULT_MBR_VIEWS = ("bg_flat", "hires")``):
    * ``bg_flat``: Illumination-divided / background-flattened RGB at
      ``base_max_dim`` (flattens aged parchment, shadows, and iron-gall
      bleed-through without amplifying paper grain like CLAHE).
    * ``hires``: Higher-resolution RGB at
      ``min(2048, int(base_max_dim * 1.18))`` (rescues dense 4-staff quartets
      and 6-system Debussy pages).
    * ``clahe`` (opt-in via ``view_names``): CLAHE adaptive local-contrast
      normalized RGB at ``base_max_dim``.
    """
    base_dim = max(16, int(base_max_dim))
    hires_dim = min(HIRES_CAP_DIM, int(base_dim * HIRES_SCALE))
    hires_dim = max(base_dim, hires_dim)

    rgb = img_pil if img_pil.mode == "RGB" else img_pil.convert("RGB")
    base_rgb: Optional[Image.Image] = None
    out: List[Dict[str, Any]] = []
    for raw_name in view_names:
        name = str(raw_name).strip().lower()
        if name == "bg_flat":
            if base_rgb is None:
                base_rgb = _resize_to_max_dim(rgb, base_dim, allow_upscale=False)
            out.append({"name": "bg_flat", "image": apply_bg_flat_rgb(base_rgb), "max_dim": base_dim})
        elif name == "clahe":
            if base_rgb is None:
                base_rgb = _resize_to_max_dim(rgb, base_dim, allow_upscale=False)
            out.append({"name": "clahe", "image": apply_clahe_rgb(base_rgb), "max_dim": base_dim})
        elif name == "hires":
            hires_img = _resize_to_max_dim(
                rgb,
                hires_dim,
                allow_upscale=True,
                max_upscale=HIRES_SCALE,
            )
            out.append({"name": "hires", "image": hires_img, "max_dim": hires_dim})
        else:
            raise ValueError(f"Unknown MBR view name: {raw_name!r}")
    return out


def pairwise_tok_lcs(toks_a: Sequence[str], toks_b: Sequence[str]) -> float:
    """Normalized pairwise token sequence similarity in ``[0.0, 1.0]``."""
    a = list(toks_a)
    b = list(toks_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return float(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio())


def _score_candidate(
    cand: Mapping[str, Any],
    mean_pairwise_lcs: float,
    *,
    ref_sys_pred: Optional[float] = None,
) -> Dict[str, float]:
    toks = cand.get("toks") or ()
    hit_eos = bool(cand.get("hit_eos", False))
    eos_bonus = WEIGHT_EOS_BONUS if hit_eos else 0.0

    sys_pred = ref_sys_pred if ref_sys_pred is not None else cand.get("sys_count_pred")
    sys_overrun = 0
    sys_overrun_penalty = 0.0
    if sys_pred is not None and float(sys_pred) >= TRIGGER_SYS_PRED_MIN:
        emitted_sys = cand.get("emitted_sys")
        if emitted_sys is None:
            emitted_sys = count_emitted_systems(toks)
        emitted_sys_i = int(emitted_sys)
        sys_pred_f = float(sys_pred)
        sys_match_score = WEIGHT_SYS_MISMATCH * abs(emitted_sys_i - round(sys_pred_f))
        sys_overrun = max(0, emitted_sys_i - (math.ceil(sys_pred_f) + 1))
        if sys_overrun > 0:
            sys_overrun_penalty = WEIGHT_SYS_OVERRUN * float(sys_overrun)
    else:
        sys_match_score = 0.0

    repeat_ratio = measure_repeat_ratio(toks)
    repeat_penalty = (
        WEIGHT_REPEAT_PENALTY * (repeat_ratio - REPEAT_RATIO_THR)
        if repeat_ratio > REPEAT_RATIO_THR
        else 0.0
    )

    if bool(cand.get("rest_bar_excess_unreferenced", False)):
        rbe = max(0, max_consecutive_rest_bars(toks) - (TRIGGER_CONSEC_REST_BARS_MIN - 1))
    else:
        rbe = int(cand.get("rest_bar_excess", 0) or 0)
    rbe_penalty = WEIGHT_RBE_PENALTY * min(RBE_CAP, max(0, rbe))

    mean_lp = cand.get("mean_logprob")
    logprob_term = WEIGHT_LOGPROB * float(mean_lp) if mean_lp is not None else 0.0

    pairwise_lcs_consensus = WEIGHT_PAIRWISE_LCS * float(mean_pairwise_lcs)
    total_score = (
        eos_bonus
        + sys_match_score
        + sys_overrun_penalty
        + repeat_penalty
        + rbe_penalty
        + logprob_term
        + pairwise_lcs_consensus
    )
    return {
        "eos_bonus": round(eos_bonus, 6),
        "sys_match_score": round(sys_match_score, 6),
        "sys_overrun": int(sys_overrun),
        "sys_overrun_penalty": round(sys_overrun_penalty, 6),
        "measure_repeat_ratio": round(repeat_ratio, 6),
        "repeat_penalty": round(repeat_penalty, 6),
        "rbe_penalty": round(rbe_penalty, 6),
        "logprob_term": round(logprob_term, 6),
        "mean_pairwise_tok_lcs": round(float(mean_pairwise_lcs), 6),
        "pairwise_lcs_consensus": round(pairwise_lcs_consensus, 6),
        "total_score": round(total_score, 6),
    }


def select_best_mbr_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Select the best candidate under the structural + MBR consensus objective.

    Preserves clean negative-control abstention when Pass 1 (``candidates[0]``)
    abstained cleanly (``len(toks) == 0`` / empty abstention) with high
    confidence (``mean_logprob > -0.05`` and ``sys_count_pred < 0.5``).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    n = len(candidates)
    tok_lists: List[List[str]] = [list(c.get("toks") or ()) for c in candidates]

    # Pairwise LCS matrix (symmetric)
    mean_lcs_per_cand: List[float] = [0.0] * n
    if n > 1:
        sim = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                s = pairwise_tok_lcs(tok_lists[i], tok_lists[j])
                sim[i][j] = s
                sim[j][i] = s
        for i in range(n):
            mean_lcs_per_cand[i] = sum(sim[i][j] for j in range(n) if j != i) / float(n - 1)

    # Score all candidates against a single shared reference sys_count_pred from Pass 1
    # (native training resolution) so an OOD view cannot earn a spurious sys-match bonus
    # by under-predicting its own sys_count_pred.
    pass1 = candidates[0]
    pass1_lp = pass1.get("mean_logprob")
    pass1_sys_pred = pass1.get("sys_count_pred")
    ref_sys_pred: Optional[float] = float(pass1_sys_pred) if pass1_sys_pred is not None else None

    breakdowns = [
        _score_candidate(candidates[i], mean_lcs_per_cand[i], ref_sys_pred=ref_sys_pred)
        for i in range(n)
    ]
    scores = [b["total_score"] for b in breakdowns]

    # Guard: preserve high-confidence Pass 1 clean abstention (negative controls)
    if (
        is_empty_abstention(tok_lists[0])
        and pass1_lp is not None
        and float(pass1_lp) > NC_ABSTAIN_MIN_LOGPROB
        and pass1_sys_pred is not None
        and float(pass1_sys_pred) < NC_ABSTAIN_MAX_SYS_PRED
    ):
        winner = dict(pass1)
        winner.update(
            {
                "mbr_index": 0,
                "mbr_swapped": False,
                "mbr_score": scores[0],
                "mbr_breakdown": breakdowns[0],
                "mbr_preserved_abstention": True,
                "mbr_all_scores": scores,
            }
        )
        return winner

    # Hysteresis: when Pass 1 is structurally healthy (hit EOS, non-empty, no repeat loop,
    # no rest-bar excess, no system overrun), require a meaningful score margin before
    # overriding it with an OOD view. Broken Pass 1 candidates swap at margin 0.0.
    pass1_clean = (
        bool(pass1.get("hit_eos", False))
        and not is_empty_abstention(tok_lists[0])
        and breakdowns[0]["repeat_penalty"] == 0.0
        and breakdowns[0]["rbe_penalty"] == 0.0
        and breakdowns[0]["sys_overrun"] == 0
    )
    swap_margin = SWAP_MARGIN_CLEAN_PASS1 if pass1_clean else 0.0

    best_idx = 0
    best_score = scores[0]
    for i in range(1, n):
        # Never swap to a view that produced the exact same token sequence (e.g. blank-staff abstention)
        if tok_lists[i] == tok_lists[0]:
            continue
        req_margin = swap_margin if best_idx == 0 else 0.0
        if scores[i] > best_score + req_margin:
            best_score = scores[i]
            best_idx = i

    winner = dict(candidates[best_idx])
    winner.update(
        {
            "mbr_index": best_idx,
            "mbr_swapped": bool(best_idx != 0),
            "mbr_score": best_score,
            "mbr_breakdown": breakdowns[best_idx],
            "mbr_preserved_abstention": False,
            "mbr_all_scores": scores,
        }
    )
    return winner
