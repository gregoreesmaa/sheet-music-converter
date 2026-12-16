#!/usr/bin/env python3
"""G10 Closed-Loop NorthStar-to-Deficits Planner (VARIANCE.md v6.3).

Parses an `OMR-NorthStar v0.3` evaluation JSON (supporting both full
`layer1_headline`/`layer2_matrix_and_deltas`/`layer3_error_taxonomy`/`layer4_forensic_pack`
reports and compact `headline` / flat metric dicts) plus an optional user-bug tag
JSON into a prioritized `deficits.json` mapping worst categories/axes
(CDR/RWP/ALS/HWM, s_note/s_struct/s_expr/s_play, tuplets, dynamics, slurs, etc.)
to target `micro_v6`, `var10`, and JIT renderer weights.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


SCHEMA_VERSION = "g10_deficits_v1"

RENDERER_KEYS: Tuple[str, ...] = ("verovio", "lilypond", "musescore", "hw_sim")
PRINTED_RENDERER_KEYS: Tuple[str, ...] = ("verovio", "lilypond", "musescore")

# Domain-grounded routing tables mapping NorthStar categories / axes / primitives / user tags
# to (renderer_boosts, micro_v6_boosts, var10_boosts).
STRATUM_ROUTING: Dict[str, Dict[str, Dict[str, float]]] = {
    "HWM": {
        "renderers": {"hw_sim": 1.0, "lilypond": 0.15},
        "micro_v6": {"m2_slur_curve": 0.7, "m1_beam_slope": 0.6, "m5_accidental": 0.5},
        "var10": {"domain:hw_sim": 1.0, "era:19c": 0.6, "era:20c_21c": 0.8},
    },
    "RWP": {
        "renderers": {"verovio": 0.5, "musescore": 0.5, "hw_sim": 0.35},
        "micro_v6": {"m10_page_size": 0.6, "m6_barline": 0.4, "m1_beam_slope": 0.4},
        "var10": {"capture:photo": 1.0, "domain:printed": 0.5},
    },
    "ALS": {
        "renderers": {"lilypond": 0.85, "musescore": 0.4, "verovio": 0.25},
        "micro_v6": {"m4_mmrest_style": 0.7, "m6_barline": 0.6, "m10_mnum": 0.5},
        "var10": {"era:19c": 0.8, "era:<=18c": 0.6, "capture:photo": 0.5},
    },
    "CDR": {
        "renderers": {"verovio": 0.6, "musescore": 0.6, "lilypond": 0.5},
        "micro_v6": {"m0_bracket": 0.5, "m3_dyn_style": 0.5, "m8_harm": 0.4},
        "var10": {"capture:clean": 0.8, "domain:printed": 0.9},
    },
}

AXIS_ROUTING: Dict[str, Dict[str, Dict[str, float]]] = {
    "s_expr": {
        "renderers": {"musescore": 0.5, "lilypond": 0.5, "verovio": 0.4},
        "micro_v6": {
            "m2_slur_curve": 0.9,
            "m3_dyn_style": 0.9,
            "m7_articulation": 0.7,
            "m8_harm": 0.6,
        },
        "var10": {"style:romantic": 0.5, "style:jazz": 0.4},
    },
    "s_expr_text_nonempty": {
        "renderers": {"musescore": 0.65, "verovio": 0.55, "lilypond": 0.45},
        "micro_v6": {
            "m9_lyric_font": 1.0,
            "m8_harm": 0.85,
            "m3_dyn_style": 0.6,
            "m10_mnum": 0.5,
        },
        "var10": {"tier:T5_vocal_ensemble": 0.9, "style:jazz": 0.7, "style:romantic": 0.5},
    },
    "s_expr_text": {
        "renderers": {"musescore": 0.6, "verovio": 0.5, "lilypond": 0.45},
        "micro_v6": {
            "m9_lyric_font": 0.95,
            "m8_harm": 0.8,
            "m3_dyn_style": 0.55,
            "m10_mnum": 0.45,
        },
        "var10": {"tier:T5_vocal_ensemble": 0.85, "style:jazz": 0.65, "style:romantic": 0.45},
    },
    "s_expr_music": {
        "renderers": {"musescore": 0.5, "lilypond": 0.55, "verovio": 0.4, "hw_sim": 0.25},
        "micro_v6": {
            "m2_slur_curve": 0.95,
            "m3_dyn_style": 0.9,
            "m3_hairpin": 0.8,
            "m7_articulation": 0.8,
        },
        "var10": {"style:romantic": 0.7, "domain:hw_sim": 0.35},
    },
    "s_note": {
        "renderers": {"verovio": 0.45, "lilypond": 0.45, "hw_sim": 0.45},
        "micro_v6": {"m5_dbl_sharp": 0.8, "m1_beam_slope": 0.7, "m0_bracket": 0.6},
        "var10": {"domain:printed": 0.4, "domain:hw_sim": 0.4},
    },
    "s_struct": {
        "renderers": {"musescore": 0.6, "lilypond": 0.5, "verovio": 0.4},
        "micro_v6": {"m4_mmrest_style": 0.8, "m6_barline": 0.8, "m10_mnum": 0.7},
        "var10": {"tier:T4_quartet_satb": 0.7, "tier:T6_large_band_orch": 0.6},
    },
    "s_play": {
        "renderers": {"verovio": 0.5, "lilypond": 0.5, "musescore": 0.4},
        "micro_v6": {"m0_bracket": 0.85, "m0_digit": 0.85, "m1_beam_slope": 0.6},
        "var10": {"tier:T3_keyboard": 0.5, "tier:T4_quartet_satb": 0.5},
    },
}

PAIRED_DELTA_ROUTING: Dict[str, Dict[str, Dict[str, float]]] = {
    "delta_engraver": {
        # Positive delta_engraver (MuseScore >> LilyPond) is LilyPond-driven;
        # keep multi-engraver variance via verovio/musescore.
        "renderers": {"lilypond": 1.0, "verovio": 0.25, "musescore": 0.15},
        "micro_v6": {
            "m4_mmrest_style": 0.7,
            "m6_barline": 0.6,
            "m2_slur_curve": 0.5,
            "m1_beam_slope": 0.5,
        },
        "var10": {"domain:printed": 0.8, "era:19c": 0.4, "era:20c_21c": 0.4},
    },
    "delta_photo": {
        # Negative delta_photo (RWP < CDR) indicates phone-photo degradation gap.
        "renderers": {"verovio": 0.5, "musescore": 0.5, "lilypond": 0.3, "hw_sim": 0.25},
        "micro_v6": {"m10_page_size": 0.6, "m1_beam_slope": 0.4},
        "var10": {"capture:photo": 1.0, "domain:printed": 0.6},
    },
    "delta_hwm_photo": {
        # Negative delta_hwm_photo (HWM_photo < HWM_clean) indicates handwritten photo gap.
        "renderers": {"hw_sim": 1.0},
        "micro_v6": {"m10_page_size": 0.6, "m2_slur_curve": 0.5, "m1_beam_slope": 0.5},
        "var10": {"domain:hw_sim": 1.0, "capture:photo": 1.0, "era:20c_21c": 0.6},
    },
    "delta_handwriting": {
        # Negative delta_handwriting (HWM < printed) indicates handwriting gap.
        "renderers": {"hw_sim": 1.0},
        "micro_v6": {"m2_slur_curve": 0.7, "m1_beam_slope": 0.6, "m5_accidental": 0.5},
        "var10": {"domain:hw_sim": 1.0, "era:19c": 0.6, "era:20c_21c": 0.8},
    },
}

PRIMITIVE_AND_TAXONOMY_ROUTING: Dict[str, Dict[str, Dict[str, float]]] = {
    "tuplets": {
        "renderers": {"verovio": 0.6, "lilypond": 0.6, "musescore": 0.4},
        "micro_v6": {"m0_bracket": 1.0, "m0_digit": 1.0, "m0_placement": 0.8},
        "var10": {"primitive:tup_57911": 0.9},
    },
    "dynamics": {
        "renderers": {"musescore": 0.65, "verovio": 0.5, "lilypond": 0.45},
        "micro_v6": {"m3_dyn_style": 1.0, "m3_hairpin": 0.8},
        "var10": {"style:romantic": 0.5},
    },
    "slurs": {
        "renderers": {"lilypond": 0.65, "hw_sim": 0.55, "verovio": 0.4},
        "micro_v6": {"m2_slur_curve": 1.0, "m2_tie_arch": 0.8},
        "var10": {"domain:hw_sim": 0.4},
    },
    "accidentals": {
        "renderers": {"lilypond": 0.5, "verovio": 0.5, "hw_sim": 0.5},
        "micro_v6": {"m5_dbl_sharp": 1.0, "m5_cautionary": 0.9, "m5_accidental": 0.8},
        "var10": {"era:20c_21c": 0.5},
    },
    "pitch_accidental_pct": {
        "renderers": {"lilypond": 0.5, "verovio": 0.5, "hw_sim": 0.5},
        "micro_v6": {"m5_dbl_sharp": 0.9, "m5_cautionary": 0.8, "m5_accidental": 0.8},
        "var10": {"era:20c_21c": 0.4},
    },
    "rhythm_meter_pct": {
        "renderers": {"verovio": 0.6, "lilypond": 0.55, "musescore": 0.45},
        "micro_v6": {"m0_bracket": 0.9, "m0_digit": 0.85, "m1_beam_slope": 0.8},
        "var10": {"primitive:tup_57911": 0.7},
    },
    "engraving_expressive_pct": {
        "renderers": {"musescore": 0.6, "lilypond": 0.6, "verovio": 0.4},
        "micro_v6": {"m2_slur_curve": 0.9, "m3_dyn_style": 0.9, "m7_articulation": 0.75},
        "var10": {"style:romantic": 0.5},
    },
    "polyphony_routing_pct": {
        "renderers": {"lilypond": 0.65, "musescore": 0.6, "verovio": 0.4},
        "micro_v6": {"m1_beam_slope": 0.7, "m4_mmrest_style": 0.5},
        "var10": {"tier:T3_keyboard": 0.8, "tier:T4_quartet_satb": 0.8, "tier:T6_large_band_orch": 0.7},
    },
    "layout_segmentation_pct": {
        "renderers": {"musescore": 0.6, "verovio": 0.55, "lilypond": 0.45},
        "micro_v6": {"m10_page_size": 0.9, "m10_mnum": 0.7, "m6_barline": 0.6},
        "var10": {"orientation:landscape": 0.8, "tier:T6_large_band_orch": 0.7},
    },
    "global_context_drift_pct": {
        "renderers": {"musescore": 0.55, "lilypond": 0.55, "verovio": 0.45},
        "micro_v6": {"m6_barline": 0.8, "m5_cautionary": 0.7, "m10_mnum": 0.7},
        "var10": {"tier:T4_quartet_satb": 0.6},
    },
    "hallucination_truncation_pct": {
        "renderers": {"verovio": 0.5, "musescore": 0.5, "hw_sim": 0.4},
        "micro_v6": {"m10_page_size": 0.7, "m4_mmrest_style": 0.6},
        "var10": {"capture:photo": 0.6, "tier:T6_large_band_orch": 0.6},
    },
    "annotation_contamination_pct": {
        "renderers": {"hw_sim": 0.75, "verovio": 0.35},
        "micro_v6": {"m8_harm": 0.6, "m10_mnum": 0.5},
        "var10": {"capture:photo": 0.8, "domain:hw_sim": 0.7},
    },
    "chords": {
        "renderers": {"musescore": 0.6, "verovio": 0.6},
        "micro_v6": {"m8_harm": 1.0},
        "var10": {"style:jazz": 0.8},
    },
    "lyrics": {
        "renderers": {"musescore": 0.6, "lilypond": 0.5, "verovio": 0.5},
        "micro_v6": {"m9_lyric_font": 0.9},
        "var10": {"tier:T5_vocal_ensemble": 0.8},
    },
    "repeats": {
        "renderers": {"musescore": 0.55, "lilypond": 0.55, "verovio": 0.45},
        "micro_v6": {"m6_barline": 1.0, "m6_volta": 0.8},
        "var10": {"primitive:mrep": 0.8},
    },
    "multirest": {
        "renderers": {"lilypond": 0.65, "musescore": 0.6, "verovio": 0.4},
        "micro_v6": {"m4_mmrest_style": 1.0},
        "var10": {"primitive:multirest_ge2": 0.9},
    },
    "handwriting": {
        "renderers": {"hw_sim": 1.0},
        "micro_v6": {"m2_slur_curve": 0.6, "m1_beam_slope": 0.6},
        "var10": {"domain:hw_sim": 1.0, "era:20c_21c": 0.7},
    },
    "photo": {
        "renderers": {"verovio": 0.5, "musescore": 0.5, "hw_sim": 0.4},
        "micro_v6": {"m10_page_size": 0.5},
        "var10": {"capture:photo": 1.0},
    },
    "archival": {
        "renderers": {"lilypond": 0.8, "musescore": 0.4},
        "micro_v6": {"m4_mmrest_style": 0.6, "m6_barline": 0.5},
        "var10": {"era:19c": 0.8, "era:<=18c": 0.6},
    },
    "tab": {
        "renderers": {"musescore": 0.7, "verovio": 0.5},
        "micro_v6": {"m9_tab_style": 1.0},
        "var10": {"primitive:tab": 1.0},
    },
    "percussion": {
        "renderers": {"musescore": 0.65, "lilypond": 0.5, "verovio": 0.45},
        "micro_v6": {"m9_perc_notehead": 1.0},
        "var10": {"primitive:percussion": 1.0},
    },
    "dense_orch": {
        "renderers": {"lilypond": 0.6, "musescore": 0.6, "verovio": 0.4},
        "micro_v6": {"m10_page_size": 0.8, "m10_mnum": 0.7},
        "var10": {"tier:T6_large_band_orch": 1.0, "orientation:landscape": 0.7},
    },
}

_TAG_ALIASES: Dict[str, str] = {
    "tuplet": "tuplets",
    "triplet": "tuplets",
    "quintuplet": "tuplets",
    "dynamic": "dynamics",
    "hairpin": "dynamics",
    "crescendo": "dynamics",
    "slur": "slurs",
    "tie": "slurs",
    "accidental": "accidentals",
    "double_sharp": "accidentals",
    "chord": "chords",
    "harm": "chords",
    "lyric": "lyrics",
    "repeat": "repeats",
    "volta": "repeats",
    "mmrest": "multirest",
    "hw": "handwriting",
    "hwm": "handwriting",
    "rwp": "photo",
    "als": "archival",
    "orchestral": "dense_orch",
}


def _norm_01_score(val: float) -> float:
    """Normalize a score that may be in [0, 1] or [0, 100] into [0, 1]."""
    v = float(val)
    if v > 1.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))


def _norm_01_error(val: float, *, is_pct: bool = False) -> float:
    """Normalize an error rate/percentage into [0, 1].

    When `is_pct=True` (e.g. `*_pct` keys in `layer3_error_taxonomy`, which are
    always on the `[0, 100]` scale summing to 100.0), ALWAYS divide by `100.0`
    so sub-1% values like `0.1683` normalize to `0.001683` instead of being
    inflated 100x to `0.1683`.
    """
    v = float(val)
    if is_pct or v > 1.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))


def _extract_headline(eval_data: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("layer1_headline", "headline"):
        sub = eval_data.get(key)
        if isinstance(sub, Mapping):
            return sub
    return eval_data


def _extract_paired_deltas(eval_data: Mapping[str, Any]) -> Mapping[str, Any]:
    layer2 = eval_data.get("layer2_matrix_and_deltas")
    if isinstance(layer2, Mapping):
        pd = layer2.get("paired_deltas")
        if isinstance(pd, Mapping):
            return pd
        if any(k in layer2 for k in PAIRED_DELTA_ROUTING):
            return layer2
    pd = eval_data.get("paired_deltas")
    if isinstance(pd, Mapping):
        return pd
    return {}


def _parse_user_bugs(user_bugs: Any) -> List[Tuple[str, float, float]]:
    """Parse user-bug tag JSON into list of `(canonical_tag, count, severity_01)`."""
    if not user_bugs:
        return []
    out: List[Tuple[str, float, float]] = []

    if isinstance(user_bugs, Mapping):
        if isinstance(user_bugs.get("tags"), Mapping):
            items = user_bugs["tags"].items()
        elif isinstance(user_bugs.get("bugs"), list):
            return _parse_user_bugs(user_bugs["bugs"])
        else:
            items = user_bugs.items()
        for k, v in items:
            tag = str(k).strip().lower()
            if not tag or tag in ("schema_version", "generated_at", "source"):
                continue
            if isinstance(v, Mapping):
                cnt = float(v.get("count", 1.0))
                sev = float(v.get("severity", 0.7))
            elif isinstance(v, (int, float)):
                cnt = float(v)
                sev = 0.7
            else:
                continue
            if cnt > 0:
                out.append((tag, cnt, max(0.0, min(1.0, sev))))
    elif isinstance(user_bugs, list):
        for entry in user_bugs:
            if isinstance(entry, str):
                out.append((entry.strip().lower(), 1.0, 0.7))
            elif isinstance(entry, Mapping):
                tag = str(entry.get("tag") or entry.get("category") or entry.get("name") or "").strip().lower()
                if not tag:
                    continue
                cnt = float(entry.get("count", 1.0))
                sev = float(entry.get("severity", 0.7))
                if cnt > 0:
                    out.append((tag, cnt, max(0.0, min(1.0, sev))))
    return out


def build_deficits_from_northstar(
    eval_data: Mapping[str, Any],
    user_bugs: Optional[Any] = None,
    *,
    target_score: float = 95.0,
    top_k: int = 16,
) -> Dict[str, Any]:
    """Convert an OMR-NorthStar v0.3 eval JSON (+ optional user-bug tags) into `deficits.json`."""
    headline = _extract_headline(eval_data)
    target_01 = _norm_01_score(target_score)

    deficits: List[Dict[str, Any]] = []

    # 1. Strata (CDR / RWP / ALS / HWM)
    stratum_scores = headline.get("stratum_scores")
    stratum_cfr = headline.get("stratum_cfr") if isinstance(headline.get("stratum_cfr"), Mapping) else {}
    if isinstance(stratum_scores, Mapping):
        for strat, raw_q in stratum_scores.items():
            if raw_q is None:
                continue
            sk = str(strat).strip().upper()
            q01 = _norm_01_score(float(raw_q))
            cfr = _norm_01_error(float(stratum_cfr.get(strat, 0.0))) if strat in stratum_cfr and stratum_cfr.get(strat) is not None else 0.0
            gap = max(0.0, target_01 - q01)
            # Combine score gap + catastrophic failure rate
            mag = min(1.0, gap + 0.35 * cfr)
            if mag <= 0.0:
                continue
            route = STRATUM_ROUTING.get(sk, {"renderers": {}, "micro_v6": {}, "var10": {}})
            deficits.append({
                "id": f"stratum:{sk}",
                "kind": "stratum",
                "name": sk,
                "metric_value": round(float(raw_q), 4),
                "cfr": round(cfr, 4),
                "deficit_magnitude": round(mag, 4),
                "priority_score": round(mag * 1.25, 4),
                "target_renderers": dict(route["renderers"]),
                "target_micro_v6": dict(route["micro_v6"]),
                "target_var10": dict(route["var10"]),
            })

    # 2. Macro axes (s_note, s_struct, s_expr, s_play)
    axes_macro = headline.get("axes_macro")
    if isinstance(axes_macro, Mapping):
        for ax, raw_v in axes_macro.items():
            if raw_v is None:
                continue
            ak = str(ax).strip().lower()
            v01 = _norm_01_score(float(raw_v))
            gap = max(0.0, target_01 - v01)
            if gap <= 0.0:
                continue
            route = AXIS_ROUTING.get(ak, {"renderers": {}, "micro_v6": {}, "var10": {}})
            deficits.append({
                "id": f"axis:{ak}",
                "kind": "axis",
                "name": ak,
                "metric_value": round(float(raw_v), 4),
                "deficit_magnitude": round(gap, 4),
                "priority_score": round(gap * 1.05, 4),
                "target_renderers": dict(route["renderers"]),
                "target_micro_v6": dict(route["micro_v6"]),
                "target_var10": dict(route["var10"]),
            })

    # 2b. Layer-2 paired deltas (delta_engraver, delta_photo, delta_hwm_photo, delta_handwriting)
    paired_deltas = _extract_paired_deltas(eval_data)
    if isinstance(paired_deltas, Mapping):
        for dk_raw, raw_d in paired_deltas.items():
            if raw_d is None:
                continue
            dk = str(dk_raw).strip().lower()
            if dk not in PAIRED_DELTA_ROUTING:
                continue
            val = float(raw_d)
            route = PAIRED_DELTA_ROUTING[dk]
            if dk == "delta_engraver":
                if abs(val) <= 0.0:
                    continue
                mag = _norm_01_error(abs(val), is_pct=True)
                if val < 0.0:
                    target_renderers = {"musescore": 0.85, "verovio": 0.55, "lilypond": 0.20}
                else:
                    target_renderers = dict(route["renderers"])
            else:
                # delta_photo, delta_hwm_photo, delta_handwriting: negative = degradation gap
                if val >= 0.0:
                    continue
                mag = _norm_01_error(-val, is_pct=True)
                target_renderers = dict(route["renderers"])
            if mag <= 0.0:
                continue
            deficits.append({
                "id": f"paired_delta:{dk}",
                "kind": "paired_delta",
                "name": dk,
                "metric_value": round(val, 4),
                "deficit_magnitude": round(mag, 4),
                "priority_score": round(mag * 1.20, 4),
                "target_renderers": target_renderers,
                "target_micro_v6": dict(route["micro_v6"]),
                "target_var10": dict(route["var10"]),
            })

    # 3. Layer-3 error taxonomy (percentage of errors by category)
    tax = eval_data.get("layer3_error_taxonomy")
    if isinstance(tax, Mapping):
        for tk, raw_pct in tax.items():
            if raw_pct is None:
                continue
            tk_l = str(tk).strip().lower()
            err = _norm_01_error(float(raw_pct), is_pct=tk_l.endswith("_pct"))
            if err <= 0.0:
                continue
            route = PRIMITIVE_AND_TAXONOMY_ROUTING.get(tk_l, {"renderers": {}, "micro_v6": {}, "var10": {}})
            deficits.append({
                "id": f"error_taxonomy:{tk_l}",
                "kind": "error_taxonomy",
                "name": tk_l,
                "metric_value": round(float(raw_pct), 4),
                "deficit_magnitude": round(err, 4),
                "priority_score": round(err * 1.0, 4),
                "target_renderers": dict(route["renderers"]),
                "target_micro_v6": dict(route["micro_v6"]),
                "target_var10": dict(route["var10"]),
            })

    # 4. Fine-grained primitive / expressive sub-metrics (tuplets, dynamics, slurs, etc.)
    # Deduplicate across overlapping sections by keeping max priority_score per primitive:{pk_canon}.
    primitive_by_id: Dict[str, Dict[str, Any]] = {}
    for sub_key in ("sub_metrics", "primitive_scores", "expressive_axes", "axes_detail"):
        sub = eval_data.get(sub_key)
        if not isinstance(sub, Mapping):
            sub = headline.get(sub_key)
        if isinstance(sub, Mapping):
            for pk, raw_val in sub.items():
                if raw_val is None:
                    continue
                if isinstance(raw_val, Mapping):
                    raw_val = raw_val.get("f1", raw_val.get("score", raw_val.get("q", None)))
                    if raw_val is None:
                        continue
                pk_raw = str(pk).strip().lower()
                pk_canon = _TAG_ALIASES.get(pk_raw, pk_raw)
                v01 = _norm_01_score(float(raw_val))
                gap = max(0.0, target_01 - v01)
                if gap <= 0.0:
                    continue
                route = PRIMITIVE_AND_TAXONOMY_ROUTING.get(
                    pk_canon, {"renderers": {}, "micro_v6": {f"primitive_{pk_canon}": 0.8}, "var10": {}}
                )
                did = f"primitive:{pk_canon}"
                entry = {
                    "id": did,
                    "kind": "primitive",
                    "name": pk_canon,
                    "metric_value": round(float(raw_val), 4),
                    "deficit_magnitude": round(gap, 4),
                    "priority_score": round(gap * 1.15, 4),
                    "target_renderers": dict(route["renderers"]),
                    "target_micro_v6": dict(route["micro_v6"]),
                    "target_var10": dict(route["var10"]),
                }
                prev = primitive_by_id.get(did)
                if prev is None or float(entry["priority_score"]) > float(prev["priority_score"]):
                    primitive_by_id[did] = entry
    deficits.extend(primitive_by_id.values())

    # 5. Optional user-bug tag JSON
    parsed_bugs = _parse_user_bugs(user_bugs)
    if parsed_bugs:
        max_cnt = max(cnt for _, cnt, _ in parsed_bugs)
        for raw_tag, cnt, sev in parsed_bugs:
            canon_tag = _TAG_ALIASES.get(raw_tag, raw_tag)
            norm_cnt = cnt / max(1.0, max_cnt)
            mag = min(1.0, 0.5 * sev + 0.5 * norm_cnt)
            route = PRIMITIVE_AND_TAXONOMY_ROUTING.get(
                canon_tag,
                {"renderers": {}, "micro_v6": {f"user_bug_{canon_tag}": 0.8}, "var10": {}},
            )
            deficits.append({
                "id": f"user_bug:{canon_tag}",
                "kind": "user_bug",
                "name": canon_tag,
                "metric_value": round(cnt, 4),
                "severity": round(sev, 4),
                "deficit_magnitude": round(mag, 4),
                "priority_score": round(mag * 1.20, 4),
                "target_renderers": dict(route["renderers"]),
                "target_micro_v6": dict(route["micro_v6"]),
                "target_var10": dict(route["var10"]),
            })

    # Sort descending by priority_score, then id for determinism
    deficits.sort(key=lambda d: (-float(d["priority_score"]), str(d["id"])))
    prioritized = deficits[: max(1, int(top_k))] if deficits else []

    # Aggregate raw deficit signals into target weight maps
    agg_renderers: Dict[str, float] = {r: 0.0 for r in RENDERER_KEYS}
    agg_micro_v6: Dict[str, float] = defaultdict(float)
    agg_var10: Dict[str, float] = defaultdict(float)

    for d in prioritized:
        w_p = float(d["priority_score"])
        for rk, rv in d.get("target_renderers", {}).items():
            if rk in agg_renderers:
                agg_renderers[rk] += w_p * float(rv)
        for mk, mv in d.get("target_micro_v6", {}).items():
            agg_micro_v6[str(mk)] += w_p * float(mv)
        for vk, vv in d.get("target_var10", {}).items():
            agg_var10[str(vk)] += w_p * float(vv)

    def _normalize_weights(raw_map: Mapping[str, float]) -> Dict[str, float]:
        tot = sum(max(0.0, float(v)) for v in raw_map.values())
        if tot <= 1e-12:
            if not raw_map:
                return {}
            u = 1.0 / float(len(raw_map))
            return {k: round(u, 6) for k in raw_map}
        return {k: round(max(0.0, float(v)) / tot, 6) for k, v in raw_map.items()}

    renderer_weights = _normalize_weights(agg_renderers)
    printed_raw = {k: agg_renderers[k] for k in PRINTED_RENDERER_KEYS}
    printed_renderer_weights = _normalize_weights(printed_raw)

    micro_v6_sorted = dict(sorted(agg_micro_v6.items(), key=lambda kv: (-kv[1], kv[0])))
    var10_sorted = dict(sorted(agg_var10.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "schema_version": SCHEMA_VERSION,
        "source_eval": {
            "system_name": eval_data.get("system_name", "unknown"),
            "benchmark_version": eval_data.get("benchmark_version", "unknown"),
            "split": eval_data.get("split", "unknown"),
            "ns_score": headline.get("ns_score"),
            "worst_stratum_q": headline.get("worst_stratum_q"),
        },
        "target_score": float(target_score),
        "deficit_count": len(prioritized),
        "prioritized_deficits": prioritized,
        "renderer_signals": {k: round(v, 6) for k, v in agg_renderers.items()},
        "renderer_weights": renderer_weights,
        "printed_renderer_weights": printed_renderer_weights,
        "hw_sim_prob": renderer_weights.get("hw_sim", 0.45),
        "micro_v6_weights": _normalize_weights(micro_v6_sorted),
        "micro_v6_signals": {k: round(v, 6) for k, v in micro_v6_sorted.items()},
        "var10_weights": _normalize_weights(var10_sorted),
        "var10_signals": {k: round(v, 6) for k, v in var10_sorted.items()},
    }


def load_and_build_deficits(
    eval_path: Union[str, Path],
    user_bugs_path: Optional[Union[str, Path]] = None,
    *,
    target_score: float = 95.0,
    top_k: int = 16,
) -> Dict[str, Any]:
    eval_data = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    user_bugs = None
    if user_bugs_path:
        bp = Path(user_bugs_path)
        if bp.is_file():
            user_bugs = json.loads(bp.read_text(encoding="utf-8"))
    return build_deficits_from_northstar(
        eval_data,
        user_bugs=user_bugs,
        target_score=target_score,
        top_k=top_k,
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="G10 NorthStar-to-Deficits Planner: converts OMR-NorthStar v0.3 eval JSON into deficits.json."
    )
    ap.add_argument("--eval", required=True, help="Path to OMR-NorthStar v0.3 evaluation JSON.")
    ap.add_argument("--user-bugs", default="", help="Optional path to user-bug tags JSON.")
    ap.add_argument("--out", required=True, help="Output path for prioritized deficits.json.")
    ap.add_argument("--target-score", type=float, default=95.0, help="Target score (0-100 scale, default 95.0).")
    ap.add_argument("--top-k", type=int, default=16, help="Max prioritized deficits to emit (default 16).")
    args = ap.parse_args(argv)

    result = load_and_build_deficits(
        args.eval,
        user_bugs_path=args.user_bugs or None,
        target_score=args.target_score,
        top_k=args.top_k,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
