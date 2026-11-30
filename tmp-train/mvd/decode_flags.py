"""Per-page decode-honesty flags (truncation / missing EOS / rest-bar hallucination).

Pure functions, no torch: unit-testable on CPU with synthetic outputs.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

REST_BAR = "bar-rest"
# Output with fewer than this fraction of the expected-structure token count
# is treated as truncated even if an EOS was emitted (premature stop).
SHORT_FRAC_DEFAULT = 0.5


def decode_flags(
    *,
    hit_eos: bool,
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
    short_frac: float = SHORT_FRAC_DEFAULT,
) -> Dict[str, Any]:
    """Return explicit flags for one decoded page.

    * ``no_eos``: generation stopped without EOS (i.e. hit ``max_len``).
    * ``short_output``: emitted < ``short_frac`` x expected tokens (needs ref).
    * ``truncated``: ``no_eos or short_output``.
    * ``rest_bar_hyp`` / ``rest_bar_excess``: ``bar-rest`` count and excess over
      the reference (the whole count when no reference is given).
    """
    no_eos = not bool(hit_eos)
    n_hyp = len(hyp_toks)
    n_ref = len(ref_toks) if ref_toks is not None else None
    short_output = bool(n_ref and n_ref > 0 and n_hyp < short_frac * n_ref)
    rest_hyp = sum(1 for t in hyp_toks if t == REST_BAR)
    rest_ref = sum(1 for t in ref_toks if t == REST_BAR) if ref_toks is not None else 0
    return {
        "no_eos": no_eos,
        "short_output": short_output,
        "truncated": bool(no_eos or short_output),
        "token_ratio": round(n_hyp / n_ref, 4) if n_ref else None,
        "rest_bar_hyp": rest_hyp,
        "rest_bar_excess": max(0, rest_hyp - rest_ref),
    }


def summarize_flags(rows: Sequence[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    """Aggregate per-page flags (``<prefix>truncated`` etc.) for a domain slice."""
    return {
        "truncated_count": sum(1 for r in rows if r.get(prefix + "truncated")),
        "no_eos_count": sum(1 for r in rows if r.get(prefix + "no_eos")),
        "short_output_count": sum(1 for r in rows if r.get(prefix + "short_output")),
        "rest_bar_excess_total": sum(int(r.get(prefix + "rest_bar_excess", 0) or 0) for r in rows),
    }
