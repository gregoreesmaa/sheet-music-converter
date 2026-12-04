#!/usr/bin/env python3
"""Unified 10x Font Zoo Registry & Stratified Commercial-Clean Font Sampler.

Loads all `registry.json` files from a root directory (default `D:\\tmp\\fonts_10x`),
enforces a strict 100% commercial-clean license allowlist, categorizes music & text
fonts into standard vs distinctive/morphed/multilingual tiers, and provides:
  - `FontZoo`: registry loader with graceful built-in MuseScore fallback
  - `sample_font_pair(seed, genre="general", script="latin", distinctive_prob=0.60)`:
      deterministic stratified sampler (~40% standard + ~60% distinctive/morphed,
      script-aware multilingual fallback for 0 tofu, anti-dominance family cap)
  - `register_fonts_for_musescore(font_zoo, out_dir)`:
      pluggable user-level MuseScore/Windows font staging helper
  - CLI `--summary`: prints exact counts by category, tier, and license

Usage:
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/font_zoo.py --summary
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/font_zoo.py --font-zoo-dir D:\\tmp\\fonts_10x --summary
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

DEFAULT_FONT_ZOO_DIR = pathlib.Path(r"D:\tmp\fonts_10x")
DEFAULT_DISTINCTIVE_PROB = 0.60
DEFAULT_MAX_FAMILY_SHARE = 0.18

# Strict 100% commercial-clean license allowlist (ZERO GPL/AGPL/LGPL/NC/ND/unknown)
COMMERCIAL_CLEAN_LICENSES: FrozenSet[str] = frozenset(
    {
        "SIL-OFL-1.1",
        "MIT",
        "Apache-2.0",
        "CC0-1.0",
        "PDM-1.0",
        "Public-Domain",
    }
)

_LICENSE_ALIASES: Dict[str, str] = {
    "sil-ofl-1.1": "SIL-OFL-1.1",
    "sil ofl 1.1": "SIL-OFL-1.1",
    "sil ofl-1.1": "SIL-OFL-1.1",
    "ofl-1.1": "SIL-OFL-1.1",
    "ofl 1.1": "SIL-OFL-1.1",
    "sil open font license 1.1": "SIL-OFL-1.1",
    "mit": "MIT",
    "mit license": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "cc0-1.0": "CC0-1.0",
    "cc0 1.0": "CC0-1.0",
    "cc0": "CC0-1.0",
    "cc-zero": "CC0-1.0",
    "pdm-1.0": "PDM-1.0",
    "pdm 1.0": "PDM-1.0",
    "pdm": "PDM-1.0",
    "public-domain": "Public-Domain",
    "public domain": "Public-Domain",
    "unlicense": "Public-Domain",
}

_DISALLOWED_LICENSE_RE = re.compile(
    r"(?:gpl|agpl|lgpl|non[-_ ]?commercial|cc[-_ ]?by[-_ ]?nc|\bnc\b|\bnd\b|"
    r"proprietary|all\s+rights\s+reserved|unknown|restricted|custom)",
    re.IGNORECASE,
)

MUSIC_CATEGORIES: Tuple[str, ...] = (
    "music_standard",
    "music_distinctive",
    "music_morphed",
    "lilypond",
)
TEXT_CATEGORIES: Tuple[str, ...] = (
    "text_standard",
    "text_distinctive",
    "text_multilingual",
)
ALL_CATEGORIES: Tuple[str, ...] = MUSIC_CATEGORIES + TEXT_CATEGORIES

_CATEGORY_ALIASES: Dict[str, str] = {
    "music_standard": "music_standard",
    "standard_music": "music_standard",
    "music_smufl_standard": "music_standard",
    "smufl_standard": "music_standard",
    "music_distinctive": "music_distinctive",
    "distinctive_music": "music_distinctive",
    "music_smufl_distinctive": "music_distinctive",
    "smufl_distinctive": "music_distinctive",
    "music_varied": "music_distinctive",
    "music_morphed": "music_morphed",
    "morphed_music": "music_morphed",
    "music_smufl_morphed": "music_morphed",
    "smufl_morphed": "music_morphed",
    "morphed": "music_morphed",
    "lilypond": "lilypond",
    "music_lilypond": "lilypond",
    "lilypond_music": "lilypond",
    "text_standard": "text_standard",
    "standard_text": "text_standard",
    "text_classical": "text_standard",
    "text_distinctive": "text_distinctive",
    "distinctive_text": "text_distinctive",
    "text_varied": "text_distinctive",
    "text_display": "text_distinctive",
    "text_handwritten": "text_distinctive",
    "text_multilingual": "text_multilingual",
    "multilingual_text": "text_multilingual",
    "multilingual": "text_multilingual",
    "text_nonlatin": "text_multilingual",
}

_SCRIPT_ALIASES: Dict[str, str] = {
    "latin": "latin",
    "latin-ext": "latin",
    "latin_ext": "latin",
    "en": "latin",
    "de": "latin",
    "fr": "latin",
    "it": "latin",
    "es": "latin",
    "cyrillic": "cyrillic",
    "cyrillic-ext": "cyrillic",
    "cyrillic_ext": "cyrillic",
    "ru": "cyrillic",
    "uk": "cyrillic",
    "bg": "cyrillic",
    "sr": "cyrillic",
    "greek": "greek",
    "greek-ext": "greek",
    "greek_ext": "greek",
    "el": "greek",
    "gr": "greek",
    "cjk": "cjk",
    "cjk_jp": "cjk",
    "cjk-jp": "cjk",
    "cjk_kr": "cjk",
    "cjk-kr": "cjk",
    "cjk_zh": "cjk",
    "cjk-zh": "cjk",
    "ja": "cjk",
    "jp": "cjk",
    "zh": "cjk",
    "sc": "cjk",
    "tc": "cjk",
    "ko": "cjk",
    "kr": "cjk",
    "japanese": "cjk",
    "chinese": "cjk",
    "korean": "cjk",
    "hebrew": "hebrew",
    "he": "hebrew",
    "iw": "hebrew",
    "arabic": "arabic",
    "ar": "arabic",
    "fa": "arabic",
}

# Renderer compatibility sets for built-in engraver fonts
VEROVIO_COMPATIBLE_MUSIC_FONTS: FrozenSet[str] = frozenset(
    {"Leipzig", "Bravura", "Petaluma", "Gootville", "Leland"}
)
OSMD_COMPATIBLE_MUSIC_FONTS: FrozenSet[str] = frozenset(
    {"Bravura", "Gonville", "Petaluma"}
)


def normalize_license(raw_license: Optional[str]) -> Optional[str]:
    """Normalize a license string to our canonical SPDX identifier, or return None if rejected."""
    if not raw_license or not isinstance(raw_license, str):
        return None
    cleaned = re.sub(r"\s+", " ", raw_license.strip())
    if not cleaned:
        return None
    if _DISALLOWED_LICENSE_RE.search(cleaned):
        return None
    if cleaned in COMMERCIAL_CLEAN_LICENSES:
        return cleaned
    mapped = _LICENSE_ALIASES.get(cleaned.lower())
    if mapped and mapped in COMMERCIAL_CLEAN_LICENSES:
        return mapped
    # Support dual commercial-clean licenses like "Public-Domain/MIT" (ONLY if every part is allowlisted)
    if "/" in cleaned:
        parts = [p.strip() for p in cleaned.split("/") if p.strip()]
        if parts:
            norm_parts = [
                p if p in COMMERCIAL_CLEAN_LICENSES else _LICENSE_ALIASES.get(p.lower())
                for p in parts
            ]
            if all(np in COMMERCIAL_CLEAN_LICENSES for np in norm_parts):
                return norm_parts[0]
    return None


def is_commercial_clean_license(raw_license: Optional[str]) -> bool:
    """Return True iff `raw_license` is strictly in the commercial-clean allowlist."""
    return normalize_license(raw_license) is not None


def normalize_script(script: Optional[str]) -> str:
    """Normalize script/language tags to one of: latin, cyrillic, greek, cjk, hebrew, arabic."""
    s = (script or "latin").strip().lower()
    return _SCRIPT_ALIASES.get(s, s or "latin")


def normalize_category(raw_category: Optional[str], fallback_hint: str = "") -> Optional[str]:
    """Normalize a category/tier string (with optional folder hint) into one of `ALL_CATEGORIES`."""
    for candidate in (raw_category, fallback_hint):
        if not candidate:
            continue
        key = re.sub(r"[\s\-]+", "_", str(candidate).strip().lower())
        if key in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[key]
        # Substring fallback for nested folder names like `music_smufl_distinctive_v2`
        for alias, canon in _CATEGORY_ALIASES.items():
            if alias in key:
                return canon
    return None


def _normalize_family_group(name: str, explicit_family: Optional[str] = None) -> str:
    """Derive a canonical family key for anti-dominance capping."""
    base = (explicit_family or name or "").strip().lower()
    # Strip procedural morph suffixes (e.g. `_morph_03`, `-v2`, ` bold`, ` italic`, ` regular`)
    base = re.sub(r"[\s_\-]*(?:morph\d*|v\d+|regular|bold|italic|light|medium|semibold|black|thin|condensed|expanded)$", "", base)
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base or "unknown"


def _infer_scripts(entry: Dict[str, Any], name: str, category: str) -> Tuple[str, ...]:
    """Extract normalized script list from a registry entry."""
    raw = entry.get("scripts") or entry.get("supported_scripts") or entry.get("script")
    scripts: List[str] = []
    if isinstance(raw, str):
        for tok in re.split(r"[,;/\s]+", raw):
            if tok:
                scripts.append(normalize_script(tok))
    elif isinstance(raw, (list, tuple, set)):
        for tok in raw:
            if tok:
                scripts.append(normalize_script(str(tok)))

    if not scripts:
        low = f"{name} {' '.join(str(t) for t in (entry.get('tags') or []))}".lower()
        for kw, sc in (
            ("cyrillic", "cyrillic"),
            ("greek", "greek"),
            ("gfs", "greek"),
            ("cjk", "cjk"),
            ("japanese", "cjk"),
            ("chinese", "cjk"),
            ("korean", "cjk"),
            ("hebrew", "hebrew"),
            ("frank ruhl", "hebrew"),
            ("arabic", "arabic"),
            ("naskh", "arabic"),
            ("amiri", "arabic"),
        ):
            if kw in low and sc not in scripts:
                scripts.append(sc)
        if "latin" not in scripts:
            scripts.append("latin")

    # Deduplicate preserving order
    seen: set[str] = set()
    out: List[str] = []
    for s in scripts:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _infer_genres(entry: Dict[str, Any], name: str) -> Tuple[str, ...]:
    raw = entry.get("genres") or entry.get("genre") or entry.get("styles") or entry.get("tags")
    genres: List[str] = []
    if isinstance(raw, str):
        genres.extend(t.strip().lower() for t in re.split(r"[,;/\s]+", raw) if t.strip())
    elif isinstance(raw, (list, tuple, set)):
        genres.extend(str(t).strip().lower() for t in raw if str(t).strip())

    low = name.lower()
    if any(k in low for k in ("jazz", "petaluma", "broadway", "swing", "ash")):
        if "jazz" not in genres:
            genres.append("jazz")
    if any(k in low for k in ("fraktur", "garamond", "baroque", "early", "beethoven", "haydn", "ross")):
        if "classical" not in genres:
            genres.append("classical")
    if not genres:
        genres.append("general")
    return tuple(dict.fromkeys(genres))


@dataclasses.dataclass(frozen=True)
class FontEntry:
    """Single commercial-clean font record inside `FontZoo`."""

    name: str
    category: str
    license: str
    file: Optional[str] = None
    family_group: str = ""
    scripts: Tuple[str, ...] = ("latin",)
    genres: Tuple[str, ...] = ("general",)
    is_builtin: bool = False
    source_registry: Optional[str] = None
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.family_group:
            object.__setattr__(self, "family_group", _normalize_family_group(self.name))

    @property
    def is_music(self) -> bool:
        return self.category in MUSIC_CATEGORIES

    @property
    def is_text(self) -> bool:
        return self.category in TEXT_CATEGORIES


# ---------------------------------------------------------------------------
# Built-in Commercial-Clean MuseScore / SIL-OFL Fallback Fonts
# ---------------------------------------------------------------------------

def _make_builtin_fonts() -> List[FontEntry]:
    """Built-in commercial-clean fallback fonts (SIL-OFL-1.1) so CI/offline runs never fail."""
    specs: List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...]]] = [
        # Music standard (6 distinct families -> max share ~16.7% <= 20%)
        ("Leland", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        ("Bravura", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        ("Leipzig", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        ("Finale Maestro", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        ("Gootville", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        ("Sebastian", "music_standard", "SIL-OFL-1.1", ("latin",), ("general", "classical")),
        # Music distinctive (6 distinct families -> max share ~16.7% <= 20%)
        ("Petaluma", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("MuseJazz", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Finale Broadway", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Finale Jazz", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Finale Ash", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "handwritten", "general")),
        ("Beethoven", "music_distinctive", "SIL-OFL-1.1", ("latin",), ("classical", "general")),
        # Text standard (6 distinct families)
        ("Edwin", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general", "classical")),
        ("Libertinus Serif", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general", "classical")),
        ("Carlito", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general",)),
        ("Noto Serif", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general", "classical")),
        ("EB Garamond", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general", "classical")),
        ("Source Serif 4", "text_standard", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general", "classical")),
        # Text distinctive (6 distinct families)
        ("MuseJazz Text", "text_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Petaluma Script", "text_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Finale Broadway Text", "text_distinctive", "SIL-OFL-1.1", ("latin",), ("jazz", "general")),
        ("Cinzel", "text_distinctive", "SIL-OFL-1.1", ("latin",), ("classical", "general")),
        ("UnifrakturMaguntia", "text_distinctive", "SIL-OFL-1.1", ("latin",), ("classical", "early", "general")),
        ("Caveat", "text_distinctive", "SIL-OFL-1.1", ("latin", "cyrillic"), ("handwritten", "general")),
        # Text multilingual (explicit non-Latin script coverage -> 0 tofu)
        ("Noto Serif", "text_multilingual", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general",)),
        ("Noto Sans", "text_multilingual", "SIL-OFL-1.1", ("latin", "cyrillic", "greek"), ("general",)),
        ("PT Serif", "text_multilingual", "SIL-OFL-1.1", ("latin", "cyrillic"), ("general",)),
        ("GFS Didot", "text_multilingual", "SIL-OFL-1.1", ("latin", "greek"), ("classical", "general")),
        ("Noto Serif CJK JP", "text_multilingual", "SIL-OFL-1.1", ("cjk", "latin"), ("general",)),
        ("Noto Sans CJK SC", "text_multilingual", "SIL-OFL-1.1", ("cjk", "latin"), ("general",)),
        ("Noto Serif Hebrew", "text_multilingual", "SIL-OFL-1.1", ("hebrew", "latin"), ("general",)),
        ("Frank Ruhl Libre", "text_multilingual", "SIL-OFL-1.1", ("hebrew", "latin"), ("general",)),
        ("Noto Naskh Arabic", "text_multilingual", "SIL-OFL-1.1", ("arabic", "latin"), ("general",)),
        ("Amiri", "text_multilingual", "SIL-OFL-1.1", ("arabic", "latin"), ("general",)),
    ]
    return [
        FontEntry(
            name=name,
            category=cat,
            license=lic,
            file=None,
            family_group=_normalize_family_group(name),
            scripts=scripts,
            genres=genres,
            is_builtin=True,
            source_registry="builtin_fallback",
        )
        for name, cat, lic, scripts, genres in specs
    ]


BUILTIN_FALLBACK_FONTS: Tuple[FontEntry, ...] = tuple(_make_builtin_fonts())


def _extract_raw_entries(payload: Any, fallback_hint: str) -> List[Tuple[Dict[str, Any], str]]:
    """Extract `(entry_dict, category_hint)` pairs from flexible `registry.json` schemas."""
    out: List[Tuple[Dict[str, Any], str]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                out.append((item, fallback_hint))
    elif isinstance(payload, dict):
        # Case 1: {"fonts": [...]} / {"entries": [...]} / {"items": [...]}
        list_key_found = False
        for k in ("fonts", "entries", "items", "records"):
            if isinstance(payload.get(k), list):
                list_key_found = True
                hint = str(payload.get("category") or payload.get("tier") or fallback_hint)
                for item in payload[k]:
                    if isinstance(item, dict):
                        out.append((item, hint))
        if list_key_found:
            return out
        # Case 2: {"music_distinctive": [...], "text_distinctive": [...]}
        cat_map_found = False
        for k, v in payload.items():
            if isinstance(v, list) and normalize_category(k):
                cat_map_found = True
                for item in v:
                    if isinstance(item, dict):
                        out.append((item, k))
        if cat_map_found:
            return out
        # Case 3: Single font entry dict
        if any(k in payload for k in ("name", "family", "font_name", "file", "path")):
            out.append((payload, fallback_hint))
    return out


def _capped_weights(
    raw_weights: Sequence[float],
    max_share: float = DEFAULT_MAX_FAMILY_SHARE,
) -> List[float]:
    """Normalize `raw_weights` to sum to 1.0 with every entry capped at `max_share` (when feasible)."""
    n = len(raw_weights)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    eff_cap = max(float(max_share), 1.0 / float(n) + 1e-12)
    w = [max(1e-9, float(x)) for x in raw_weights]
    total = sum(w)
    w = [x / total for x in w]

    # Iterative water-filling clamp
    for _ in range(n + 2):
        over = [i for i, val in enumerate(w) if val > eff_cap + 1e-12]
        if not over:
            break
        excess = sum(w[i] - eff_cap for i in over)
        for i in over:
            w[i] = eff_cap
        under = [i for i in range(n) if i not in over and w[i] < eff_cap - 1e-12]
        if not under or excess <= 1e-12:
            break
        under_sum = sum(w[i] for i in under)
        if under_sum <= 0:
            add = excess / len(under)
            for i in under:
                w[i] += add
        else:
            for i in under:
                w[i] += excess * (w[i] / under_sum)

    s = sum(w)
    return [x / s for x in w]


def _choose_anti_dominance(
    entries: Sequence[FontEntry],
    rng: random.Random,
    genre: str = "general",
    max_family_share: float = DEFAULT_MAX_FAMILY_SHARE,
) -> FontEntry:
    """Choose a single `FontEntry` with family-grouped anti-dominance weighting."""
    if not entries:
        raise ValueError("Cannot sample from an empty font pool")
    if len(entries) == 1:
        return entries[0]

    # Group by family_group so multi-weight/multi-morph families never dominate
    by_family: Dict[str, List[FontEntry]] = collections.OrderedDict()
    for e in entries:
        by_family.setdefault(e.family_group, []).append(e)

    families = list(by_family.keys())
    genre_low = (genre or "general").strip().lower()
    raw_fam_weights: List[float] = []
    for fam in families:
        members = by_family[fam]
        # Gentle genre affinity boost (still strictly subject to `max_family_share` cap)
        if genre_low != "general" and any(genre_low in m.genres for m in members):
            raw_fam_weights.append(1.6)
        else:
            raw_fam_weights.append(1.0)

    probs = _capped_weights(raw_fam_weights, max_share=max_family_share)
    u = rng.random()
    acc = 0.0
    chosen_fam = families[-1]
    for fam, p in zip(families, probs):
        acc += p
        if u <= acc:
            chosen_fam = fam
            break

    members = by_family[chosen_fam]
    return members[rng.randrange(len(members))]


class FontZoo:
    """Unified commercial-clean 10x Font Zoo registry & stratified sampler."""

    def __init__(
        self,
        root_dir: Optional[pathlib.Path | str] = DEFAULT_FONT_ZOO_DIR,
        use_builtin_fallback: bool = True,
        max_family_share: float = DEFAULT_MAX_FAMILY_SHARE,
    ) -> None:
        self.root_dir: Optional[pathlib.Path] = pathlib.Path(root_dir) if root_dir is not None else None
        self.use_builtin_fallback = bool(use_builtin_fallback)
        self.max_family_share = float(max_family_share)
        self.by_category: Dict[str, List[FontEntry]] = {c: [] for c in ALL_CATEGORIES}
        self.rejected: List[Dict[str, Any]] = []
        self.loaded_registries: List[str] = []
        self.used_builtin_fallback: bool = False
        self._load()

    def _load(self) -> None:
        loaded_any_external = False
        if self.root_dir is not None and self.root_dir.is_dir():
            reg_paths = sorted(self.root_dir.rglob("registry.json"))
            for rp in reg_paths:
                self._load_registry_file(rp)
                loaded_any_external = True

        # Graceful fallback per missing core category (or full fallback if root_dir missing/empty)
        if self.use_builtin_fallback:
            for cat in ("music_standard", "music_distinctive", "text_standard", "text_distinctive", "text_multilingual"):
                if not self.by_category[cat]:
                    for bf in BUILTIN_FALLBACK_FONTS:
                        if bf.category == cat:
                            self.by_category[cat].append(bf)
                    self.used_builtin_fallback = True
            if not loaded_any_external:
                self.used_builtin_fallback = True

    def _load_registry_file(self, reg_path: pathlib.Path) -> None:
        try:
            payload = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.rejected.append(
                {
                    "name": reg_path.name,
                    "registry": str(reg_path),
                    "reason": f"json_parse_error:{exc}",
                }
            )
            return

        self.loaded_registries.append(str(reg_path))
        folder_hint = reg_path.parent.name
        raw_pairs = _extract_raw_entries(payload, fallback_hint=folder_hint)

        for raw, hint in raw_pairs:
            name = (
                raw.get("name")
                or raw.get("font_name")
                or raw.get("display_name")
                or raw.get("family")
                or raw.get("id")
            )
            file_raw = (
                raw.get("file")
                or raw.get("path")
                or raw.get("font_file")
                or raw.get("otf_path")
                or raw.get("ttf_path")
                or raw.get("woff2_path")
            )
            if not name and file_raw:
                name = pathlib.Path(str(file_raw)).stem
            name_str = str(name or "").strip()
            if not name_str:
                self.rejected.append(
                    {"name": "<unnamed>", "registry": str(reg_path), "reason": "missing_name"}
                )
                continue

            raw_lic = (
                raw.get("license")
                or raw.get("spdx")
                or raw.get("license_spdx")
                or raw.get("license_id")
            )
            norm_lic = normalize_license(str(raw_lic) if raw_lic is not None else None)
            if norm_lic is None:
                self.rejected.append(
                    {
                        "name": name_str,
                        "license": raw_lic,
                        "registry": str(reg_path),
                        "reason": f"disallowed_license:{raw_lic}",
                    }
                )
                continue

            raw_cat = raw.get("category") or raw.get("tier") or raw.get("kind") or raw.get("bucket")
            cat = normalize_category(str(raw_cat) if raw_cat else None, fallback_hint=hint)
            if cat is None:
                self.rejected.append(
                    {
                        "name": name_str,
                        "license": norm_lic,
                        "registry": str(reg_path),
                        "reason": f"unknown_category:{raw_cat or hint}",
                    }
                )
                continue

            resolved_file: Optional[str] = None
            if file_raw:
                fp = pathlib.Path(str(file_raw))
                if not fp.is_absolute():
                    fp = (reg_path.parent / fp).resolve()
                resolved_file = str(fp)

            fam_group = _normalize_family_group(
                name_str,
                explicit_family=raw.get("family_group") or raw.get("base_family") or raw.get("source_font"),
            )
            scripts = _infer_scripts(raw, name_str, cat)
            genres = _infer_genres(raw, name_str)

            entry = FontEntry(
                name=name_str,
                category=cat,
                license=norm_lic,
                file=resolved_file,
                family_group=fam_group,
                scripts=scripts,
                genres=genres,
                is_builtin=False,
                source_registry=str(reg_path),
                metadata={k: v for k, v in raw.items() if k not in {"name", "license", "category", "file"}},
            )
            self.by_category[cat].append(entry)

    @property
    def all_fonts(self) -> List[FontEntry]:
        out: List[FontEntry] = []
        for cat in ALL_CATEGORIES:
            out.extend(self.by_category[cat])
        return out

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)

    def _music_pool(self, distinctive: bool, renderer: Optional[str] = None) -> List[FontEntry]:
        if distinctive:
            pool = list(self.by_category["music_distinctive"]) + list(self.by_category["music_morphed"])
            if not pool:
                pool = list(self.by_category["music_standard"])
        else:
            pool = list(self.by_category["music_standard"])
            if not pool:
                pool = list(self.by_category["music_distinctive"])

        if renderer:
            r_low = renderer.strip().lower()
            if r_low == "verovio":
                compat = [e for e in pool if e.name in VEROVIO_COMPATIBLE_MUSIC_FONTS]
                if compat:
                    return compat
                # Fall back across all music categories for Verovio compatibility
                all_compat = [e for e in self.all_fonts if e.is_music and e.name in VEROVIO_COMPATIBLE_MUSIC_FONTS]
                if all_compat:
                    return all_compat
            elif r_low == "osmd":
                compat = [e for e in pool if e.name in OSMD_COMPATIBLE_MUSIC_FONTS]
                if compat:
                    return compat
                all_compat = [e for e in self.all_fonts if e.is_music and e.name in OSMD_COMPATIBLE_MUSIC_FONTS]
                if all_compat:
                    return all_compat
            elif r_low == "lilypond":
                if self.by_category["lilypond"]:
                    return list(self.by_category["lilypond"])
        return pool

    def _text_pool(self, distinctive: bool, script: str) -> List[FontEntry]:
        norm_sc = normalize_script(script)
        if norm_sc != "latin":
            # Script-aware multilingual selection -> 0 tofu!
            primary_cat = "text_distinctive" if distinctive else "text_standard"
            tier_matches = [e for e in self.by_category[primary_cat] if norm_sc in e.scripts]
            multi_matches = [e for e in self.by_category["text_multilingual"] if norm_sc in e.scripts]
            if distinctive and tier_matches:
                # Combine distinctive + multilingual fonts supporting this script for rich variance
                combined = tier_matches + multi_matches
                return combined
            if multi_matches:
                return multi_matches
            if tier_matches:
                return tier_matches
            # Check any text category supporting `norm_sc`
            any_matches = [e for e in self.all_fonts if e.is_text and norm_sc in e.scripts]
            if any_matches:
                return any_matches
            # Final safety net: built-in multilingual fonts supporting `norm_sc`
            builtin_matches = [e for e in BUILTIN_FALLBACK_FONTS if e.is_text and norm_sc in e.scripts]
            if builtin_matches:
                return builtin_matches

        if distinctive:
            pool = list(self.by_category["text_distinctive"])
            if not pool:
                pool = list(self.by_category["text_standard"])
        else:
            pool = list(self.by_category["text_standard"])
            if not pool:
                pool = list(self.by_category["text_distinctive"])
        return pool

    def sample_font_pair(
        self,
        seed: int | str,
        genre: str = "general",
        script: str = "latin",
        distinctive_prob: float = DEFAULT_DISTINCTIVE_PROB,
        renderer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deterministically sample a `(music_font, text_font)` pair with stratified standard/distinctive mix.

        - With probability `1 - distinctive_prob` (~40%), draws standard music & text fonts.
        - With probability `distinctive_prob` (~60%), draws distinctive or procedurally morphed
          music font and distinctive/varied text font.
        - When `script != "latin"`, guarantees a text font declaring support for `script` (0 tofu).
        - Enforces anti-dominance family capping so no single font family dominates.
        """
        norm_sc = normalize_script(script)
        d_prob = max(0.0, min(1.0, float(distinctive_prob)))
        digest = hashlib.sha256(f"font_zoo_v1|{seed}|{genre}|{norm_sc}|{renderer or ''}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "little"))

        is_distinctive = rng.random() < d_prob
        music_pool = self._music_pool(distinctive=is_distinctive, renderer=renderer)
        text_pool = self._text_pool(distinctive=is_distinctive, script=norm_sc)

        music_entry = _choose_anti_dominance(
            music_pool,
            rng=rng,
            genre=genre,
            max_family_share=self.max_family_share,
        )
        text_entry = _choose_anti_dominance(
            text_pool,
            rng=rng,
            genre=genre,
            max_family_share=self.max_family_share,
        )

        return {
            "music_font": music_entry.name,
            "music_tier": music_entry.category,
            "text_font": text_entry.name,
            "text_tier": text_entry.category,
            "music_file": music_entry.file,
            "text_file": text_entry.file,
            "music_license": music_entry.license,
            "text_license": text_entry.license,
            "script": norm_sc,
            "is_distinctive": is_distinctive,
        }

    def summary(self) -> Dict[str, Any]:
        """Return exact counts by category, tier, license, script coverage, and rejections."""
        by_cat = {cat: len(self.by_category[cat]) for cat in ALL_CATEGORIES}
        by_license: collections.Counter[str] = collections.Counter()
        by_script: collections.Counter[str] = collections.Counter()
        external_count = 0
        builtin_count = 0
        for e in self.all_fonts:
            by_license[e.license] += 1
            for sc in e.scripts:
                by_script[sc] += 1
            if e.is_builtin:
                builtin_count += 1
            else:
                external_count += 1

        return {
            "root_dir": str(self.root_dir) if self.root_dir is not None else None,
            "loaded_registries": list(self.loaded_registries),
            "used_builtin_fallback": self.used_builtin_fallback,
            "total_fonts": len(self.all_fonts),
            "external_fonts": external_count,
            "builtin_fonts": builtin_count,
            "music_total": sum(by_cat[c] for c in MUSIC_CATEGORIES),
            "text_total": sum(by_cat[c] for c in TEXT_CATEGORIES),
            "by_category": by_cat,
            "by_license": dict(sorted(by_license.items())),
            "by_script": dict(sorted(by_script.items())),
            "rejected_count": len(self.rejected),
        }


# Cached default zoo for module-level convenience calls
_DEFAULT_ZOO_CACHE: Dict[Tuple[Optional[str], bool], FontZoo] = {}


def load_font_zoo(
    root_dir: Optional[pathlib.Path | str] = DEFAULT_FONT_ZOO_DIR,
    use_builtin_fallback: bool = True,
    max_family_share: float = DEFAULT_MAX_FAMILY_SHARE,
) -> FontZoo:
    """Load (or return cached) `FontZoo` for `root_dir`."""
    key = (str(root_dir) if root_dir is not None else None, bool(use_builtin_fallback))
    zoo = _DEFAULT_ZOO_CACHE.get(key)
    if zoo is None or abs(zoo.max_family_share - float(max_family_share)) > 1e-9:
        zoo = FontZoo(
            root_dir=root_dir,
            use_builtin_fallback=use_builtin_fallback,
            max_family_share=max_family_share,
        )
        _DEFAULT_ZOO_CACHE[key] = zoo
    return zoo


def sample_font_pair(
    seed: int | str,
    genre: str = "general",
    script: str = "latin",
    distinctive_prob: float = DEFAULT_DISTINCTIVE_PROB,
    zoo: Optional[FontZoo] = None,
    renderer: Optional[str] = None,
) -> Dict[str, Any]:
    """Module-level deterministic stratified font-pair sampler."""
    active_zoo = zoo if zoo is not None else load_font_zoo()
    return active_zoo.sample_font_pair(
        seed=seed,
        genre=genre,
        script=script,
        distinctive_prob=distinctive_prob,
        renderer=renderer,
    )


def register_fonts_for_musescore(
    font_zoo: FontZoo,
    out_dir: pathlib.Path | str,
) -> Dict[str, Any]:
    """Stage commercial-clean font files from `font_zoo` into `out_dir` for user-level MuseScore use.

    Copies any existing local `.otf`/`.ttf`/`.woff2` files into `out_dir/music/` and `out_dir/text/`
    and writes `musescore_fonts_manifest.json`. Built-in fonts (`file=None`) are recorded without
    copying. Safe to run in CI or offline environments without modifying Windows system directories.
    """
    dst_root = pathlib.Path(out_dir)
    music_dir = dst_root / "music"
    text_dir = dst_root / "text"
    music_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    staged_files: List[str] = []
    manifest_entries: List[Dict[str, Any]] = []
    skipped_builtin = 0
    missing_files = 0

    for entry in font_zoo.all_fonts:
        if entry.is_builtin or not entry.file:
            skipped_builtin += 1
            manifest_entries.append(
                {
                    "name": entry.name,
                    "category": entry.category,
                    "license": entry.license,
                    "staged_path": None,
                    "is_builtin": True,
                }
            )
            continue

        src = pathlib.Path(entry.file)
        if not src.is_file():
            missing_files += 1
            continue

        sub_dir = music_dir if entry.is_music else text_dir
        dst = sub_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        staged_files.append(str(dst))
        manifest_entries.append(
            {
                "name": entry.name,
                "category": entry.category,
                "license": entry.license,
                "staged_path": str(dst),
                "is_builtin": False,
            }
        )

    manifest_path = dst_root / "musescore_fonts_manifest.json"
    tmp_mf = manifest_path.with_suffix(".json.tmp")
    tmp_mf.write_text(
        json.dumps(
            {
                "staged_count": len(staged_files),
                "skipped_builtin": skipped_builtin,
                "missing_files": missing_files,
                "fonts": manifest_entries,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_mf, manifest_path)

    return {
        "staged_count": len(staged_files),
        "skipped_builtin": skipped_builtin,
        "missing_files": missing_files,
        "out_dir": str(dst_root),
        "manifest_path": str(manifest_path),
        "staged_files": staged_files,
    }


def _format_summary_text(summary: Dict[str, Any]) -> str:
    lines = [
        f"[FONT-ZOO] root_dir={summary['root_dir']} fallback={summary['used_builtin_fallback']} "
        f"registries={len(summary['loaded_registries'])}",
        f"  total={summary['total_fonts']} (external={summary['external_fonts']}, "
        f"builtin={summary['builtin_fonts']}, rejected={summary['rejected_count']})",
        f"  music_total={summary['music_total']}  text_total={summary['text_total']}",
        "  by_category:",
    ]
    for cat, cnt in summary["by_category"].items():
        lines.append(f"    - {cat}: {cnt}")
    lines.append("  by_license:")
    for lic, cnt in summary["by_license"].items():
        lines.append(f"    - {lic}: {cnt}")
    lines.append("  by_script:")
    for sc, cnt in summary["by_script"].items():
        lines.append(f"    - {sc}: {cnt}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 10x Font Zoo Registry & Stratified Sampler")
    ap.add_argument("--font-zoo-dir", type=pathlib.Path, default=DEFAULT_FONT_ZOO_DIR)
    ap.add_argument("--no-fallback", action="store_true", help="Disable built-in MuseScore fallback fonts")
    ap.add_argument("--summary", action="store_true", help="Print exact counts by category/tier/license")
    ap.add_argument("--json", action="store_true", help="Emit JSON output for --summary")
    ap.add_argument("--stage-musescore-dir", type=pathlib.Path, default=None, help="Optional dir to stage fonts for MuseScore")
    args = ap.parse_args(argv)

    zoo = FontZoo(root_dir=args.font_zoo_dir, use_builtin_fallback=not args.no_fallback)
    if args.stage_musescore_dir is not None:
        stage_res = register_fonts_for_musescore(zoo, args.stage_musescore_dir)
        print(json.dumps(stage_res, indent=2), flush=True)

    if args.summary or args.stage_musescore_dir is None:
        summ = zoo.summary()
        if args.json:
            print(json.dumps(summ, indent=2), flush=True)
        else:
            print(_format_summary_text(summ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
