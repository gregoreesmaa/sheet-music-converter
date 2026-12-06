"""VARIANCE.md v5 (10D Variance Hypercube) Auditor & Deficit Auto-Planner.

Pure-Python, zero-external-dep module imported by `audit_hw_variance.py` when
`--v5-10d` or `--emit-deficits <path.json>` is enabled.

Designed for `< 5s` runtime on 44k+ rows:
  - 10 Orthogonal Dimensions (`D1..D10`) with deterministic backfill (`var10`)
    for legacy v4 rows.
  - 2-Way Pairwise Covering Array (`t=2`, C(10,2)=45 pairs) filtered by an
    explicit Incompatibility Mask (`[P0]` `>= 15` pages & `>= 5` works per
    valid cell on `>= 10k`-row manifests).
  - 12 Critical `t=3` Risk Slices (Jazz/Big Band + all 5 Non-Jazz blind-spot
    families).
  - v5 Jazz & Non-Jazz notation primitives & hygiene guards (`xstaff-1..16`,
    `mid_piece_pickup`, `jazz_curved_tup`, `tacet_squiggle`,
    `harm_leaked_into_dir <= 0.1%`, `nh_slash_pitched_leak == 0`,
    `drumkit_2voice`, `two_piano_4staff`, `25+`st, `clef-C-3/C-4`, `melisma`,
    `nav_volta`, `ornaments`, etc.).
  - Prioritized `--emit-deficits` JSON auto-planner.
"""

from __future__ import annotations

import itertools
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# 1. 10 Orthogonal Dimensions (D1..D10)
# ---------------------------------------------------------------------------

DIMENSIONS_10D: Dict[str, Tuple[str, ...]] = {
    "D1_genre": (
        "classical",
        "romantic_art_song",
        "jazz_bigband",
        "pop_rock_folk_hymnal",
        "contemporary_20c21c",
    ),
    "D2_era": (
        "<=18c",
        "19c",
        "early_20c_1900_1959",
        "contemporary_1960_2026",
        "unknown",
    ),
    "D3_tier_staves": (
        "T1_1st",
        "T3_2st",
        "T4_4st",
        "T5_3_5_7st",
        "T6_8_24st",
        "T7_25plus_st",
    ),
    "D4_engraver_style": (
        "musescore",
        "verovio_osmd",
        "lilypond",
        "pre_engraved_plate",
        "hw_sim",
        "real_hw",
    ),
    "D5_idiom": (
        "standard_poly",
        "jazz_slash_mrep",
        "tab_guitar",
        "percussion_drumkit",
        "choral_vocal",
        "keyboard_organ_harp",
        "cutaway_part_multirest",
    ),
    "D6_font_script": (
        "std_engraving",
        "jazz_copyist_font",
        "vintage_baroque_font",
        "latin_ext_diacritics",
        "nonlatin_unicode",
        "hw_script",
    ),
    "D7_scale_dpi": (
        "dpi_115_145",
        "dpi_150_185",
        "dpi_190_240",
        "dpi_250_300",
    ),
    "D8_media_binding": (
        "flat_clean_sheet",
        "aged_archival_paper",
        "spiral_3ring",
        "book_gutter_spread",
        "tablet_stylus_eink",
    ),
    "D9_capture_geom": (
        "clean_portrait",
        "clean_landscape",
        "photo_portrait",
        "photo_landscape",
        "xerox_scan",
    ),
    "D10_l3_control": (
        "l3_instrumental_pure",
        "l3_harm_chords",
        "l3_lyrics_vocal",
        "l3_dir_tempo_reh_fb",
        "neg_control",
    ),
}

DIM_NAMES: Tuple[str, ...] = tuple(DIMENSIONS_10D.keys())

# ---------------------------------------------------------------------------
# 2. Explicit Incompatibility Mask for t=2 Covering Array
# ---------------------------------------------------------------------------

def is_incompatible_pair(d1: str, v1: str, d2: str, v2: str) -> bool:
    """Return True iff (d1=v1, d2=v2) is structurally/historically impossible or excluded."""
    # Canonicalize order
    pair = {(d1, v1), (d2, v2)}

    # Era=unknown is capped (<=5%), never a required coverage target
    if (d1 == "D2_era" and v1 == "unknown") or (d2 == "D2_era" and v2 == "unknown"):
        return True

    # neg_control has no musical genre/staves/idiom/L3 content
    if ("D10_l3_control", "neg_control") in pair:
        other_d = d2 if d1 == "D10_l3_control" else d1
        if other_d in ("D1_genre", "D2_era", "D3_tier_staves", "D5_idiom", "D6_font_script"):
            return True

    # Low DPI (<150) banned on >4 staves (VARIANCE.md §4.1)
    if ("D7_scale_dpi", "dpi_115_145") in pair:
        other_d, other_v = (d2, v2) if d1 == "D7_scale_dpi" else (d1, v1)
        if other_d == "D3_tier_staves" and other_v in ("T5_3_5_7st", "T6_8_24st", "T7_25plus_st"):
            return True

    # HW vs printed engraving font mismatch
    hw_eng = {("D4_engraver_style", "hw_sim"), ("D4_engraver_style", "real_hw")}
    pr_eng = {
        ("D4_engraver_style", "musescore"),
        ("D4_engraver_style", "verovio_osmd"),
        ("D4_engraver_style", "lilypond"),
        ("D4_engraver_style", "pre_engraved_plate"),
    }
    if pair & hw_eng:
        if pair & {
            ("D6_font_script", "std_engraving"),
            ("D6_font_script", "vintage_baroque_font"),
            ("D6_font_script", "jazz_copyist_font"),
        }:
            return True
    if pair & pr_eng and ("D6_font_script", "hw_script") in pair:
        return True

    # Historical anachronisms
    if ("D2_era", "<=18c") in pair:
        if pair & {
            ("D1_genre", "jazz_bigband"),
            ("D1_genre", "contemporary_20c21c"),
            ("D5_idiom", "jazz_slash_mrep"),
            ("D5_idiom", "percussion_drumkit"),
            ("D6_font_script", "jazz_copyist_font"),
            ("D8_media_binding", "spiral_3ring"),
            ("D8_media_binding", "tablet_stylus_eink"),
        }:
            return True

    if ("D2_era", "19c") in pair:
        if pair & {
            ("D1_genre", "jazz_bigband"),
            ("D1_genre", "contemporary_20c21c"),
            ("D5_idiom", "jazz_slash_mrep"),
            ("D5_idiom", "percussion_drumkit"),
            ("D8_media_binding", "tablet_stylus_eink"),
        }:
            return True

    if ("D8_media_binding", "tablet_stylus_eink") in pair:
        if pair & {
            ("D4_engraver_style", "pre_engraved_plate"),
            ("D4_engraver_style", "real_hw"),
            ("D9_capture_geom", "xerox_scan"),
        }:
            return True

    if ("D4_engraver_style", "pre_engraved_plate") in pair:
        if ("D2_era", "contemporary_1960_2026") in pair:
            return True

    if ("D4_engraver_style", "real_hw") in pair:
        if pair & {
            ("D3_tier_staves", "T7_25plus_st"),
            ("D5_idiom", "tab_guitar"),
            ("D5_idiom", "percussion_drumkit"),
        }:
            return True

    # Pure instrumental vs lyrics/chords
    if ("D10_l3_control", "l3_instrumental_pure") in pair and ("D5_idiom", "choral_vocal") in pair:
        return True

    return False


def valid_t2_cells() -> List[Tuple[str, str, str, str]]:
    """Return all valid pairwise (D_i, v_i, D_j, v_j) cells after the Incompatibility Mask."""
    out: List[Tuple[str, str, str, str]] = []
    for d1, d2 in itertools.combinations(DIM_NAMES, 2):
        for v1 in DIMENSIONS_10D[d1]:
            for v2 in DIMENSIONS_10D[d2]:
                if not is_incompatible_pair(d1, v1, d2, v2):
                    out.append((d1, v1, d2, v2))
    return out


# ---------------------------------------------------------------------------
# 3. Fast Compiled Regexes for v5 Jazz & Non-Jazz Primitives
# ---------------------------------------------------------------------------

_RE_XSTAFF_NUM = re.compile(r"\bxstaff-(?:[1-9]|1[0-6])\b")
_RE_XSTAFF_LEGACY = re.compile(r"\bxstaff-(?:up|down)\b")
_RE_CLEF_C3 = re.compile(r"\bclef-C-3\b")
_RE_CLEF_C4 = re.compile(r"\bclef-C-4\b")
_RE_CLEF_P2 = re.compile(r"\bclef-p-2\b")
_RE_NH_X = re.compile(r"\b(?:nh-x|nh-circle-x|circle-x)\b")
_RE_NH_SLASH = re.compile(r"\bnh-slash\b")
_RE_NH_SLASH_PITCHED = re.compile(
    r"(?<!\bunpitched\s)(?:\bnh-slash\s+(?:[A-G]\s+-?\d|dot\s+[A-G]\s+-?\d)|\b[A-G]\s+-?\d\s+(?:a-?\d\s+)?nh-slash\b)"
)
_RE_MREP = re.compile(r"\bmrep-[124]\b")
_RE_VOICE2 = re.compile(r"\bvoice-[2-9]\b")
_RE_ARP = re.compile(r"\b(?:arp-up|arp-down|arp-non|art-arpeggiate)\b")
_RE_GRACE_CLUSTER = re.compile(r"\bgrace\b(?:\s+\S+){1,6}\s+\bgrace\b")
_RE_ORNAMENTS = re.compile(r"\b(?:mordent-up|mordent-lo|art-mordent|turn|art-turn)\b")
_RE_NAV_VOLTA = re.compile(
    r"\b(?:volta-[12]|nav-segno|nav-coda|nav-ds|nav-dc|nav-fine)\b|"
    r"<(?:dir|nav)>[^<]{0,60}\b(?:D\.S\.|D\.C\.|Segno|Coda|Fine|To Coda)\b|"
    r"\b(?:D\.S\.|D\.C\.|Segno|Coda|Fine)\b"
)
_RE_MELISMA = re.compile(r"<sys_lyr[^>]*>[^<]*(?:___|‿)")
_RE_LYR_V3PLUS = re.compile(r"<sys_lyr:[3-9]>")
_RE_JAZZ_CURVED_TUP = re.compile(r"\btup-open-3:2\b")
_RE_DIR_SPAN = re.compile(r"<dir>\s*(.*?)\s*</text_span>")
_RE_HARM_IN_DIR = re.compile(
    r"^[A-G](?:[#b♯♭])?(?:maj|min|m|dim|aug|sus|add|Δ|ø|-)?(?:[245679]|11|13)?(?:[#b♯♭](?:5|9|11|13))*(?:/[A-G][#b♯♭]?)?$"
)
_RE_TACET_DIR = re.compile(r"\btacet\b", re.IGNORECASE)
_RE_MULTIREST_SPAN = re.compile(r"(?:<multirest>|multi-rest)\s+(?:multirest-)?([2-9]|[1-9]\d+)")
_RE_NONLATIN = re.compile(
    r"[\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_RE_LATIN_EXT = re.compile(r"[\u00C0-\u024F]")
_RE_BAR_SPLIT = re.compile(r"(?<!\S)(?:bar|bar-double|bar-light-heavy|bar-repeat-right|bar-repeat-left)(?!\S)")
_RE_NOTE_DUR = re.compile(r"\b(?:breve|whole|half|quarter|eighth|16th|32nd|64th|128th)\b")
_RE_PIANO_PART = re.compile(r"<part_name>[^<]*\b(?:piano|klavier|pno|pf)\b", re.IGNORECASE)

_JAZZ_FONT_TOKENS = ("jazz", "petaluma", "broadway", "copyist", "realbook", "inkpen", "swing")
_VINTAGE_FONT_TOKENS = ("baroque", "sebastian", "gould", "engraver", "beethoven", "haydn", "gonville", "edwin")


_NOTE_DUR_SET = frozenset({"breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"})
_PITCH_STEP_SET = frozenset({"A", "B", "C", "D", "E", "F", "G"})


def has_pitched_nh_slash_leak(joined_bk: str) -> bool:
    """Return True iff `joined_bk` contains a pitched `nh-slash` WITHOUT `unpitched`.

    Canonical `unpitched <dur> [dot] B 4 nh-slash` (per RW-15/RW-20) is EXEMPT;
    bare `<dur> [dot] <step> <oct> nh-slash` (no `unpitched`) is flagged as a P0 leak.
    """
    if "nh-slash" not in joined_bk:
        return False
    toks = joined_bk.split()
    n = len(toks)
    for i, tok in enumerate(toks):
        if tok != "nh-slash":
            continue
        # Look back up to 8 tokens within the same note for `unpitched` vs pitched step
        start = max(0, i - 8)
        saw_unpitched = False
        saw_pitch_before = False
        for j in range(i - 1, start - 1, -1):
            t = toks[j]
            if t == "unpitched":
                saw_unpitched = True
                break
            if t in ("bar", "<staff>", "<sys>", "bar-double", "bar-light-heavy", "bar-repeat-right", "bar-repeat-left"):
                break
            if t in _PITCH_STEP_SET and (j + 1 < i) and (toks[j + 1].lstrip("-").isdigit()):
                saw_pitch_before = True
            if t in _NOTE_DUR_SET:
                # Check if `unpitched` sits immediately before duration (e.g. `unpitched quarter B 4 nh-slash`)
                if j > 0 and toks[j - 1] == "unpitched":
                    saw_unpitched = True
                break
        if saw_unpitched:
            continue
        if saw_pitch_before:
            return True
        # Also check post-nh-slash pitch (`nh-slash [dot] A-G <oct>`) without preceding `unpitched`
        if i + 2 < n and toks[i + 1] in _PITCH_STEP_SET and toks[i + 2].lstrip("-").isdigit():
            return True
        if i + 3 < n and toks[i + 1] == "dot" and toks[i + 2] in _PITCH_STEP_SET and toks[i + 3].lstrip("-").isdigit():
            return True
    return False


def extract_v5_notation_features(
    joined_bk: str,
    max_staves: Optional[int],
    has_pedaling: bool,
    has_cue: bool,
    dual_std_tab: bool,
    has_hopo: bool,
    has_bend: bool,
    tab_empty_fret: bool,
    is_cutaway: bool,
    has_multirest_ge2: bool,
) -> Dict[str, Any]:
    """Single-pass extraction of all v5 Jazz & Non-Jazz primitives & hygiene checks."""
    has_xstaff_num = ("xstaff-" in joined_bk) and bool(_RE_XSTAFF_NUM.search(joined_bk))
    has_xstaff_legacy = ("xstaff-" in joined_bk) and bool(_RE_XSTAFF_LEGACY.search(joined_bk))
    has_xstaff = has_xstaff_num or has_xstaff_legacy

    has_clef_c3 = "clef-C-3" in joined_bk
    has_clef_c4 = "clef-C-4" in joined_bk
    has_clef_p2 = "clef-p-2" in joined_bk
    has_nh_x = ("nh-x" in joined_bk) or ("circle-x" in joined_bk)
    has_voice2 = ("voice-" in joined_bk) and bool(_RE_VOICE2.search(joined_bk))
    drumkit_2voice = has_clef_p2 and has_nh_x and has_voice2

    has_nh_slash = "nh-slash" in joined_bk
    nh_slash_pitched_leak = has_nh_slash and has_pitched_nh_slash_leak(joined_bk)
    has_mrep = ("mrep-" in joined_bk) and bool(_RE_MREP.search(joined_bk))

    has_arp = ("arp-" in joined_bk) or ("art-arpeggiate" in joined_bk)
    has_grace_cluster = ("grace" in joined_bk) and bool(_RE_GRACE_CLUSTER.search(joined_bk))
    has_ornaments = (("mordent" in joined_bk) or ("turn" in joined_bk)) and bool(_RE_ORNAMENTS.search(joined_bk))
    has_nav_volta = (
        ("volta-" in joined_bk)
        or ("nav-" in joined_bk)
        or ("<dir>" in joined_bk)
        or ("<nav>" in joined_bk)
        or ("Segno" in joined_bk)
        or ("Coda" in joined_bk)
        or ("D.S." in joined_bk)
        or ("D.C." in joined_bk)
        or ("Fine" in joined_bk)
    ) and bool(_RE_NAV_VOLTA.search(joined_bk))
    has_sys_lyr = "<sys_lyr" in joined_bk
    has_melisma = has_sys_lyr and (("___" in joined_bk) or ("‿" in joined_bk)) and bool(_RE_MELISMA.search(joined_bk))
    has_lyr_v3plus = has_sys_lyr and bool(_RE_LYR_V3PLUS.search(joined_bk))

    # Multi-span solo <multirest> (>= 3 spans/page)
    mr_spans = len(_RE_MULTIREST_SPAN.findall(joined_bk)) if "multirest" in joined_bk or "multi-rest" in joined_bk else 0
    multi_span_multirest = bool(max_staves == 1 and mr_spans >= 3)

    # 2-piano 4-staff
    piano_parts = len(_RE_PIANO_PART.findall(joined_bk)) if "<part_name>" in joined_bk else 0
    two_piano_4staff = bool(max_staves == 4 and (piano_parts >= 2 or (joined_bk.count("clef-G-2") >= 2 and joined_bk.count("clef-F-4") >= 2 and joined_bk.count("<part>") == 2)))

    # Mid-piece <pickup> at bar_idx > 0
    mid_piece_pickup = False
    if "<pickup>" in joined_bk:
        bars = _RE_BAR_SPLIT.split(joined_bk)
        for bi in range(1, len(bars)):
            if "<pickup>" in bars[bi]:
                mid_piece_pickup = True
                break

    # <dir> scans: harm_leaked_into_dir & tacet_squiggle
    harm_leaked_into_dir = False
    has_tacet_dir = False
    if "<dir>" in joined_bk:
        for m in _RE_DIR_SPAN.finditer(joined_bk):
            body = m.group(1).strip()
            if not body:
                continue
            if not harm_leaked_into_dir and len(body) <= 14 and _RE_HARM_IN_DIR.match(body):
                harm_leaked_into_dir = True
            if not has_tacet_dir and _RE_TACET_DIR.search(body):
                has_tacet_dir = True

    tacet_squiggle = bool(has_tacet_dir and "bar-rest" in joined_bk)
    if tacet_squiggle:
        # Verify at least one tacet bar has 0 pitched notes
        tacet_clean = False
        for seg in _RE_BAR_SPLIT.split(joined_bk):
            if _RE_TACET_DIR.search(seg) and "bar-rest" in seg and not _RE_NOTE_DUR.search(seg):
                tacet_clean = True
                break
        tacet_squiggle = tacet_clean

    has_harm = "<harm>" in joined_bk
    has_l3_meta = ("<dir>" in joined_bk) or ("<tempo>" in joined_bk) or ("<reh>" in joined_bk) or ("<fb>" in joined_bk)
    has_jazz_curved_tup = ("tup-open-3:2" in joined_bk) and (has_harm or has_nh_slash or has_mrep)
    vocal_piano_cue = bool(max_staves == 3 and has_sys_lyr and has_cue)

    return {
        "has_xstaff_num": has_xstaff_num,
        "has_xstaff_legacy": has_xstaff_legacy,
        "has_xstaff": has_xstaff,
        "has_clef_c3": has_clef_c3,
        "has_clef_c4": has_clef_c4,
        "has_clef_p2": has_clef_p2,
        "has_nh_x": has_nh_x,
        "drumkit_2voice": drumkit_2voice,
        "has_nh_slash": has_nh_slash,
        "nh_slash_pitched_leak": nh_slash_pitched_leak,
        "has_mrep": has_mrep,
        "has_arp": has_arp,
        "has_grace_cluster": has_grace_cluster,
        "has_ornaments": has_ornaments,
        "has_nav_volta": has_nav_volta,
        "has_melisma": has_melisma,
        "has_lyr_v3plus": has_lyr_v3plus,
        "multi_span_multirest": multi_span_multirest,
        "two_piano_4staff": two_piano_4staff,
        "mid_piece_pickup": mid_piece_pickup,
        "harm_leaked_into_dir": harm_leaked_into_dir,
        "tacet_squiggle": tacet_squiggle,
        "has_jazz_curved_tup": has_jazz_curved_tup,
        "vocal_piano_cue": vocal_piano_cue,
        "has_harm": has_harm,
        "has_sys_lyr": has_sys_lyr,
        "has_l3_meta": has_l3_meta,
        "organ_3st_pedal_xstaff": bool(max_staves == 3 and has_pedaling and has_xstaff),
        "dual_std_tab_hopo_bend": bool(dual_std_tab and (not tab_empty_fret) and (has_hopo or has_bend)),
        "is_cutaway": is_cutaway,
        "has_multirest_ge2": has_multirest_ge2,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Backfill of Optional `var10` Sub-Object
# ---------------------------------------------------------------------------

def backfill_var10(
    row: Dict[str, Any],
    *,
    domain: str,
    era: str,
    style: str,
    orientation: str,
    capture: str,
    max_staves: Optional[int],
    joined_bk: str,
    v5_feat: Dict[str, Any],
) -> Dict[str, Any]:
    """Return canonical 10D coordinates (honoring explicit `row['var10']` if present)."""
    explicit = row.get("var10") if isinstance(row.get("var10"), dict) else {}
    hw_meta = row.get("hw_meta") if isinstance(row.get("hw_meta"), dict) else {}
    is_nc = domain == "neg_control"

    # D1_genre
    d1 = explicit.get("genre") or explicit.get("D1_genre")
    if d1 not in DIMENSIONS_10D["D1_genre"]:
        st_l = str(style or "").lower()
        if "jazz" in st_l or "swing" in st_l or "bigband" in st_l or v5_feat["has_nh_slash"] or v5_feat["has_jazz_curved_tup"]:
            d1 = "jazz_bigband"
        elif "folk" in st_l or "pop" in st_l or "hymn" in st_l or "rock" in st_l or "worship" in st_l:
            d1 = "pop_rock_folk_hymnal"
        elif "20c" in st_l or "21c" in st_l or "contemp" in st_l or "modern" in st_l or "band" in st_l:
            d1 = "contemporary_20c21c"
        elif "roman" in st_l or "lieder" in st_l or era == "19c":
            d1 = "romantic_art_song"
        else:
            d1 = "classical"

    # D2_era
    d2 = explicit.get("era") or explicit.get("D2_era")
    if d2 not in DIMENSIONS_10D["D2_era"]:
        era_l = str(hw_meta.get("era_bucket") or era or "unknown").lower()
        if era_l in ("<=18c", "18c", "baroque", "classical"):
            d2 = "<=18c"
        elif era_l == "19c":
            d2 = "19c"
        elif "early_20c" in era_l or "1900_1959" in era_l:
            d2 = "early_20c_1900_1959"
        elif "contemp" in era_l or "1960_2026" in era_l or era_l == "20c_21c":
            d2 = "contemporary_1960_2026"
        else:
            d2 = "unknown"

    # D3_tier_staves
    d3 = explicit.get("tier_staves") or explicit.get("D3_tier_staves")
    if d3 not in DIMENSIONS_10D["D3_tier_staves"]:
        st = max_staves if max_staves is not None else 1
        if st >= 25:
            d3 = "T7_25plus_st"
        elif st >= 8:
            d3 = "T6_8_24st"
        elif st in (3, 5, 6, 7):
            d3 = "T5_3_5_7st"
        elif st == 4:
            d3 = "T4_4st"
        elif st == 2:
            d3 = "T3_2st"
        else:
            d3 = "T1_1st"

    # D4_engraver_style
    d4 = explicit.get("engraver_style") or explicit.get("D4_engraver_style")
    if d4 not in DIMENSIONS_10D["D4_engraver_style"]:
        gen = str(row.get("generator") or row.get("renderer") or row.get("source_id") or "").lower()
        if domain.startswith("real_hw"):
            d4 = "real_hw"
        elif domain == "hw_sim":
            d4 = "hw_sim"
        elif domain == "pre_engraved":
            d4 = "lilypond" if "lily" in gen or "mutopia" in gen else "pre_engraved_plate"
        elif "lily" in gen:
            d4 = "lilypond"
        elif "verovio" in gen or "osmd" in gen:
            d4 = "verovio_osmd"
        else:
            d4 = "musescore"

    # D5_idiom (multi-label tuple)
    raw_idioms = explicit.get("idiom") or explicit.get("D5_idiom")
    idioms: List[str] = []
    if isinstance(raw_idioms, (list, tuple, set)):
        idioms = [x for x in raw_idioms if x in DIMENSIONS_10D["D5_idiom"]]
    elif isinstance(raw_idioms, str) and raw_idioms in DIMENSIONS_10D["D5_idiom"]:
        idioms = [raw_idioms]
    if not idioms:
        if v5_feat["has_nh_slash"] or v5_feat["has_mrep"]:
            idioms.append("jazz_slash_mrep")
        if "clef-T-" in joined_bk or "fret-" in joined_bk:
            idioms.append("tab_guitar")
        if v5_feat["has_clef_p2"] or "lines-1" in joined_bk:
            idioms.append("percussion_drumkit")
        if v5_feat["has_sys_lyr"]:
            idioms.append("choral_vocal")
        if max_staves in (2, 3) and (v5_feat["has_xstaff"] or v5_feat["has_arp"] or v5_feat["two_piano_4staff"]):
            idioms.append("keyboard_organ_harp")
        if v5_feat["is_cutaway"] or v5_feat["has_multirest_ge2"]:
            idioms.append("cutaway_part_multirest")
        if not idioms:
            idioms.append("standard_poly")

    # D6_font_script
    d6 = explicit.get("font_script") or explicit.get("D6_font_script")
    if d6 not in DIMENSIONS_10D["D6_font_script"]:
        font_str = str(row.get("font") or row.get("music_font") or hw_meta.get("font_family") or "").lower()
        if d4 in ("hw_sim", "real_hw"):
            d6 = "nonlatin_unicode" if _RE_NONLATIN.search(joined_bk) else "hw_script"
        elif _RE_NONLATIN.search(joined_bk):
            d6 = "nonlatin_unicode"
        elif any(tok in font_str for tok in _JAZZ_FONT_TOKENS):
            d6 = "jazz_copyist_font"
        elif any(tok in font_str for tok in _VINTAGE_FONT_TOKENS):
            d6 = "vintage_baroque_font"
        elif _RE_LATIN_EXT.search(joined_bk):
            d6 = "latin_ext_diacritics"
        else:
            d6 = "std_engraving"

    # D7_scale_dpi
    d7 = explicit.get("scale_dpi") or explicit.get("D7_scale_dpi")
    if d7 not in DIMENSIONS_10D["D7_scale_dpi"]:
        dpi = row.get("dpi") or row.get("render_dpi")
        w = row.get("width") or row.get("w")
        if dpi is not None:
            try:
                dv = float(dpi)
            except Exception:
                dv = 200.0
            if dv <= 145:
                d7 = "dpi_115_145"
            elif dv <= 185:
                d7 = "dpi_150_185"
            elif dv <= 240:
                d7 = "dpi_190_240"
            else:
                d7 = "dpi_250_300"
        elif w is not None:
            try:
                wv = int(w)
            except Exception:
                wv = 1800
            if wv < 1200:
                d7 = "dpi_115_145"
            elif wv < 1650:
                d7 = "dpi_150_185"
            elif wv < 2150:
                d7 = "dpi_190_240"
            else:
                d7 = "dpi_250_300"
        else:
            d7 = "dpi_190_240"

    # D8_media_binding
    d8 = explicit.get("media_binding") or explicit.get("D8_media_binding")
    if d8 not in DIMENSIONS_10D["D8_media_binding"]:
        binding = str(hw_meta.get("binding") or row.get("binding_mode") or "").lower()
        substrate = str(hw_meta.get("substrate") or hw_meta.get("paper_tone") or "").lower()
        prof = str(hw_meta.get("photo_profile") or row.get("capture_profile") or "").lower()
        if hw_meta.get("is_tablet_stylus") or "tablet" in substrate or "eink" in substrate or "stylus" in substrate:
            d8 = "tablet_stylus_eink"
        elif "spiral" in binding or "ring" in binding or "wire" in binding:
            d8 = "spiral_3ring"
        elif "gutter" in binding or "gutter" in prof or "book" in binding:
            d8 = "book_gutter_spread"
        elif d4 in ("real_hw", "pre_engraved_plate") or "aged" in substrate or "archival" in substrate or "cream" in substrate:
            d8 = "aged_archival_paper"
        else:
            d8 = "flat_clean_sheet"

    # D9_capture_geom
    d9 = explicit.get("capture_geom") or explicit.get("D9_capture_geom")
    if d9 not in DIMENSIONS_10D["D9_capture_geom"]:
        prof = str(hw_meta.get("photo_profile") or row.get("capture_profile") or "").lower()
        is_land = str(orientation or "").lower() == "landscape"
        if "xerox" in prof or "photocopy" in prof:
            d9 = "xerox_scan"
        elif capture == "photo":
            d9 = "photo_landscape" if is_land else "photo_portrait"
        else:
            d9 = "clean_landscape" if is_land else "clean_portrait"

    # D10_l3_control
    d10 = explicit.get("l3_control") or explicit.get("D10_l3_control")
    if d10 not in DIMENSIONS_10D["D10_l3_control"]:
        if is_nc:
            d10 = "neg_control"
        elif v5_feat["has_harm"]:
            d10 = "l3_harm_chords"
        elif v5_feat["has_sys_lyr"]:
            d10 = "l3_lyrics_vocal"
        elif v5_feat["has_l3_meta"]:
            d10 = "l3_dir_tempo_reh_fb"
        else:
            d10 = "l3_instrumental_pure"

    return {
        "D1_genre": d1,
        "D2_era": d2,
        "D3_tier_staves": d3,
        "D4_engraver_style": d4,
        "D5_idiom": tuple(idioms),
        "D6_font_script": d6,
        "D7_scale_dpi": d7,
        "D8_media_binding": d8,
        "D9_capture_geom": d9,
        "D10_l3_control": d10,
    }


# ---------------------------------------------------------------------------
# 5. Streaming 10D Hypercube Accumulator (< 5s on 44k rows)
# ---------------------------------------------------------------------------

T3_SLICE_NAMES: Tuple[str, ...] = (
    "t6_landscape_jazz_band",
    "jazz_curved_tup_slice",
    "tacet_squiggle_slice",
    "classical_25plus_conductor",
    "classical_2piano_4staff",
    "classical_solo_multi_multirest",
    "organ_3staff_pedal_xstaff",
    "choral_melisma_multiverse",
    "drumkit_2voice_perc",
    "dual_std_tab_guitar",
    "pop_pvg_nav_volta",
    "folk_mid_piece_pickup_orn",
)

V5_PRIMITIVE_NAMES: Tuple[str, ...] = (
    "xstaff_num_1_16",
    "mid_piece_pickup",
    "drumkit_2voice",
    "two_piano_4staff",
    "staves_25plus",
    "clef_c3",
    "clef_c4",
    "multi_span_multirest",
    "organ_3st_pedal_xstaff",
    "arp_up_down_non",
    "grace_cluster",
    "choral_melisma",
    "choral_v3plus",
    "vocal_piano_cue",
    "nav_volta",
    "ornaments",
    "jazz_curved_tup",
    "tacet_squiggle",
)


class Variance10DAccumulator:
    """Single-pass streaming accumulator for VARIANCE.md v5 10D audit."""

    def __init__(self, min_pages: int = 15, min_works: int = 5, min_joint_rows: int = 10000) -> None:
        self.t0 = time.perf_counter()
        self.min_pages = int(min_pages)
        self.min_works = int(min_works)
        self.min_joint_rows = int(min_joint_rows)

        self.total_rows = 0
        self.music_rows = 0
        self.t6_landscape_rows = 0
        self.t6_landscape_jazz_font_rows = 0
        self.spiral_rows = 0
        self.photo_or_hw_rows = 0

        # Pairwise t=2 counts & work sets (capped at min_works to keep RAM & speed tiny!)
        self.pair_pages: Dict[Tuple[str, str, str, str], int] = Counter()
        self.pair_works: Dict[Tuple[str, str, str, str], Set[str]] = defaultdict(set)

        # 12 critical t=3 risk slices
        self.t3_pages: Dict[str, int] = {k: 0 for k in T3_SLICE_NAMES}
        self.t3_works: Dict[str, Set[str]] = {k: set() for k in T3_SLICE_NAMES}

        # v5 primitives
        self.prim_pages: Dict[str, int] = {k: 0 for k in V5_PRIMITIVE_NAMES}
        self.prim_works: Dict[str, Set[str]] = {k: set() for k in V5_PRIMITIVE_NAMES}

        # Hygiene counters
        self.harm_leaked_into_dir_pages = 0
        self.nh_slash_pitched_leak_pages = 0
        self.xstaff_legacy_typo_pages = 0

        # Precompute dimension index pairs for tight inner loop
        self._dim_pairs = list(itertools.combinations(DIM_NAMES, 2))
        self._valid_cells = valid_t2_cells()
        self._valid_cell_set = set(self._valid_cells)

    def _add_work(self, store: Dict[Any, Set[str]], key: Any, work_id: str) -> None:
        s = store[key]
        if len(s) < self.min_works:
            s.add(work_id)

    def add_row(
        self,
        row: Dict[str, Any],
        *,
        work_id: str,
        domain: str,
        era: str,
        style: str,
        orientation: str,
        capture: str,
        max_staves: Optional[int],
        joined_bk: str,
        has_pedaling: bool,
        has_cue: bool,
        dual_std_tab: bool,
        has_hopo: bool,
        has_bend: bool,
        tab_empty_fret: bool,
        is_cutaway: bool,
        has_multirest_ge2: bool,
    ) -> None:
        self.total_rows += 1
        is_nc = domain == "neg_control"
        if not is_nc:
            self.music_rows += 1

        v5f = extract_v5_notation_features(
            joined_bk=joined_bk,
            max_staves=max_staves,
            has_pedaling=has_pedaling,
            has_cue=has_cue,
            dual_std_tab=dual_std_tab,
            has_hopo=has_hopo,
            has_bend=has_bend,
            tab_empty_fret=tab_empty_fret,
            is_cutaway=is_cutaway,
            has_multirest_ge2=has_multirest_ge2,
        )
        v10 = backfill_var10(
            row,
            domain=domain,
            era=era,
            style=style,
            orientation=orientation,
            capture=capture,
            max_staves=max_staves,
            joined_bk=joined_bk,
            v5_feat=v5f,
        )

        # Hygiene
        if v5f["harm_leaked_into_dir"]:
            self.harm_leaked_into_dir_pages += 1
        if v5f["nh_slash_pitched_leak"]:
            self.nh_slash_pitched_leak_pages += 1
        if v5f["has_xstaff_legacy"]:
            self.xstaff_legacy_typo_pages += 1

        # Ratio trackers
        is_land = str(orientation or "").lower() == "landscape"
        if v10["D3_tier_staves"] in ("T6_8_24st", "T7_25plus_st") and is_land:
            self.t6_landscape_rows += 1
            if v10["D6_font_script"] == "jazz_copyist_font":
                self.t6_landscape_jazz_font_rows += 1
        if capture == "photo" or domain == "hw_sim":
            self.photo_or_hw_rows += 1
            if v10["D8_media_binding"] == "spiral_3ring":
                self.spiral_rows += 1

        # Pairwise t=2 covering array update (fast loop)
        idioms = v10["D5_idiom"]
        for d1, d2 in self._dim_pairs:
            if d1 == "D5_idiom":
                v2 = v10[d2]
                for v1 in idioms:
                    key = (d1, v1, d2, v2)
                    if key in self._valid_cell_set:
                        self.pair_pages[key] += 1
                        self._add_work(self.pair_works, key, work_id)
            elif d2 == "D5_idiom":
                v1 = v10[d1]
                for v2 in idioms:
                    key = (d1, v1, d2, v2)
                    if key in self._valid_cell_set:
                        self.pair_pages[key] += 1
                        self._add_work(self.pair_works, key, work_id)
            else:
                key = (d1, v10[d1], d2, v10[d2])
                if key in self._valid_cell_set:
                    self.pair_pages[key] += 1
                    self._add_work(self.pair_works, key, work_id)

        # 12 Critical t=3 Risk Slices
        def hit_t3(name: str, cond: bool) -> None:
            if cond:
                self.t3_pages[name] += 1
                self._add_work(self.t3_works, name, work_id)

        hit_t3(
            "t6_landscape_jazz_band",
            (max_staves is not None and 12 <= max_staves <= 24)
            and is_land
            and (v10["D6_font_script"] == "jazz_copyist_font" or v5f["has_nh_slash"] or v5f["has_mrep"] or v5f["has_harm"]),
        )
        hit_t3("jazz_curved_tup_slice", v5f["has_jazz_curved_tup"])
        hit_t3("tacet_squiggle_slice", v5f["tacet_squiggle"])
        hit_t3("classical_25plus_conductor", max_staves is not None and max_staves >= 25)
        hit_t3("classical_2piano_4staff", v5f["two_piano_4staff"])
        hit_t3("classical_solo_multi_multirest", v5f["multi_span_multirest"])
        hit_t3("organ_3staff_pedal_xstaff", v5f["organ_3st_pedal_xstaff"])
        hit_t3("choral_melisma_multiverse", v5f["has_melisma"] and v5f["has_lyr_v3plus"])
        hit_t3("drumkit_2voice_perc", v5f["drumkit_2voice"])
        hit_t3("dual_std_tab_guitar", v5f["dual_std_tab_hopo_bend"])
        hit_t3("pop_pvg_nav_volta", max_staves == 3 and v5f["has_harm"] and v5f["has_nav_volta"])
        hit_t3("folk_mid_piece_pickup_orn", v5f["mid_piece_pickup"])

        # v5 Primitives
        prim_flags = {
            "xstaff_num_1_16": v5f["has_xstaff_num"],
            "mid_piece_pickup": v5f["mid_piece_pickup"],
            "drumkit_2voice": v5f["drumkit_2voice"],
            "two_piano_4staff": v5f["two_piano_4staff"],
            "staves_25plus": bool(max_staves is not None and max_staves >= 25),
            "clef_c3": v5f["has_clef_c3"],
            "clef_c4": v5f["has_clef_c4"],
            "multi_span_multirest": v5f["multi_span_multirest"],
            "organ_3st_pedal_xstaff": v5f["organ_3st_pedal_xstaff"],
            "arp_up_down_non": v5f["has_arp"],
            "grace_cluster": v5f["has_grace_cluster"],
            "choral_melisma": v5f["has_melisma"],
            "choral_v3plus": v5f["has_lyr_v3plus"],
            "vocal_piano_cue": v5f["vocal_piano_cue"],
            "nav_volta": v5f["has_nav_volta"],
            "ornaments": v5f["has_ornaments"],
            "jazz_curved_tup": v5f["has_jazz_curved_tup"],
            "tacet_squiggle": v5f["tacet_squiggle"],
        }
        for pname, flag in prim_flags.items():
            if flag:
                self.prim_pages[pname] += 1
                self._add_work(self.prim_works, pname, work_id)

    def finalize(self) -> Dict[str, Any]:
        elapsed_s = round(time.perf_counter() - self.t0, 3)
        enforce_p0 = self.total_rows >= self.min_joint_rows
        denom_music = max(1, self.music_rows)

        # Scale min_pages / min_works proportionally if < 10k
        eff_min_p = self.min_pages if enforce_p0 else max(1, int(round(self.min_pages * self.total_rows / max(1, self.min_joint_rows))))
        eff_min_w = self.min_works if enforce_p0 else max(1, int(round(self.min_works * self.total_rows / max(1, self.min_joint_rows))))

        zero_t2: List[Dict[str, Any]] = []
        under_t2: List[Dict[str, Any]] = []
        covered_t2 = 0
        for cell in self._valid_cells:
            p = int(self.pair_pages.get(cell, 0))
            w = len(self.pair_works.get(cell, ()))
            if p >= eff_min_p and w >= eff_min_w:
                covered_t2 += 1
            else:
                rec = {
                    "pair": f"{cell[0]}={cell[1]} x {cell[2]}={cell[3]}",
                    "pages": p,
                    "works": w,
                    "pages_needed": max(0, eff_min_p - p),
                    "works_needed": max(0, eff_min_w - w),
                }
                if p == 0:
                    zero_t2.append(rec)
                else:
                    under_t2.append(rec)

        t3_report: Dict[str, Any] = {}
        t3_deficits: List[Dict[str, Any]] = []
        t3_pass = 0
        for name in T3_SLICE_NAMES:
            p = self.t3_pages[name]
            w = len(self.t3_works[name])
            ok = (p >= eff_min_p and w >= eff_min_w)
            if ok:
                t3_pass += 1
            else:
                t3_deficits.append({
                    "slice": name,
                    "pages": p,
                    "works": w,
                    "pages_needed": max(0, eff_min_p - p),
                    "works_needed": max(0, eff_min_w - w),
                })
            t3_report[name] = {"pages": p, "works": w, "pass": ok}

        prim_report: Dict[str, Any] = {}
        prim_deficits: List[Dict[str, Any]] = []
        for name in V5_PRIMITIVE_NAMES:
            p = self.prim_pages[name]
            w = len(self.prim_works[name])
            pct = round(100.0 * p / denom_music, 3)
            ok = (p >= eff_min_p and w >= eff_min_w)
            prim_report[name] = {"pages": p, "works": w, "pct": pct, "pass": ok}
            if not ok:
                prim_deficits.append({
                    "primitive": name,
                    "pages": p,
                    "works": w,
                    "pct": pct,
                    "pages_needed": max(0, eff_min_p - p),
                })

        # Hygiene & P1 quota checks
        harm_dir_leak_rate = self.harm_leaked_into_dir_pages / denom_music
        t6_land_jazz_share = self.t6_landscape_jazz_font_rows / max(1, self.t6_landscape_rows)
        spiral_share = self.spiral_rows / max(1, self.photo_or_hw_rows)

        p0_hygiene_violations: List[Dict[str, Any]] = []
        if harm_dir_leak_rate > 0.001:
            p0_hygiene_violations.append({
                "code": "v5_harm_leaked_into_dir",
                "rate": round(harm_dir_leak_rate, 5),
                "cap": 0.001,
                "pages": self.harm_leaked_into_dir_pages,
            })
        if self.nh_slash_pitched_leak_pages > 0:
            p0_hygiene_violations.append({
                "code": "v5_nh_slash_pitched_leak",
                "pages": self.nh_slash_pitched_leak_pages,
                "cap": 0,
            })

        p1_quotas = {
            "t6_landscape_jazz_font_share": {
                "value": round(t6_land_jazz_share, 4),
                "target": 0.35,
                "pass": t6_land_jazz_share >= 0.35,
                "n_denom": self.t6_landscape_rows,
            },
            "spiral_left_share": {
                "value": round(spiral_share, 4),
                "target": 0.15,
                "pass": spiral_share >= 0.15,
                "n_denom": self.photo_or_hw_rows,
            },
            "clef_c3_pct": {"value": prim_report["clef_c3"]["pct"], "target": 1.5, "pass": prim_report["clef_c3"]["pct"] >= 1.5},
            "clef_c4_pct": {"value": prim_report["clef_c4"]["pct"], "target": 1.5, "pass": prim_report["clef_c4"]["pct"] >= 1.5},
            "choral_v3plus_pct": {"value": prim_report["choral_v3plus"]["pct"], "target": 0.8, "pass": prim_report["choral_v3plus"]["pct"] >= 0.8},
            "drumkit_2voice_pct": {"value": prim_report["drumkit_2voice"]["pct"], "target": 1.5, "pass": prim_report["drumkit_2voice"]["pct"] >= 1.5},
            "mid_piece_pickup_pct": {"value": prim_report["mid_piece_pickup"]["pct"], "target": 1.5, "pass": prim_report["mid_piece_pickup"]["pct"] >= 1.5},
        }

        return {
            "schema_version": "v5_10d",
            "elapsed_s": elapsed_s,
            "total_rows": self.total_rows,
            "music_rows": self.music_rows,
            "enforce_p0": enforce_p0,
            "thresholds": {"min_pages": eff_min_p, "min_works": eff_min_w},
            "t2_covering_array": {
                "n_dim_pairs": len(self._dim_pairs),
                "valid_cells": len(self._valid_cells),
                "covered_cells": covered_t2,
                "coverage_pct": round(100.0 * covered_t2 / max(1, len(self._valid_cells)), 2),
                "zero_cells_count": len(zero_t2),
                "under_min_cells_count": len(under_t2),
                "top_zero_cells": zero_t2[:50],
                "top_under_min_cells": sorted(under_t2, key=lambda x: x["pages"])[:50],
            },
            "t3_risk_slices": {
                "passed": t3_pass,
                "total": len(T3_SLICE_NAMES),
                "slices": t3_report,
                "deficits": t3_deficits,
            },
            "v5_primitives": prim_report,
            "hygiene": {
                "harm_leaked_into_dir_pages": self.harm_leaked_into_dir_pages,
                "harm_leaked_into_dir_rate": round(harm_dir_leak_rate, 5),
                "nh_slash_pitched_leak_pages": self.nh_slash_pitched_leak_pages,
                "xstaff_legacy_typo_pages": self.xstaff_legacy_typo_pages,
                "p0_violations": p0_hygiene_violations,
            },
            "p1_quotas": p1_quotas,
            "deficit_plan": {
                "p0_hygiene": p0_hygiene_violations,
                "p0_t3_deficits": t3_deficits,
                "p0_primitive_deficits": prim_deficits,
                "p0_t2_zero_count": len(zero_t2),
                "p0_t2_zero_cells": zero_t2,
                "p1_shortfalls": [
                    {"quota": k, **v} for k, v in p1_quotas.items() if not v["pass"]
                ],
            },
        }
