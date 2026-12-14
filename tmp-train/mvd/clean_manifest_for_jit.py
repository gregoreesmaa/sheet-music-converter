#!/usr/bin/env python3
"""Collapse offline pre-degraded ``*_photo.jpg`` manifest rows for Just-In-Time (JIT) degradation.

Reads any UniOMR full-page training JSONL manifest (e.g. ``v5`` or ``v5_r2``), identifies all
offline pre-degraded rows (``*_photo.jpg`` / ``photo_degraded=True`` / ``is_photo=True`` /
``capture="photo"``), and:

  1. When a clean sibling row for the same sheet exists in the manifest (matched by
     ``bekern_sha256``, ``bekerns`` tuple, ``clean_image``, or normalized clean stem), drops the
     offline photo duplicate(s) so exactly **1 unique clean/source row per sheet** remains.
  2. When no clean sibling exists in the manifest, resolves a clean source file from
     ``clean_image``, ``orig_path``, or sibling clean directories on disk (unless
     ``--no-check-disk``), reverting the row to the clean master and setting ``jit_eligible=True``.
  3. When a sheet exists ONLY as an orphan offline pre-degraded photo (no clean master in the
     manifest or on disk), keeps 1 unique row with ``jit_eligible=False`` (zero data loss, zero
     double-degradation).
  4. Leaves ``neg_control`` rows untouched (``jit_eligible=False``).
  5. Annotates every kept row with ``jit_eligible`` and ``is_already_aged`` so ``UniFullPageDataset``
     routes clean printed & ``clean_for_degrade`` ``hw_sim`` masters to full ``variance_v4`` JIT
     degradation and real HW / already-aged ``hw_sim`` sheets to ``camera_only`` phone-photo JIT.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_PHOTO_STEM_RE = re.compile(r"(_photo|_degraded|_phone|_deg)(?:_v\d+)?$", re.IGNORECASE)
_PHOTO_NAME_RE = re.compile(r"(_photo|_degraded|_phone|_deg)(?:_v\d+)?(?:\.[^.]+)?$", re.IGNORECASE)
_PHOTO_DIR_RE = re.compile(
    r"(?:photo[-_]?degrade|degraded\d*|images_photo|pages_photo|photo_variants|photo_pages|photo_renamed|photo_out|real_photos|_photo$)",
    re.IGNORECASE,
)
_HEX_SHARD_DIR_RE = re.compile(r"^[0-9a-f]{2}$", re.IGNORECASE)
_STRIP_HASH_SUFFIX_RE = re.compile(r"(?:__p)?_h[0-9a-f]{8,16}$", re.IGNORECASE)
_STRIP_PAGE_VAR_SUFFIX_RE = re.compile(r"(?:_p\d+|_v\d+)$", re.IGNORECASE)
_LEAD_P_PREFIX_RE = re.compile(r"^p_\d+_", re.IGNORECASE)
_LEAD_POL_PREFIX_RE = re.compile(r"^polv?\d+_", re.IGNORECASE)
_WORK_MS_PAGE_RE = re.compile(r"^(sc_\d+)-(\d+)$", re.IGNORECASE)
_WORK_MS_SINGLE_RE = re.compile(r"^(sc_\d+)$", re.IGNORECASE)
_WORK_OSMD_SINGLE_RE = re.compile(r"^(sc_\d+)_osmd$", re.IGNORECASE)
_WORK_OSMD_PAGE_RE = re.compile(r"^(sc_\d+)_osmd_p(\d+)$", re.IGNORECASE)
_RENDER_DASH_PAGE_RE = re.compile(r"^(.+?)-(\d+)$")
_RENDER_STYLE_DIR_RE = re.compile(r"^(s\d+|b\d+)__", re.IGNORECASE)
_QM_PREFIX_RE = re.compile(r"^(qm[a-z0-9]+)_", re.IGNORECASE)
_STEM_PAGE_SUFFIX_RE = re.compile(r"^(.+)_p(\d+)$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_GOLD_DP_RE = re.compile(r"^(.+?)_gold_dp_(.+?)_[0-9a-f]{6,12}(?:_v\d+)?$", re.IGNORECASE)
_BEK_SYS_SUFFIX_RE = re.compile(r"_s\d+(?:[-_]bekern)?$", re.IGNORECASE)

_LEAF_PHOTO_DIRS = frozenset(
    (
        "pages",
        "images",
        "photo_out",
        "pages_photo",
        "images_photo",
        "images_photo_verified",
        "photo_pages",
        "photo_variants",
        "photo_renamed",
        "photo",
        "photos",
    )
)
_CLEAN_EXTS_SET = frozenset((".png", ".jpg", ".jpeg", ".webp"))

_NEG_CONTROL_MARKERS: Tuple[str, ...] = ("neg_control", "neg-control", "negative_control")

_REAL_HW_DOMAINS = frozenset(
    (
        "real_hw_archival",
        "real_hw_stitched",
        "real_hw_pseudo",
        "real_hw_gold",
        "real_hw",
        "rism_pseudo",
        "pseudo_hw",
    )
)
_ARCHIVAL_AGED_DOMAINS = _REAL_HW_DOMAINS | frozenset(("pre_engraved",))
_SYNTH_HW_DOMAINS = frozenset(
    ("synth_hw", "synth_hw_8plus", "synth_hw_3plus", "synth_hw_1_2", "hw_sim", "hw")
)

_CLEAN_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


def is_neg_control_row(row: Mapping[str, Any]) -> bool:
    """Return True if ``row`` is a negative-control sample (must stay untouched by JIT)."""
    dom = str(row.get("domain", "") or "").strip().lower()
    if any(m in dom for m in _NEG_CONTROL_MARKERS):
        return True
    img = str(row.get("image", "") or "").replace("\\", "/").lower()
    if any(m in img for m in _NEG_CONTROL_MARKERS):
        return True
    return False


def is_offline_photo_path(path_like: Any) -> bool:
    """Return True if a path looks like an offline pre-degraded photo file."""
    norm = str(path_like or "").replace("\\", "/")
    if not norm:
        return False
    slash = norm.rfind("/")
    parent, name = (norm[:slash], norm[slash + 1 :]) if slash >= 0 else ("", norm)
    if _PHOTO_NAME_RE.search(name):
        return True
    if parent and _PHOTO_DIR_RE.search(parent):
        return True
    return False


def is_offline_photo_row(row: Mapping[str, Any]) -> bool:
    """Return True if ``row`` represents an offline pre-degraded photo variant."""
    if row.get("photo_degraded") is True or row.get("is_photo") is True:
        return True
    cap = str(row.get("capture", "") or "").strip().lower()
    if cap == "photo":
        return True
    cap_mode = str(row.get("capture_mode", "") or "").strip().lower()
    if cap_mode.startswith("photo"):
        return True
    return is_offline_photo_path(row.get("image", ""))


def get_substrate_mode(row: Mapping[str, Any]) -> str:
    """Extract normalized ``substrate_mode`` from top-level row or nested ``hw_meta``."""
    sm = row.get("substrate_mode")
    if sm is None and isinstance(row.get("hw_meta"), Mapping):
        sm = row["hw_meta"].get("substrate_mode")
    return str(sm or "").strip().lower()


def classify_is_already_aged(row: Mapping[str, Any]) -> bool:
    """Classify whether a sheet already has real or baked-in paper aging.

    - ``False``: clean printed sheets & ``hw_sim``/``synth_hw`` with
      ``substrate_mode == "clean_for_degrade"`` (eligible for FULL ``doc-photo-degrade``).
    - ``True``: real HW archival scans (``real_hw_*``, ``pre_engraved``) and legacy already-aged
      ``hw_sim`` PNGs (eligible for ``camera_only`` phone-photo JIT without double-aging).
    """
    if is_neg_control_row(row):
        return False
    if row.get("is_already_aged") is not None:
        return bool(row["is_already_aged"])
    dom = str(row.get("domain", "") or "").strip().lower()
    if dom in _ARCHIVAL_AGED_DOMAINS:
        return True
    if dom in _SYNTH_HW_DOMAINS:
        return get_substrate_mode(row) != "clean_for_degrade"
    return False


def _strip_photo_stem(path_str: str) -> str:
    stem = Path(path_str).stem
    return _PHOTO_STEM_RE.sub("", stem).lower()


def _norm_abs_str(p: Path) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _wave_root_for_photo_dir(photo_dir: Path) -> Path:
    cur = photo_dir
    if _HEX_SHARD_DIR_RE.match(cur.name):
        cur = cur.parent
    if cur.name.lower() in _LEAF_PHOTO_DIRS:
        return cur.parent
    return cur


def _is_clean_image_file(name: str, full_path: str) -> bool:
    dot = name.rfind(".")
    if dot < 0:
        return False
    ext = name[dot:].lower()
    if ext not in _CLEAN_EXTS_SET:
        return False
    return not is_offline_photo_path(full_path)


def _walk_clean_images(root: Path, *, max_depth: int = 5) -> List[Tuple[str, str, str]]:
    """Fast iterative ``os.scandir`` walk returning ``(full_path, parent_name, stem)`` for clean images."""
    out: List[Tuple[str, str, str]] = []
    if not root.is_dir():
        return out
    stack: List[Tuple[str, int]] = [(str(root), 0)]
    while stack:
        cur_dir, depth = stack.pop()
        parent_name = os.path.basename(cur_dir)
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if depth < max_depth and not _PHOTO_DIR_RE.search(name):
                    stack.append((entry.path, depth + 1))
                continue
            if _is_clean_image_file(name, entry.path):
                stem = name[: name.rfind(".")]
                out.append((entry.path, parent_name, stem))
    return out


class CleanMasterIndex:
    """Fast, deterministic directory- and stem-indexed clean-master resolver.

    Scans sibling/known clean directories and companion clean manifests **once** into in-memory
    lookup maps so resolving tens of thousands of offline ``*_photo.jpg`` rows completes in a few
    seconds instead of issuing hundreds of thousands of per-row ``stat()`` calls.
    """

    def __init__(self) -> None:
        # Per-wave-root maps: wave_root_norm -> {key: clean_path_str}
        self._wave_exact: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_work_ms: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_work_osmd: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_render_style: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_render_norm: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_companion_stem: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._wave_companion_parent_stem: Dict[str, Dict[str, str]] = defaultdict(dict)

        # Global cross-wave unique maps (None sentinel marks ambiguous collisions).
        # Strictly limited to globally unique archival/NIFC/wave-ID stems and explicit extra_clean_roots
        # (never sequential per-shard counters like expd9_000001 or sc_00001).
        self._global_stem: Dict[str, Optional[str]] = {}
        self._global_companion_stem: Dict[str, Optional[str]] = {}
        self._global_companion_bek_prefix: Dict[str, Optional[str]] = {}
        self._global_companion_parent_stem: Dict[str, Optional[str]] = {}

        self._scanned_dirs: Set[str] = set()
        self._scanned_manifests: Set[str] = set()
        self._isfile_cache: Dict[str, bool] = {}

    def is_verified_clean_file(self, path_like: Any) -> Optional[Path]:
        if not path_like:
            return None
        s = str(path_like)
        if is_offline_photo_path(s):
            return None
        key = os.path.normcase(os.path.normpath(s))
        ok = self._isfile_cache.get(key)
        if ok is None:
            ok = os.path.isfile(s)
            self._isfile_cache[key] = ok
        return Path(s) if ok else None

    @staticmethod
    def _put_unique(table: Dict[str, Optional[str]], key: str, val: str) -> None:
        if not key:
            return
        cur = table.get(key)
        if cur is None and key not in table:
            table[key] = val
        elif cur is not None and os.path.normcase(os.path.normpath(cur)) != os.path.normcase(os.path.normpath(val)):
            table[key] = None  # ambiguous across multiple distinct files

    def _index_clean_dir(self, clean_dir: Path, wave_key: Optional[str], *, mode: str = "plain") -> None:
        norm_d = _norm_abs_str(clean_dir)
        tag = f"{mode}:{wave_key or '*'}:{norm_d}"
        if tag in self._scanned_dirs or not clean_dir.is_dir():
            return
        self._scanned_dirs.add(tag)

        max_depth = 0 if mode == "flat" else (4 if mode in ("work_ms", "work_osmd", "renders") else 2)
        for full_path, parent_name, stem in _walk_clean_images(clean_dir, max_depth=max_depth):
            st_low = stem.lower()
            self._isfile_cache[os.path.normcase(os.path.normpath(full_path))] = True

            if mode == "work_ms":
                if not wave_key:
                    continue
                m = _WORK_MS_PAGE_RE.match(st_low)
                if m:
                    sc, pg = m.group(1), int(m.group(2))
                    self._wave_work_ms[wave_key].setdefault(f"{sc}_p{pg:02d}", full_path)
                    self._wave_work_ms[wave_key].setdefault(f"{sc}_p{pg}", full_path)
                elif _WORK_MS_SINGLE_RE.match(st_low):
                    self._wave_work_ms[wave_key].setdefault(f"{st_low}_p01", full_path)
                continue

            if mode == "work_osmd":
                if not wave_key:
                    continue
                m = _WORK_OSMD_SINGLE_RE.match(st_low)
                if m:
                    self._wave_work_osmd[wave_key].setdefault(f"{m.group(1)}_p01", full_path)
                else:
                    m2 = _WORK_OSMD_PAGE_RE.match(st_low)
                    if m2:
                        self._wave_work_osmd[wave_key].setdefault(
                            f"{m2.group(1)}_p{int(m2.group(2)):02d}", full_path
                        )
                continue

            if mode == "renders":
                if wave_key:
                    self._wave_exact[wave_key].setdefault(st_low, full_path)
                m_pg = _RENDER_DASH_PAGE_RE.match(st_low)
                if m_pg and wave_key:
                    base, pg = m_pg.group(1), int(m_pg.group(2))
                    pdir = parent_name.lower()
                    m_s = _RENDER_STYLE_DIR_RE.match(pdir)
                    m_qm = _QM_PREFIX_RE.match(st_low)
                    if m_s and m_qm:
                        self._wave_render_style[wave_key].setdefault(
                            f"{m_qm.group(1)}_{m_s.group(1)}_p{pg:02d}", full_path
                        )
                    norm_base = _NON_ALNUM_RE.sub("", base)
                    if norm_base:
                        self._wave_render_norm[wave_key].setdefault(f"{norm_base}_p{pg:02d}", full_path)
                continue

            # Plain / flat clean directory
            if wave_key:
                self._wave_exact[wave_key].setdefault(st_low, full_path)
            else:
                self._put_unique(self._global_stem, st_low, full_path)

    def _index_companion_manifest(self, manifest_path: Path, wave_key: Optional[str]) -> None:
        norm_m = _norm_abs_str(manifest_path)
        if norm_m in self._scanned_manifests or not manifest_path.is_file():
            return
        self._scanned_manifests.add(norm_m)
        try:
            with manifest_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s or not s.startswith("{"):
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(rec, Mapping):
                        continue
                    if is_offline_photo_row(rec):
                        continue
                    img = str(rec.get("image", "") or "").strip()
                    if not img:
                        continue
                    verified = self.is_verified_clean_file(img)
                    if verified is None:
                        continue
                    img_s = str(verified)
                    st_low = verified.stem.lower()
                    p_st = f"{verified.parent.name.lower()}/{st_low}"
                    if wave_key:
                        self._wave_companion_stem[wave_key].setdefault(st_low, img_s)
                        self._wave_companion_parent_stem[wave_key].setdefault(p_st, img_s)
                    self._put_unique(self._global_companion_stem, st_low, img_s)
                    self._put_unique(self._global_companion_parent_stem, p_st, img_s)

                    # Extract bekern prefix (e.g. wave10_000295_s00.txt -> wave10_000295)
                    beks = rec.get("bekerns")
                    if isinstance(beks, list) and beks:
                        b0_stem = Path(str(beks[0])).stem.lower()
                        b_pref = _BEK_SYS_SUFFIX_RE.sub("", b0_stem)
                        if b_pref and b_pref != b0_stem:
                            self._put_unique(self._global_companion_bek_prefix, b_pref, img_s)
        except OSError:
            return

    @classmethod
    def build_for_rows(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        base_dir: Optional[Path] = None,
        extra_clean_roots: Optional[Sequence[Path]] = None,
    ) -> "CleanMasterIndex":
        idx = cls()
        photo_dirs: Set[Path] = set()
        need_nifc = False
        need_real_hw_companions = False

        for rec in rows:
            if is_neg_control_row(rec) or not is_offline_photo_row(rec):
                continue
            img_raw = str(rec.get("image", "") or "")
            if not img_raw:
                continue
            img_p = Path(img_raw)
            if not img_p.is_absolute() and base_dir is not None:
                img_p = base_dir / img_p
            pdir = img_p.parent
            if _HEX_SHARD_DIR_RE.match(pdir.name):
                pdir = pdir.parent
            photo_dirs.add(pdir)

            low_img = img_raw.replace("\\", "/").lower()
            if "nifc" in low_img:
                need_nifc = True
            dom = str(rec.get("domain", "") or "").strip().lower()
            if dom in _ARCHIVAL_AGED_DOMAINS:
                need_real_hw_companions = True

        # 1. Scan each unique photo directory's own wave root (clean siblings, _work, renders, companion manifests)
        seen_waves: Set[str] = set()
        for pdir in sorted(photo_dirs, key=lambda p: str(p).lower()):
            wave = _wave_root_for_photo_dir(pdir)
            wave_key = _norm_abs_str(wave)
            if wave_key in seen_waves:
                continue
            seen_waves.add(wave_key)

            # Direct non-photo files inside pdir itself (e.g. pages/ containing both clean & _photo)
            if pdir.is_dir() and not _PHOTO_DIR_RE.search(pdir.name):
                idx._index_clean_dir(pdir, wave_key, mode="flat")

            # Clean sibling subdirectories under wave root
            if wave.is_dir():
                for sub_name in (
                    "clean",
                    "clean_pages",
                    "pages_clean",
                    "images_clean",
                    "images",
                    "pages",
                    "photo_in",
                    "clamped_clean",
                ):
                    sub = wave / sub_name
                    if sub.is_dir():
                        idx._index_clean_dir(sub, wave_key, mode="plain")

                renders_dir = wave / "renders"
                if renders_dir.is_dir():
                    idx._index_clean_dir(renders_dir, wave_key, mode="renders")

                work_ms = wave / "_work" / "musescore"
                if work_ms.is_dir():
                    idx._index_clean_dir(work_ms, wave_key, mode="work_ms")

                work_osmd = wave / "_work" / "osmd"
                if work_osmd.is_dir():
                    idx._index_clean_dir(work_osmd, wave_key, mode="work_osmd")

                # Companion clean manifests right inside archival/gold wave roots (e.g. gold_dp, polona, nifc)
                wname_low = wave.name.lower()
                if any(tok in wname_low for tok in ("gold", "polona", "nifc", "real_hw", "real-hw")):
                    try:
                        for jf in sorted(wave.glob("*.jsonl"), key=lambda p: p.name.lower()):
                            try:
                                if jf.stat().st_size <= 5 * 1024 * 1024:
                                    idx._index_companion_manifest(jf, wave_key)
                            except OSError:
                                continue
                    except OSError:
                        pass

        # 2. Scan relevant sibling families under base_dir (discovered dynamically, zero hardcoded drive letters)
        if base_dir is not None and base_dir.is_dir():
            if need_nifc:
                for cand in sorted(base_dir.glob("nifc*"), key=lambda p: p.name.lower()):
                    if cand.is_dir() and not _PHOTO_DIR_RE.search(cand.name):
                        img_sub = cand / "images"
                        if img_sub.is_dir():
                            idx._index_clean_dir(img_sub, None, mode="flat")

            if need_real_hw_companions:
                for glob_pat in ("real-hw-pseudolabels-v4-*", "pre-engraved-pseudolabels-*"):
                    for wdir in sorted(base_dir.glob(glob_pat), key=lambda p: p.name.lower()):
                        if not wdir.is_dir():
                            continue
                        for jf in sorted(wdir.glob("manifest*.jsonl"), key=lambda p: p.name.lower()):
                            if "_65_35" in jf.name.lower():
                                continue
                            idx._index_companion_manifest(jf, None)

        # 3. User-supplied extra clean roots
        for extra in extra_clean_roots or ():
            ep = Path(extra)
            if ep.is_dir():
                idx._index_clean_dir(ep, None, mode="plain")
            elif ep.is_file() and ep.suffix.lower() == ".jsonl":
                idx._index_companion_manifest(ep, None)

        return idx

    def resolve(self, row: Mapping[str, Any], *, base_dir: Optional[Path] = None) -> Optional[Path]:
        img_raw = str(row.get("image", "") or "")
        if not img_raw:
            return None
        img_p = Path(img_raw)
        if not img_p.is_absolute() and base_dir is not None:
            img_p = base_dir / img_p

        pdir = img_p.parent
        if _HEX_SHARD_DIR_RE.match(pdir.name):
            pdir = pdir.parent
        wave_key = _norm_abs_str(_wave_root_for_photo_dir(pdir))

        raw_stem = img_p.stem
        base_stem = _PHOTO_STEM_RE.sub("", raw_stem)
        stem_low = base_stem.lower()

        # Candidate stripped stems in priority order
        cand_stems: List[str] = []
        for s in (
            stem_low,
            _STRIP_HASH_SUFFIX_RE.sub("", stem_low),
            _STRIP_PAGE_VAR_SUFFIX_RE.sub("", stem_low),
            _LEAD_P_PREFIX_RE.sub("", stem_low),
            _LEAD_POL_PREFIX_RE.sub("", stem_low),
        ):
            if s and s not in cand_stems:
                cand_stems.append(s)

        # 1. Wave-scoped exact match (clean_pages / pages_clean / images / photo_in / pages / renders)
        w_exact = self._wave_exact.get(wave_key)
        if w_exact:
            for st in cand_stems:
                hit = w_exact.get(st)
                if hit:
                    v = self.is_verified_clean_file(hit)
                    if v is not None:
                        return v

        # 2. Wave-scoped _work/musescore & _work/osmd match
        w_ms = self._wave_work_ms.get(wave_key)
        if w_ms:
            for st in cand_stems:
                hit = w_ms.get(st)
                if hit:
                    v = self.is_verified_clean_file(hit)
                    if v is not None:
                        return v

        w_osmd = self._wave_work_osmd.get(wave_key)
        if w_osmd:
            prov = row.get("provenance") if isinstance(row.get("provenance"), Mapping) else {}
            n_pages = prov.get("n_pages_in_score")
            if n_pages is None or int(n_pages) == 1:
                for st in cand_stems:
                    hit = w_osmd.get(st)
                    if hit:
                        v = self.is_verified_clean_file(hit)
                        if v is not None:
                            return v

        # 3. Wave-scoped renders/ style & normalized-alnum match (font10x_wave_a, font10x_wave_c)
        w_rs = self._wave_render_style.get(wave_key)
        if w_rs:
            for st in cand_stems:
                hit = w_rs.get(st)
                if hit:
                    v = self.is_verified_clean_file(hit)
                    if v is not None:
                        return v

        w_rn = self._wave_render_norm.get(wave_key)
        if w_rn:
            m_p = _STEM_PAGE_SUFFIX_RE.match(stem_low)
            if m_p:
                norm_k = f"{_NON_ALNUM_RE.sub('', m_p.group(1))}_p{int(m_p.group(2)):02d}"
                hit = w_rn.get(norm_k)
                if hit:
                    v = self.is_verified_clean_file(hit)
                    if v is not None:
                        return v

        # 4. Wave-scoped companion manifest match (gold_dp, polona, nifc)
        w_cs = self._wave_companion_stem.get(wave_key)
        w_cps = self._wave_companion_parent_stem.get(wave_key)
        if w_cs or w_cps:
            for st in cand_stems:
                if w_cs and st in w_cs:
                    v = self.is_verified_clean_file(w_cs[st])
                    if v is not None:
                        return v
            m_gdp = _GOLD_DP_RE.match(stem_low)
            if m_gdp:
                lead = m_gdp.group(1)
                mid = m_gdp.group(2)
                if w_cs and lead in w_cs:
                    v = self.is_verified_clean_file(w_cs[lead])
                    if v is not None:
                        return v
                # e.g. page_014_gold_dp_cornelius-trost-d-b_page_014_7c5eb00a_v1
                if w_cps and mid.endswith("_" + lead):
                    piece = mid[: -(len(lead) + 1)]
                    p_key = f"{piece}/{lead}"
                    if p_key in w_cps:
                        v = self.is_verified_clean_file(w_cps[p_key])
                        if v is not None:
                            return v

        # 5. Global unique stem / companion lookup (cross-wave siblings like nifc_wave1, real-hw waves, extra_clean_roots)
        for st in cand_stems:
            hit = self._global_stem.get(st)
            if hit:
                v = self.is_verified_clean_file(hit)
                if v is not None:
                    return v
            hit = self._global_companion_stem.get(st)
            if hit:
                v = self.is_verified_clean_file(hit)
                if v is not None:
                    return v

        # 6. Companion manifest match by unique per-page bekern prefix (e.g. wave10_000295) or unique archival canvas stem in group tail
        sid = str(row.get("source_id", "") or "").strip().lower()
        if sid:
            hit = self._global_companion_bek_prefix.get(sid)
            if hit:
                v = self.is_verified_clean_file(hit)
                if v is not None:
                    return v

        grp = str(row.get("group", "") or "").strip().lower()
        if grp and "__" in grp:
            grp_tail = grp.rsplit("__", 1)[-1]
            hit = self._global_companion_stem.get(grp_tail)
            if hit:
                v = self.is_verified_clean_file(hit)
                if v is not None:
                    return v

        return None


def resolve_clean_source_path(
    row: Mapping[str, Any],
    *,
    check_disk: bool = True,
    base_dir: Optional[Path] = None,
    index: Optional[CleanMasterIndex] = None,
) -> Optional[Path]:
    """Resolve a clean master image path for an offline photo row, if available."""
    for key in ("clean_image", "orig_path"):
        val = row.get(key)
        if not val:
            continue
        cand = Path(str(val))
        if not cand.is_absolute() and base_dir is not None:
            cand = base_dir / cand
        if is_offline_photo_path(cand):
            continue
        if not check_disk:
            return cand
        if index is not None:
            v = index.is_verified_clean_file(cand)
            if v is not None:
                return v
        elif cand.is_file():
            return cand

    if not check_disk:
        return None

    if index is not None:
        return index.resolve(row, base_dir=base_dir)

    img_raw = str(row.get("image", "") or "")
    if not img_raw:
        return None
    img_p = Path(img_raw)
    if not img_p.is_absolute() and base_dir is not None:
        img_p = base_dir / img_p
    clean_stem = _PHOTO_STEM_RE.sub("", img_p.stem)
    if not clean_stem or clean_stem == img_p.stem:
        return None

    parent = img_p.parent
    pname = parent.name.lower()
    cand_dirs: List[Path] = [parent]
    if pname in _LEAF_PHOTO_DIRS:
        gp = parent.parent
        mapped = pname.replace("_photo", "").replace("photo_variants", "pages").replace("photo_pages", "pages")
        for sub in (mapped, "images", "pages", "clean", "clean_pages", "images_clean", "pages_clean", "photo_in"):
            d = gp / sub
            if d not in cand_dirs:
                cand_dirs.append(d)
        if gp not in cand_dirs:
            cand_dirs.append(gp)

    for d in cand_dirs:
        if not d.is_dir():
            continue
        for ext in _CLEAN_EXTS:
            c = d / f"{clean_stem}{ext}"
            if c.is_file() and not is_offline_photo_path(c):
                return c
    return None


def sheet_dedup_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Compute a canonical sheet identity key pairing clean & offline-photo rows of the same sheet."""
    bsha = str(row.get("bekern_sha256", "") or "").strip().lower()
    if bsha:
        return ("bsha", bsha)
    bekerns = row.get("bekerns")
    if isinstance(bekerns, (list, tuple)) and len(bekerns) > 0:
        norm_beks = tuple(str(b).replace("\\", "/").lower() for b in bekerns)
        return ("bekerns", norm_beks)
    clean_img = str(row.get("clean_image", "") or "").strip()
    if clean_img:
        return ("clean_image", clean_img.replace("\\", "/").lower())
    dom = str(row.get("domain", "") or "").strip().lower()
    img = str(row.get("image", "") or "")
    return ("stem", dom, _strip_photo_stem(img))


def _post_resolve_dedup_key(row: Mapping[str, Any]) -> Tuple[str, str]:
    """Post-resolution identity key ``(normalized_clean_image, bekern_sha256)``."""
    img = str(row.get("image", "") or "").strip()
    norm_img = os.path.normcase(os.path.normpath(img)).replace("\\", "/") if img else ""
    bsha = str(row.get("bekern_sha256", "") or "").strip().lower()
    return (norm_img, bsha)


def clean_manifest_rows_for_jit(
    rows: Sequence[Mapping[str, Any]],
    *,
    check_disk: bool = True,
    base_dir: Optional[Path] = None,
    extra_clean_roots: Optional[Sequence[Path]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collapse offline photo duplicates and annotate rows for domain-aware JIT degradation.

    Returns ``(cleaned_rows, summary_dict)``.
    """
    rows_before = len(rows)
    offline_photo_rows_before = 0
    per_domain_before: Counter[str] = Counter()
    per_domain_after: Counter[str] = Counter()
    per_domain_photo_dropped: Counter[str] = Counter()
    per_domain_reverted: Counter[str] = Counter()
    per_domain_orphan: Counter[str] = Counter()
    per_domain_jit_full: Counter[str] = Counter()
    per_domain_jit_cam: Counter[str] = Counter()

    master_index: Optional[CleanMasterIndex] = (
        CleanMasterIndex.build_for_rows(rows, base_dir=base_dir, extra_clean_roots=extra_clean_roots)
        if check_disk
        else None
    )

    neg_rows: List[Dict[str, Any]] = []
    # Preserve deterministic insertion order across sheet groups
    groups: Dict[Tuple[Any, ...], List[Tuple[int, Dict[str, Any], bool]]] = defaultdict(list)

    for idx, raw in enumerate(rows):
        rec = dict(raw)
        dom = str(rec.get("domain", "") or "").strip().lower() or "unknown"
        per_domain_before[dom] += 1
        if is_neg_control_row(rec):
            rec["jit_eligible"] = False
            rec["is_already_aged"] = False
            neg_rows.append(rec)
            continue
        is_ph = is_offline_photo_row(rec)
        if is_ph:
            offline_photo_rows_before += 1
        key = sheet_dedup_key(rec)
        groups[key].append((idx, rec, is_ph))

    # Candidate rows before post-resolution (clean_image, bekern_sha256) dedup:
    # each entry is (rec, dom, origin) where origin in {"clean", "reverted", "orphan"}
    candidates: List[Tuple[Dict[str, Any], str, str]] = []
    photo_dups_dropped = 0
    photo_reverted_to_clean = 0
    orphan_photo_kept = 0
    jit_full_count = 0
    jit_cam_count = 0

    for _key, items in groups.items():
        cleans = [(i, r) for (i, r, is_ph) in items if not is_ph]
        photos = [(i, r) for (i, r, is_ph) in items if is_ph]

        if cleans:
            # Keep 1 unique clean row per sheet (first clean row wins; collapse all photo duplicates)
            _, keep_rec = cleans[0]
            dom = str(keep_rec.get("domain", "") or "").strip().lower() or "unknown"
            aged = classify_is_already_aged(keep_rec)
            keep_rec["jit_eligible"] = True
            keep_rec["is_already_aged"] = aged
            candidates.append((keep_rec, dom, "clean"))

            dropped_ph = len(photos)
            if dropped_ph > 0:
                photo_dups_dropped += dropped_ph
                per_domain_photo_dropped[dom] += dropped_ph
            continue

        # No clean sibling in manifest: check if any photo row resolves to a clean master
        _, first_ph = photos[0]
        dom = str(first_ph.get("domain", "") or "").strip().lower() or "unknown"
        clean_src: Optional[Path] = None
        chosen_rec = first_ph
        for _, cand_rec in photos:
            resolved = resolve_clean_source_path(
                cand_rec,
                check_disk=check_disk,
                base_dir=base_dir,
                index=master_index,
            )
            if resolved is not None:
                clean_src = resolved
                chosen_rec = cand_rec
                break

        if clean_src is not None:
            orig_photo_img = str(chosen_rec.get("image", ""))
            chosen_rec["image"] = str(clean_src)
            chosen_rec["capture"] = "clean"
            if "capture_mode" in chosen_rec:
                chosen_rec["capture_mode"] = "clean"
            if "is_photo" in chosen_rec:
                chosen_rec["is_photo"] = False
            if "photo_degraded" in chosen_rec:
                chosen_rec["photo_degraded"] = False
            chosen_rec["replaced_offline_photo"] = orig_photo_img
            aged = classify_is_already_aged(chosen_rec)
            chosen_rec["jit_eligible"] = True
            chosen_rec["is_already_aged"] = aged
            candidates.append((chosen_rec, dom, "reverted"))
            if len(photos) > 1:
                extra_dropped = len(photos) - 1
                photo_dups_dropped += extra_dropped
                per_domain_photo_dropped[dom] += extra_dropped
        else:
            # Orphan offline photo (no clean master anywhere): keep 1 row with jit_eligible=False
            chosen_rec["jit_eligible"] = False
            chosen_rec["is_already_aged"] = True
            candidates.append((chosen_rec, dom, "orphan"))
            if len(photos) > 1:
                extra_dropped = len(photos) - 1
                photo_dups_dropped += extra_dropped
                per_domain_photo_dropped[dom] += extra_dropped

    # Post-resolution deduplication by (normalized clean_image, bekern_sha256):
    # ensures every unique clean sheet appears ONCE even if a clean row & reverted photo row had
    # different pre-resolution keys (e.g. different sidecar bekern paths or missing bekern_sha256).
    deduped_slots: List[Tuple[Dict[str, Any], str, str]] = []
    seen_post_key: Dict[Tuple[str, str], int] = {}
    for rec, dom, origin in candidates:
        pkey = _post_resolve_dedup_key(rec)
        if pkey[0]:
            prev_idx = seen_post_key.get(pkey)
            if prev_idx is not None:
                prev_rec, prev_dom, prev_origin = deduped_slots[prev_idx]
                if prev_origin == "reverted" and origin == "clean":
                    # Prefer native clean row over reverted photo row
                    deduped_slots[prev_idx] = (rec, dom, "clean")
                    photo_dups_dropped += 1
                    per_domain_photo_dropped[prev_dom] += 1
                else:
                    photo_dups_dropped += 1
                    per_domain_photo_dropped[dom] += 1
                continue
            seen_post_key[pkey] = len(deduped_slots)
        deduped_slots.append((rec, dom, origin))

    cleaned: List[Dict[str, Any]] = []
    for rec, dom, origin in deduped_slots:
        cleaned.append(rec)
        per_domain_after[dom] += 1
        if origin == "orphan":
            orphan_photo_kept += 1
            per_domain_orphan[dom] += 1
        else:
            if origin == "reverted":
                photo_reverted_to_clean += 1
                per_domain_reverted[dom] += 1
            if rec.get("is_already_aged"):
                jit_cam_count += 1
                per_domain_jit_cam[dom] += 1
            else:
                jit_full_count += 1
                per_domain_jit_full[dom] += 1

    # Append neg_control rows untouched
    for nr in neg_rows:
        dom = str(nr.get("domain", "") or "").strip().lower() or "neg_control"
        per_domain_after[dom] += 1
        cleaned.append(nr)

    all_doms = sorted(set(per_domain_before.keys()) | set(per_domain_after.keys()))
    per_domain_summary = {
        d: {
            "rows_before": int(per_domain_before[d]),
            "rows_after": int(per_domain_after[d]),
            "offline_photo_duplicates_dropped": int(per_domain_photo_dropped[d]),
            "reverted_to_clean": int(per_domain_reverted[d]),
            "orphan_offline_photo_kept": int(per_domain_orphan[d]),
            "jit_full": int(per_domain_jit_full[d]),
            "jit_camera_only": int(per_domain_jit_cam[d]),
        }
        for d in all_doms
    }

    summary: Dict[str, Any] = {
        "rows_before": int(rows_before),
        "rows_after": int(len(cleaned)),
        "unique_sheets_after": int(len(cleaned)),
        "offline_photo_rows_before": int(offline_photo_rows_before),
        "offline_photo_duplicates_dropped": int(photo_dups_dropped),
        "offline_photo_rows_reverted_to_clean": int(photo_reverted_to_clean),
        "orphan_offline_photo_rows_kept": int(orphan_photo_kept),
        "jit_eligible_rows": int(jit_full_count + jit_cam_count),
        "jit_full_rows": int(jit_full_count),
        "jit_camera_only_rows": int(jit_cam_count),
        "neg_control_rows": int(len(neg_rows)),
        "per_domain": per_domain_summary,
    }
    return cleaned, summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collapse offline *_photo.jpg manifest rows back to unique clean/source sheets for JIT degradation."
    )
    p.add_argument("--input", required=True, type=Path, help="Input training JSONL manifest path.")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output cleaned JIT JSONL manifest path (omit or pass --dry-run to inspect stats only).",
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary report.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Compute and print summary stats without writing the cleaned JSONL.",
    )
    p.add_argument(
        "--no-check-disk",
        dest="check_disk",
        action="store_false",
        default=True,
        help="Do not stat disk paths when resolving clean_image/orig_path/sibling clean files.",
    )
    p.add_argument(
        "--extra-clean-roots",
        type=Path,
        nargs="*",
        default=None,
        help="Optional extra clean image directories or companion clean JSONL manifests to index.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    inp: Path = args.input
    if not inp.is_file():
        raise FileNotFoundError(f"Input manifest not found: {inp}")

    rows: List[Dict[str, Any]] = []
    with inp.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    cleaned, summary = clean_manifest_rows_for_jit(
        rows,
        check_disk=bool(args.check_disk),
        base_dir=inp.resolve().parent,
        extra_clean_roots=args.extra_clean_roots,
    )
    summary["input"] = str(inp)
    if args.output and not args.dry_run:
        out_p: Path = args.output
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for rec in cleaned:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_p.replace(out_p)
        summary["output"] = str(out_p)

    if args.summary_json:
        sp: Path = args.summary_json
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
