#!/usr/bin/env python3
"""Cross-Corpus GOLD Harvest: MegaCorpus-UnlabeledHW (17.5k+) + hw-corpus-20c21c + intl_hw + archives_pd
x MegaCorpus-Digital (97.7k works), verified 100% model-free via Verovio + resvg_py Stage-3 + Book-Propagate.

100% CPU, ZERO GPU usage, ZERO writes to C:.
Output: `D:\\tmp\\megacorpus_gold_harvest\\`
"""
from __future__ import annotations

import os
import pathlib

if os.name == "nt" and pathlib.Path("D:/").exists():
    _TMP_DIR = r"D:\tmp\megacorpus_gold_harvest\tmp"
    os.environ["TEMP"] = _TMP_DIR
    os.environ["TMP"] = _TMP_DIR
    os.environ["TMPDIR"] = _TMP_DIR
    try:
        os.makedirs(_TMP_DIR, exist_ok=True)
    except OSError:
        pass

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
for _p in (SCRIPTS_DIR, MVD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_interior_shingle_index as bisi  # type: ignore
import promote_exp_u01_interior_gold as p01  # type: ignore

DEFAULT_DIGITAL_MANIFEST = pathlib.Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\megacorpus_gold_harvest")
EXISTING_U01_PROMOTED = pathlib.Path(r"D:\tmp\exp_u01_interior_gold_promoted\manifest.jsonl")
V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

HW_MANIFESTS: List[Tuple[str, pathlib.Path, str]] = [
    ("mega_unlabeled_hw", pathlib.Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl"), "image"),
    ("hw_corpus_20c21c", pathlib.Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl"), "image_path"),
    ("unlabeled_intl_hw", pathlib.Path(r"D:\tmp\unlabeled-10k-real\intl_hw\manifest.jsonl"), "image_path"),
    ("archives_pd_gold", pathlib.Path(r"D:\tmp\hw-corpus-50k\archives_pd_gold_candidates.jsonl"), "image_path"),
]

BANNED_POETS = ("lc6245973", "lc6198815", "lc6990723")
QUARANTINE_SUBS = (
    "gallica", "bnf.fr", "btv1b", "debussy-omr", "cvc-muscima",
    "corpus10x-nc", "openewld", "doremi", "cc-by-nc", "cc-by-3.0", "mozart-k458",
)
ALLOWED_LIC_SUBS = ("cc0", "pdm", "public domain", "cc-by-4", "cc-by 4", "mit", "apache", "bsd")

KNOWN_SURNAMES = (
    "bach", "beethoven", "mozart", "chopin", "schubert", "schumann", "brahms",
    "mendelssohn", "hensel", "haydn", "handel", "haendel", "vivaldi", "liszt",
    "debussy", "ravel", "dvorak", "mahler", "paderewski", "moniuszko", "spohr",
    "vieuxtemps", "cornelius", "faure", "grieg", "tchaikovsky", "scriabin", "satie",
    "bartok", "scarlatti", "telemann", "purcell", "corelli",
    "rachmaninoff", "rachmaninov", "elgar", "verdi", "puccini",
    "rossini", "donizetti", "bellini", "wagner", "strauss", "bruckner", "franck",
    "berlioz", "bizet", "saint-saens", "massenet", "albeniz", "granados", "tarnowski",
    "szymanowski", "karlowicz", "noskowski", "wieniawski", "paganini", "czerny",
    "clementi", "hummel", "weber", "reger", "wolf", "smetana", "janacek", "nielsen",
    "buxtehude", "pachelbel", "couperin", "rameau", "gluck", "pergolesi", "boccherini",
)

# Strictly excluded post-1950 composers (EU life+70 commercial-clean gate: death_year <= 1950)
POST_1950_COMPOSERS = frozenset({
    "stravinsky", "sibelius", "prokofiev", "copland", "schoenberg", "schonberg",
    "shostakovich", "britten", "messiaen", "poulenc", "hindemith", "honegger",
    "milhaud", "barber", "bernstein", "kodaly", "enescu", "martinu", "orff",
    "khachaturian", "kabalevsky", "ligeti", "boulez", "stockhausen", "cage",
    "piazzolla", "villa-lobos", "vaughan williams", "ira gershwin",
})

_DEATH_SPAN_RE = re.compile(r"\b(\d{4})\s*[-–—]\s*(\d{4})\b")


def _extract_death_year(rec: Dict[str, Any]) -> Optional[int]:
    for key in ("composer_death_year", "death_year"):
        val = rec.get(key)
        if val is not None and str(val).strip().isdigit():
            return int(str(val).strip())
    comp_txt = f"{rec.get('composer') or ''} {rec.get('creator') or ''}"
    m = _DEATH_SPAN_RE.search(comp_txt)
    if m:
        return int(m.group(2))
    return None


def _write_atomic_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def is_commercial_clean_composer_ok(comp_sn: str, rec: Dict[str, Any]) -> bool:
    sn = (comp_sn or "").strip().lower()
    if sn in POST_1950_COMPOSERS:
        return False
    comp_low = _strip_accents(f"{rec.get('composer') or ''} {rec.get('creator') or ''}").lower()
    if any(re.search(rf"\b{re.escape(bad)}\b", comp_low) for bad in POST_1950_COMPOSERS):
        return False
    dy = _extract_death_year(rec)
    if dy is None:
        is_anon = (
            sn in ("anon", "anonim", "anonymous", "anonym", "anonymus")
            or sn.startswith("anon")
            or bool(re.search(r"\b(?:anon|anonim|anonymous|anonym|anonymus)\b", comp_low))
        )
        return is_anon
    return dy <= 1950


def is_hw_row_commercial_clean(
    r: Dict[str, Any],
    img_s: str,
    existing_imgs: Set[str],
    bl_set: Set[str],
) -> bool:
    if r.get("synthetic") is True:
        return False
    if r.get("commercial_use_allowed") is False:
        return False
    lic_s = str(r.get("license_spdx") or r.get("license") or "").strip().lower()
    if not lic_s:
        return False
    if not any(ok in lic_s for ok in ALLOWED_LIC_SUBS):
        return False
    if any(bad in lic_s for bad in ("nc", "by-sa", "by-nd", "3.0", "copyright", "restricted")):
        return False
    low = img_s.lower()
    if low in existing_imgs:
        return False
    meta_low = (
        f"{img_s} {r.get('source_url') or ''} {r.get('title') or ''} {r.get('work_id') or ''}"
    ).lower()
    if (
        any(b in meta_low for b in BANNED_POETS)
        or any(q in meta_low for q in QUARANTINE_SUBS)
        or any(b in meta_low for b in bl_set)
    ):
        return False
    return True

GENERIC_TITLE_WORDS = frozenset({
    "the", "and", "for", "with", "from", "von", "der", "die", "das", "und", "mit",
    "les", "des", "pour", "sur", "dans", "une", "del", "della", "con", "per",
    "sonata", "sonate", "concerto", "konzert", "symphony", "symphonie", "sinfonie",
    "prelude", "praludium", "etude", "etuden", "nocturne", "mazurka", "mazurki",
    "waltz", "valse", "walzer", "polonaise", "fugue", "fuge", "fuga", "fantasia",
    "fantasie", "fantazja", "impromptu", "scherzo", "ballade", "rondo", "variation",
    "variations", "variationen", "lieder", "lied", "songs", "song", "gesange",
    "quartet", "quartett", "quintet", "trio", "duo", "duet", "mass", "messe", "missa",
    "piano", "fortepian", "klavier", "violin", "violine", "cello", "organ", "orgel",
    "voice", "gesang", "choir", "chor", "strings", "orchestra", "major", "minor",
    "dur", "moll", "majeur", "mineur", "flat", "sharp", "allegro", "andante", "adagio",
    "presto", "largo", "moderato", "book", "heft", "band", "part", "teil", "movement",
    "arrangement", "arr", "score", "partitur", "edition", "ausgabe", "nr", "no", "op",
})

CATALOG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("bwv", re.compile(r"\bbwv\.?\s*(\d{1,4}[a-z]?)\b", re.I)),
    ("kv", re.compile(r"\b(?:kv|k\.?v\.?|k\.)\s*(\d{1,3}[a-z]?)\b", re.I)),
    ("hob", re.compile(r"\bhob\.?\s*([ivx]+:\s*\d+[a-z]?)\b", re.I)),
    ("woo", re.compile(r"\bwoo\.?\s*(\d{1,3})\b", re.I)),
    ("hwv", re.compile(r"\bhwv\.?\s*(\d{1,3}[a-z]?)\b", re.I)),
    ("twv", re.compile(r"\btwv\.?\s*(\d+:[a-z0-9]+)\b", re.I)),
    ("rv", re.compile(r"\brv\.?\s*(\d{1,3})\b", re.I)),
    ("d", re.compile(r"\bd\.?\s*(\d{3,4})\b", re.I)),
    ("op", re.compile(r"\bop\.?\s*(\d{1,3})(?:\s*(?:no\.?|nr\.?|n\.?)\s*(\d{1,2}))?\b", re.I)),
]


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def extract_composer_surname(raw_comp: str, title: str = "") -> str:
    s = _strip_accents(f"{raw_comp} {title}").lower()
    for sn in KNOWN_SURNAMES:
        if re.search(rf"\b{re.escape(sn)}\b", s):
            return "handel" if sn == "haendel" else ("rachmaninoff" if sn == "rachmaninov" else sn)
    # Fallback: first token before comma in raw_comp
    rc = _strip_accents(str(raw_comp or "")).strip().lower()
    if "," in rc:
        tok = re.sub(r"[^a-z]", "", rc.split(",")[0].split()[0] if rc.split(",")[0].split() else "")
        if len(tok) >= 4 and tok not in ("unknown", "anonim", "anonymous", "various"):
            return tok
    return ""


def extract_catalog_keys(text: str) -> List[str]:
    s = _strip_accents(text)
    keys: List[str] = []
    for prefix, pat in CATALOG_PATTERNS:
        for m in pat.finditer(s):
            if prefix == "op":
                op_n = m.group(1).lstrip("0") or "0"
                no_n = (m.group(2) or "").lstrip("0")
                if no_n:
                    keys.append(f"op:{op_n}:no:{no_n}")
                keys.append(f"op:{op_n}")
            else:
                val = re.sub(r"\s+", "", m.group(1).lower()).lstrip("0") or "0"
                keys.append(f"{prefix}:{val}")
    return list(dict.fromkeys(keys))


def extract_distinctive_title_tokens(title: str) -> Set[str]:
    s = _strip_accents(title).lower()
    toks = [t for t in re.findall(r"[a-z]{4,}", s) if t not in GENERIC_TITLE_WORDS]
    return set(toks)


def _load_blocklists() -> Tuple[Set[str], Set[str]]:
    bl_set: Set[str] = set()
    if V03_BLOCKLIST.is_file():
        d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
        for k in ("work_ids", "normalized_titles", "source_sha256s", "image_sha256s"):
            for x in d.get(k) or []:
                if len(str(x)) >= 6:
                    bl_set.add(str(x).strip().lower())
    existing_imgs: Set[str] = set()
    if EXISTING_U01_PROMOTED.is_file():
        for l in EXISTING_U01_PROMOTED.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("source_image_orig"):
                    existing_imgs.add(str(r["source_image_orig"]).lower())
                if r.get("image"):
                    existing_imgs.add(str(r["image"]).lower())
    return bl_set, existing_imgs


def _verify_manuscript_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Scan up to 6 opening folios of a matched manuscript for Stage-3 lock, then Book-Propagate."""
    ms_id = job["manuscript_id"]
    folios: List[str] = job["folios"]
    dig = job["digital"]
    out_dir = pathlib.Path(job["out_dir"])
    max_pages_per_work = int(job["max_pages_per_work"])
    xml_p = pathlib.Path(job["xml_path"])
    if not xml_p.is_file():
        return {"ok": False, "reason": "xml_extract_fail", "ms_id": ms_id}

    n_staves_dig, n_meas_dig = bisi.parse_musicxml_bytes(xml_p.read_bytes()), 0
    if not n_staves_dig:
        return {"ok": False, "reason": "empty_digital_xml", "ms_id": ms_id}
    n_st = len(n_staves_dig)
    n_meas = max((m for notes in n_staves_dig.values() for (_, _, m) in notes), default=0)
    if n_st <= 0 or n_meas < 4:
        return {"ok": False, "reason": "too_short_digital", "ms_id": ms_id}

    promoted: List[Dict[str, Any]] = []
    anchor_pos = -1
    cur_m_start = 1

    # Scan up to first 6 folios to skip title/cover/blank pages and lock opening music page (m_anchor=1)
    for idx_f, img_s in enumerate(folios[:6]):
        sub_job = {
            "stem": f"mc_{job['job_idx']:04d}_f{idx_f:02d}",
            "image": img_s,
            "xml_path": str(xml_p),
            "n_staves_digital": n_st,
            "n_meas_digital": n_meas,
            "m_anchor": 1,
            "is_book_prop": False,
            "out_dir": str(out_dir),
            "work_id": dig["work_id"],
            "composer": dig["composer"],
            "title": dig["title"],
            "era": dig["era"],
            "source": dig["source"],
            "manuscript_id": ms_id,
        }
        res = p01._align_single_page_worker(sub_job)
        if res.get("ok"):
            row = res["row"]
            row["generator"] = "megacorpus_gold_harvest@1.0"
            row["alignment_mode"] = "megacorp_opening_gold"
            row["match_reason"] = job["match_reason"]
            row["hw_corpus"] = job["hw_corpus"]
            promoted.append(row)
            anchor_pos = idx_f
            cur_m_start = int(res["m_end"]) + 1
            break

    if anchor_pos < 0:
        return {"ok": False, "reason": "no_opening_lock", "ms_id": ms_id}

    # Book-Propagate forward across subsequent folios of this manuscript!
    for hop in range(1, max_pages_per_work):
        pos = anchor_pos + hop
        if pos >= len(folios) or cur_m_start > n_meas:
            break
        nxt_img = folios[pos]
        bp_job = {
            "stem": f"mc_{job['job_idx']:04d}_bp{hop:02d}",
            "image": nxt_img,
            "xml_path": str(xml_p),
            "n_staves_digital": n_st,
            "n_meas_digital": n_meas,
            "m_anchor": cur_m_start,
            "is_book_prop": True,
            "out_dir": str(out_dir),
            "work_id": dig["work_id"],
            "composer": dig["composer"],
            "title": dig["title"],
            "era": dig["era"],
            "source": dig["source"],
            "manuscript_id": ms_id,
        }
        res = p01._align_single_page_worker(bp_job)
        if res.get("ok"):
            row = res["row"]
            row["generator"] = "megacorpus_gold_harvest@1.0"
            row["alignment_mode"] = "megacorp_book_prop"
            row["match_reason"] = job["match_reason"]
            row["hw_corpus"] = job["hw_corpus"]
            promoted.append(row)
            cur_m_start = int(res["m_end"]) + 1
        else:
            break

    return {"ok": True, "rows": promoted, "ms_id": ms_id}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-Corpus GOLD Harvest on MegaCorpus-UnlabeledHW x MegaCorpus-Digital.")
    ap.add_argument("--digital-manifest", type=pathlib.Path, default=DEFAULT_DIGITAL_MANIFEST)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-manuscripts-verify", type=int, default=160)
    ap.add_argument("--max-pages-per-work", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bl_set, existing_imgs = _load_blocklists()

    # Step 1a: Index all 97.7k digital works by (composer, catalog_key) & (composer, title_tok)
    by_comp_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    by_comp_tok: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    n_dig = 0
    with args.digital_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fmt = str(r.get("format") or "").lower()
            if fmt not in ("mxl", "musicxml", "xml", "krn"):
                continue
            lic_s = str(r.get("license_spdx") or r.get("license") or "").lower()
            if not any(ok in lic_s for ok in ALLOWED_LIC_SUBS) or "nc" in lic_s or "3.0" in lic_s:
                continue
            low = f"{r.get('work_id','')} {r.get('title','')} {r.get('path','')} {r.get('source','')}".lower()
            if any(b in low for b in BANNED_POETS) or any(q in low for q in QUARANTINE_SUBS) or any(b in low for b in bl_set):
                continue
            comp = extract_composer_surname(
                str(r.get("composer") or ""),
                f"{r.get('title') or ''} {pathlib.Path(str(r.get('path') or '')).stem}",
            )
            if not comp or not is_commercial_clean_composer_ok(comp, r):
                continue
            n_dig += 1
            title = str(r.get("title") or "")
            rec = {
                "work_id": str(r.get("work_id") or ""),
                "composer": str(r.get("composer") or comp),
                "composer_sn": comp,
                "title": title,
                "era": str(r.get("era") or "19c"),
                "source": str(r.get("source") or "mega_digital"),
                "format": fmt,
                "path": str(r.get("path") or ""),
                "title_toks": extract_distinctive_title_tokens(title),
                "cat_keys": extract_catalog_keys(f"{title} {pathlib.Path(str(r.get('path',''))).stem}"),
            }
            for ck in rec["cat_keys"]:
                if len(by_comp_cat[(comp, ck)]) < 8:
                    by_comp_cat[(comp, ck)].append(rec)
            for tk in rec["title_toks"]:
                if len(by_comp_tok[(comp, tk)]) < 40:
                    by_comp_tok[(comp, tk)].append(rec)

    print(f"[INDEX] Indexed {n_dig:,} commercial-clean digital scores ({len(by_comp_cat):,} composer+catalog keys) in {time.time()-t0:.1f}s", flush=True)

    # Step 1b: Group all HW pages by manuscript_id and cross-match against digital index
    ms_groups: Dict[str, Dict[str, Any]] = {}
    total_hw_pages = 0
    for corpus_tag, mp, img_key in HW_MANIFESTS:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img_s = str(r.get(img_key) or r.get("image") or r.get("image_path") or "").strip()
                if not img_s:
                    continue
                if not is_hw_row_commercial_clean(r, img_s, existing_imgs, bl_set):
                    continue
                if not pathlib.Path(img_s).is_file():
                    continue
                total_hw_pages += 1
                stem = pathlib.Path(img_s).stem
                ms_id = str(r.get("work_id") or r.get("item_id") or "").strip()
                if not ms_id or ms_id in ("p", "pages"):
                    ms_id = re.sub(r"[_-](?:f|p|c|page|folio)?\d+$", "", stem, flags=re.I)
                ms_key = f"{corpus_tag}::{ms_id}"
                if ms_key not in ms_groups:
                    ms_groups[ms_key] = {
                        "manuscript_id": ms_id,
                        "hw_corpus": corpus_tag,
                        "composer_raw": str(r.get("composer") or r.get("creator") or ""),
                        "composer": str(r.get("composer") or r.get("creator") or ""),
                        "composer_death_year": r.get("composer_death_year") if r.get("composer_death_year") is not None else r.get("death_year"),
                        "title": str(r.get("title") or ""),
                        "era": str(r.get("era") or "unknown"),
                        "folios": [],
                    }
                ms_groups[ms_key]["folios"].append(img_s)

    print(f"[HW-LOAD] Loaded {total_hw_pages:,} commercial-clean HW pages across {len(ms_groups):,} manuscripts.", flush=True)

    # Cross-match manuscripts -> digital works
    matched_jobs: List[Dict[str, Any]] = []
    match_stats: collections.Counter = collections.Counter()
    seen_work_ids_count: collections.Counter = collections.Counter()

    for ms_key, mg in ms_groups.items():
        comp = extract_composer_surname(mg["composer_raw"], mg["title"])
        if not comp or not is_commercial_clean_composer_ok(comp, mg):
            continue
        cats = extract_catalog_keys(mg["title"])
        best_dig = None
        match_reason = ""

        # Priority 1: Exact (composer, catalog_key) match (preferring specific op:X:no:Y / bwv / kv / d)
        for ck in cats:
            cands = by_comp_cat.get((comp, ck))
            if cands:
                # Prefer mxl/musicxml over krn
                cands_sorted = sorted(cands, key=lambda d: (d["format"] in ("mxl", "musicxml"), -seen_work_ids_count[d["work_id"]]), reverse=True)
                best_dig = cands_sorted[0]
                match_reason = f"cat:{comp}:{ck}"
                break

        # Priority 2: Distinctive title overlap (>= 2 shared non-generic words & Jaccard >= 0.55)
        if best_dig is None:
            htoks = extract_distinctive_title_tokens(mg["title"])
            if len(htoks) >= 2:
                cand_hits: Dict[str, Tuple[float, Dict[str, Any]]] = {}
                for tk in htoks:
                    for d in by_comp_tok.get((comp, tk), []):
                        dt = d["title_toks"]
                        inter = len(htoks & dt)
                        if inter >= 2:
                            jac = inter / float(len(htoks | dt))
                            if jac >= 0.55 and (d["work_id"] not in cand_hits or jac > cand_hits[d["work_id"]][0]):
                                cand_hits[d["work_id"]] = (jac, d)
                if cand_hits:
                    best_jac, best_dig = max(cand_hits.values(), key=lambda x: x[0])
                    match_reason = f"title:{comp}:jac={best_jac:.2f}"

        if best_dig is not None:
            # Concentration guard: cap at 2 manuscripts per digital work_id
            if seen_work_ids_count[best_dig["work_id"]] >= 2:
                continue
            seen_work_ids_count[best_dig["work_id"]] += 1
            match_stats[mg["hw_corpus"]] += 1
            match_stats[f"era:{best_dig['era']}"] += 1
            folios_sorted = sorted(mg["folios"])
            matched_jobs.append({
                "job_idx": len(matched_jobs),
                "manuscript_id": mg["manuscript_id"],
                "hw_corpus": mg["hw_corpus"],
                "folios": folios_sorted,
                "n_folios": len(folios_sorted),
                "match_reason": match_reason,
                "digital": {k: v for k, v in best_dig.items() if k not in ("title_toks", "cat_keys")},
                "out_dir": str(args.out_dir),
                "max_pages_per_work": args.max_pages_per_work,
            })

    # Prioritize 19c/20c_21c + exact catalog matches + multi-folio manuscripts
    matched_jobs.sort(
        key=lambda j: (
            j["digital"]["era"] in ("19c", "20c_21c"),
            j["match_reason"].startswith("cat:"),
            j["n_folios"] >= 2,
            j["digital"]["format"] in ("mxl", "musicxml"),
        ),
        reverse=True,
    )
    _write_atomic_text(
        args.out_dir / "cross_corpus_matches.jsonl",
        "\n".join(json.dumps(j, ensure_ascii=False) for j in matched_jobs) + ("\n" if matched_jobs else ""),
    )
    print(f"[MATCH] Found {len(matched_jobs)} matched manuscripts ({sum(j['n_folios'] for j in matched_jobs):,} total folios) | stats={dict(match_stats)}", flush=True)

    # Step 2: Pre-extract unique digital XMLs (avoids Windows multi-process file-lock race!)
    xml_cache = args.out_dir / "_xml_cache"
    to_verify_raw = matched_jobs[: args.max_manuscripts_verify]
    to_verify: List[Dict[str, Any]] = []
    for j in to_verify_raw:
        dig = j["digital"]
        xp = p01._extract_musicxml_to_file(pathlib.Path(dig["path"]), dig["format"], xml_cache)
        if xp is not None:
            j["xml_path"] = str(xp)
            to_verify.append(j)
    print(f"[STAGE-3] Verifying top {len(to_verify)} matched manuscripts ({args.workers} CPU workers)...", flush=True)
    promoted_clean: List[Dict[str, Any]] = []
    ver_errs: collections.Counter = collections.Counter()
    locked_ms = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_verify_manuscript_worker, j) for j in to_verify]
        for done_i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as exc:
                ver_errs[f"exc:{type(exc).__name__}"] += 1
                continue
            if res.get("ok"):
                locked_ms += 1
                promoted_clean.extend(res["rows"])
            else:
                ver_errs[str(res.get("reason", "unknown"))] += 1
            if done_i % 25 == 0 or done_i == len(to_verify):
                print(f"  [PROG] {done_i}/{len(to_verify)} ms | locked_ms={locked_ms} promoted_pages={len(promoted_clean)} errs={dict(ver_errs.most_common(4))}", flush=True)

    # Step 3: Verify 0 offending rows under train_uni_v2.validate_bekern_full_gt_rows
    import audit_hw_variance as ahv  # type: ignore
    import train_uni_v2 as tuv  # type: ignore

    clean_verified: List[Dict[str, Any]] = []
    for r in promoted_clean:
        try:
            if ahv.validate_v3_row_schema(r):
                continue
            tuv.validate_bekern_full_gt_rows([(r["image"], r["bekerns"])])
            clean_verified.append(r)
        except Exception:
            pass

    # Step 4: Pair clean pages with photo-degrade.exe --cpu (~65% photo)
    final_rows: List[Dict[str, Any]] = list(clean_verified)
    if clean_verified and p01.PHOTO_BIN.is_file():
        pd_in = args.out_dir / "_pd_in"
        pd_out = args.out_dir / "pages_photo"
        pd_out.mkdir(parents=True, exist_ok=True)
        for pass_i, seed_off in enumerate((303, 404)):
            if pd_in.exists():
                shutil.rmtree(pd_in, ignore_errors=True)
            pd_in.mkdir(parents=True, exist_ok=True)
            sub = clean_verified if pass_i == 0 else clean_verified[: int(round(len(clean_verified) * 0.85))]
            suf = f"_p{pass_i}_photo"
            for r in sub:
                src = pathlib.Path(r["image"])
                dst = pd_in / src.name
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            subprocess.run(
                [
                    str(p01.PHOTO_BIN), "--cpu",
                    "--input", str(pd_in),
                    "--out-dir", str(pd_out),
                    "--format", "jpeg",
                    "--max-width", "2480",
                    "--suffix", suf,
                    "--seed", str(args.seed + seed_off),
                ],
                capture_output=True,
                check=True,
            )
            for r in sub:
                pj = pd_out / f"{pathlib.Path(r['image']).stem}{suf}.jpg"
                if pj.is_file():
                    from PIL import Image
                    with Image.open(pj) as im:
                        pw, ph = im.size
                    pr = dict(r)
                    pr["image"] = str(pj).replace("\\", "/")
                    pr["capture"] = "photo"
                    pr["width"] = int(pw)
                    pr["height"] = int(ph)
                    pr["orientation"] = "landscape" if pw > ph else "portrait"
                    final_rows.append(pr)
        shutil.rmtree(pd_in, ignore_errors=True)

    manifest_path = args.out_dir / "manifest.jsonl"
    _write_atomic_text(
        manifest_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + ("\n" if final_rows else ""),
    )

    qa_sheets = p01.build_eyeball_qa_sheets(final_rows, args.out_dir, seed=args.seed) if final_rows else []
    summary = {
        "total_hw_pages_scanned": total_hw_pages,
        "total_manuscripts_scanned": len(ms_groups),
        "total_matched_manuscripts": len(matched_jobs),
        "total_matched_folios": sum(j["n_folios"] for j in matched_jobs),
        "manuscripts_verified_stage3": len(to_verify),
        "locked_manuscripts": locked_ms,
        "unique_clean_pages_promoted": len(clean_verified),
        "opening_gold_pages": sum(1 for r in clean_verified if r["alignment_mode"] == "megacorp_opening_gold"),
        "book_prop_pages": sum(1 for r in clean_verified if r["alignment_mode"] == "megacorp_book_prop"),
        "total_manifest_rows_with_photo": len(final_rows),
        "by_hw_corpus": dict(collections.Counter(r["hw_corpus"] for r in clean_verified)),
        "by_era": dict(collections.Counter(r["era"] for r in clean_verified)),
        "by_n_staves": dict(collections.Counter(str(r["n_staves"]) for r in clean_verified)),
        "by_composer": dict(collections.Counter(r["composer"] for r in clean_verified).most_common(12)),
        "qa_sheets": [str(s) for s in qa_sheets],
        "elapsed_s": round(time.time() - t0, 1),
    }
    _write_atomic_text(args.out_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("[SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
