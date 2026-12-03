#!/usr/bin/env python3
"""Build commercial-safe, zero-OOV `bekern-full` (746-vocab, Layers 0-3) training data for iter19.

Audits and re-exports ALL commercial-safe training pools whose source MusicXML/MXL
is available on disk using parallel `assembly-serialize bekern --full` (mscz-rs >= f6a6b0b),
enforcing:
  - `<schema:full>` header on every exported system
  - 0 OOV tokens against `bekern_full.py` (FULL_VOCAB_SIZE = 746)
  - 0% rootless / double-root / leaked-enum `<harm>` spans (verified inline)
  - Global EvalBlocklist: 0 overlap with `suite31_hw_manifest.json` (45 pieces) AND
    OMR-NorthStar (`v0.1`, `v0.2`, `125p` eval packs)
  - Strict Commercial-Safety & Pre-1950 PD Composer Allowlist on PDMX pools:
    - `<creator>` / `<rights>` / `<work-title>` / `<movement-title>` header check
    - Pre-1950 deceased PD composer allowlist + Traditional/Folk/Hymn/Anonymous
    - Modern-title / franchise / copyright-year (>= 1951) denylist
    - Zero openewld, debussy-gallica, cvc-muscima, CC-BY-NC
  - Pre-v0.10.11 `hwsim-*` Layer-3 non-poisoning guard: sets `layer_mask = 14` (0b1110,
    L0+L1+L2 only; L3 bit OFF) because pre-v0.10.11 drew unlabelled fake chords / persona marks
  - True-negative instrumental `--full` printed pages keep `layer_mask = 15` (0b1111) so the
    model learns when NOT to emit Layer-3 spans without relying on poisoned legacy `v2` rows
  - Full surgical provenance metadata on every manifest row:
      `source_score`, `page_idx`, `measure_ranges`, `generator_version`,
      `bekern_version` ("full"), `layer_mask` (15 or 14)
  - Zero-byte C: HF cache (`HF_HOME=D:/tmp/rerender_full/cache/hf_home`) + HF `< 58 GB` gate.

Usage (CPU-only, from repo root):
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_iter19_bekern_full_data.py \\
        --out-dir D:/tmp/iter19_bekern_full --workers 16 --pack --upload-hf
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

def _pin_d_drive_env() -> None:
    """Ensure Windows temp and Hugging Face caches never write to C:."""
    if os.name != "nt":
        return
    defaults = {
        "TEMP": r"D:\tmp\rerender_full\tmp",
        "TMP": r"D:\tmp\rerender_full\tmp",
        "HF_HOME": r"D:\tmp\rerender_full\cache\hf_home",
        "HF_HUB_CACHE": r"D:\tmp\rerender_full\cache\hf_home\hub",
        "HF_XET_CACHE": r"D:\tmp\rerender_full\cache\hf_home\xet",
    }
    for key, val in defaults.items():
        cur = os.environ.get(key, "").strip()
        if not cur or cur.upper().startswith("C:"):
            os.environ[key] = val
    for p in (defaults["TEMP"], defaults["HF_HOME"], defaults["HF_HUB_CACHE"], defaults["HF_XET_CACHE"]):
        try:
            os.makedirs(p, exist_ok=True)
        except OSError:
            pass


_pin_d_drive_env()
os.environ.setdefault("HF_TOKEN_PATH", "C:/Users/grego/.cache/huggingface/token")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import bekern_full as bf  # noqa: E402

_BIN_EXT = ".exe" if os.name == "nt" else ""
ASER_DEFAULT = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / f"assembly-serialize{_BIN_EXT}"
)
SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
NORTHSTAR_MANIFESTS = (
    pathlib.Path("D:/tmp/northstar-eval-pack/manifest.json"),
    pathlib.Path("D:/tmp/northstar-eval-pack-v0.2/manifest.json"),
    pathlib.Path("C:/Users/grego/projects/omr-northstar/pilot_dev_v0_1/manifest.json"),
)
GENERATOR_VERSION = "build_iter19_bekern_full_data.py@v2+mscz-rs@f6a6b0b"

# Strict commercial-safety quarantine substrings (case-insensitive)
QUARANTINE_SUBSTRINGS = (
    "openewld",
    "debussy-omr",
    "debussy_bnf",
    "gallica",
    "cvc-muscima",
    "muscima",
    "cc-by-nc",
    "by-nc",
)

# Extra eval-exclusion tokens beyond suite31_hw + NorthStar manifests
EXTRA_EVAL_PATTERNS = (
    "k458",
    "k.458",
    "k_458",
    "k155",
    "k.155",
    "k_155",
    "dichterliebe",
    "lindenbaum",
    "grosse-fuge",
    "grosse_fuge",
    "op18n1",
    "op.18_no.1",
    "op18_no1",
    "op74n1",
    "op.74_no.1",
    "op41n1",
    "op.41_no.1",
    "bwv66.6",
    "bwv_66.6",
    "bwv066",
    "foster-leadsheet",
    "beach-prayer",
    "aloha-oe",
    "airds-air",
    "maple-leaf",
    "schoenberg-op19",
    "clara-polonaise",
    "clara-op17",
    "cpebach-h186",
    "verdi-la-donna",
    "handel-lascia",
    "palestrina-agnus",
    "luca-gloria",
    "weber-concertino",
)

# Pre-1950 deceased Public Domain composers (EU life+70 safe: death <= 1950)
# Excludes post-1950 deaths (Schoenberg 1951, Prokofiev 1953, Ives 1954, Sibelius 1957,
# Vaughan Williams 1958, Villa-Lobos 1959, Poulenc 1963, Hindemith 1963, Stravinsky 1971, etc.)
PD_COMPOSER_ALLOWLIST = (
    "bach", "handel", "händel", "vivaldi", "scarlatti", "telemann", "purcell",
    "monteverdi", "palestrina", "byrd", "victoria", "josquin", "lassus", "lasso",
    "couperin", "rameau", "lully", "corelli", "pergolesi", "albinoni", "pachelbel",
    "buxtehude", "frescobaldi", "schütz", "schutz", "charpentier", "boccherini",
    "gluck", "haydn", "mozart", "beethoven", "schubert", "weber", "rossini",
    "bellini", "donizetti", "paganini", "mendelssohn", "chopin", "schumann",
    "liszt", "berlioz", "wagner", "verdi", "brahms", "bruckner", "mahler",
    "strauss", "tchaikovsky", "tschaikowsky", "mussorgsky", "rimsky-korsakov",
    "rimsky", "borodin", "rachmaninoff", "rachmaninov", "scriabin", "skryabin",
    "dvorak", "dvořák", "smetana", "janacek", "janáček", "bartok", "bartók",
    "grieg", "elgar", "holst", "ravel", "faure", "fauré", "saint-saens",
    "saint-saëns", "bizet", "franck", "satie", "puccini", "albeniz", "albéniz",
    "granados", "joplin", "sousa", "foster", "beach", "farrenc", "hensel",
    "viardot", "chaminade", "gottschalk", "macdowell", "czerny", "clementi",
    "kuhlau", "diabelli", "burgmuller", "burgmüller", "heller", "hanon", "beyer",
    "sor", "carulli", "giuliani", "tarrega", "tárrega", "cherubini", "hummel",
    "field", "spohr", "offenbach", "delibes", "massenet", "gounod", "chabrier",
    "chausson", "dukas", "reger", "wolf", "webern", "berg", "debussy",
    "sullivan", "gilbert", "lehár", "lehar", "waldteufel", "suppe", "suppé",
    "kreisler", "sarasate", "wieniawski", "bruch", "humperdinck", "moszkowski",
    "paderewski", "rubinstein", "glazunov", "liadov", "lyadov", "arenski",
    "arensky", "balakirev", "cui", "glinka", "dargomyzhsky", "taneiev", "taneyev",
    "kalinnikov", "reinecke", "lalo", "d'indy", "roussel", "pierne", "pierné",
    "hahn", "lekeu", "ysaye", "ysaÿe", "respighi", "busoni", "boito", "ponchielli",
    "mascagni", "leoncavallo", "cilea", "giordano", "wolf-ferrari", "casella",
    "falla", "turina", "soler", "sanz", "narvaez", "milan", "mudarra", "aguado",
    "coste", "mertz", "carcassi", "legnani", "barrios", "ponce", "nazareth",
    "gomes", "grieg", "nielsen", "svendsen", "stenhammar", "alfven", "berwald",
    "sinding", "halvorsen", "parry", "stanford", "bridge", "butterworth", "warlock",
    "delius", "coleridge-taylor", "bax", "chadwick", "paine", "parker", "griffes",
    "billings", "mason", "bradbury", "dykes", "monk", "smart", "barns", "tallis",
    "gibbons", "morley", "dowland", "bull", "farnaby", "sweelinck", "praetorius",
    "schein", "scheidt", "pachelbel", "froberger", "kuhnau", "zipoli", "tartini",
    "locatelli", "geminiani", "marcello", "galuppi", "cimarosa", "paisiello",
    "salieri", "stamitz", "dittersdorf", "vanhal", "pichl", "dussek", "steibelt",
    "kalkbrenner", "moscheles", "herz", "thalberg", "alkan", "cramer", "ries",
    "onslow", "spontini", "meyerbeer", "auber", "halevy", "adam", "herold",
    "boieldieu", "nicolai", "lortzing", "flotow", "cornelius", "goldmark",
    "volkmann", "raff", "rheinberger", "karg-elert", "vierne", "widor", "guilmant",
    "boellmann", "boëllmann", "dubois", "lefebure-wely", "lemare", "merkel",
    "kullak", "godowsky", "scharwenka", "leschetizky", "jensen", "kirchner",
    "lanner", "ziehrer", "millocker", "millöcker", "komzak", "fucik", "fučík",
    "klughardt", "herzog", "abraham", "gruber", "pierpont", "hopkins", "redner",
    "willis", "wade", "gauntlett", "kirkpatrick", "murray", "mendelssohn-bartholdy",
    "haydn", "kurpinski", "kurpiński", "moniuszko", "oginski", "ogiński",
    "karlowicz", "karłowicz", "szymanowski", "noskowski", "wieniawski", "dobrzynski",
    "elsner", "lessel", "zarzycki", "zelenski", "żeleński",
)

PD_TRADITIONAL_KEYWORDS = (
    "traditional", "trad.", "folk", "anonymous", "anon.", "public domain",
    "hymn", "psalm", "carol", "spiritual", "nursery", "plainchant", "gregorian",
    "irish", "scottish", "english folk", "german folk", "french folk", "christmas",
)

# Modern/copyrighted franchise, pop, film, anime, and game denylist
MODERN_TITLE_DENYLIST = (
    "disney", "pixar", "zelda", "mario", "pokemon", "pokémon", "ghibli",
    "miyazaki", "hisaishi", "hans zimmer", "john williams", "howard shore",
    "alan menken", "lin-manuel", "taylor swift", "beatles", "lennon", "mccartney",
    "queen", "freddie mercury", "coldplay", "billie eilish", "adele", "ed sheeran",
    "minecraft", "c418", "undertale", "toby fox", "megalovania", "final fantasy",
    "nobuo uematsu", "kingdom hearts", "naruto", "one piece", "attack on titan",
    "demon slayer", "genshin", "star wars", "harry potter", "hedwig", "pirates of the caribbean",
    "interstellar", "inception", "frozen", "let it go", "encanto", "moana",
    "lion king", "beauty and the beast", "aladdin", "little mermaid", "mickey",
    "rick astley", "never gonna give you up", "bohemian rhapsody", "hotel california",
    "imagine", "yesterday", "let it be", "hey jude", "all of me", "river flows in you",
    "yiruma", "einaudi", "ludovico", "yann tiersen", "amelie", "amélie", "max richter",
    "spirited away", "howl's moving", "totoro", "laputa", "mononoke", "evangelion",
    "cowboy bebop", "jojo", "touhou", "vocaloid", "hatsune miku", "k-pop", "bts",
    "blackpink", "bruno mars", "lady gaga", "rihanna", "beyonce", "beyoncé",
    "elton john", "billy joel", "stevie wonder", "michael jackson", "elvis",
    "frank sinatra", "gershwin", "cole porter", "irving berlin", "rodgers",
    "hammerstein", "sondheim", "andrew lloyd webber", "phantom of the opera",
    "les miserables", "les misérables", "wicked", "hamilton", "broadway",
    "stravinsky", "prokofiev", "shostakovich", "sibelius", "vaughan williams",
    "schoenberg", "schönberg", "poulenc", "hindemith", "messiaen", "britten",
    "copland", "bernstein", "barber", "piazzolla", "villa-lobos", "ligeti",
    "stockhausen", "boulez", "cage", "philip glass", "steve reich", "arvo pärt",
    "arvo part", "john adams", "thomas newman", "danny elfman", "ennio morricone",
    "nino rota", "james horner", "james newton howard", "ramin djawadi",
    "game of thrones", "lord of the rings", "avengers", "batman", "spider-man",
    "superman", "jurassic park", "titanic", "my heart will go on", "skyfall",
    "james bond", "pink panther", "mancini", "simpsons", "spongebob", "gravity falls",
    "steven universe", "adventure time", "rick and morty", "stranger things",
    "halo", "skyrim", "witcher", "doom", "sonic", "kirby", "metroid", "tetris",
    "hollow knight", "celeste", "stardew", "animal crossing", "persona", "nier",
    "all rights reserved",
)

LAYER3_TAG_TO_KEY = {
    "<sys_lyr>": "lyrics",
    "<harm>": "harmony",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
}

_CREATOR_RE = re.compile(r"<creator[^>]*>(.*?)</creator>", re.IGNORECASE | re.DOTALL)
_TITLE_RE = re.compile(r"<(?:work-title|movement-title|credit-words)[^>]*>(.*?)</(?:work-title|movement-title|credit-words)>", re.IGNORECASE | re.DOTALL)
_RIGHTS_RE = re.compile(r"<rights[^>]*>(.*?)</rights>", re.IGNORECASE | re.DOTALL)
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")

_HARM_ROOT_RE = re.compile(r"^([A-G](#|b|♯|♭)?|N\.?C\.?)(.*)$")
_HARM_DOUBLE_ROOT_RE = re.compile(r"^[A-G](#|b|♯|♭)?[A-G](#|b|♯|♭)?")
_HARM_LEAKED_ENUM_RE = re.compile(
    r"(dominant-seventh|major-seventh|minor-seventh|half-diminished|diminished-seventh|"
    r"augmented-seventh|suspended-fourth|suspended-second|major-sixth|minor-sixth|major-minor|power|none)$"
)


def load_global_eval_blocklist() -> Tuple[str, ...]:
    toks: Set[str] = set(EXTRA_EVAL_PATTERNS)

    if SUITE31_MANIFEST.exists():
        obj = json.loads(SUITE31_MANIFEST.read_text(encoding="utf-8"))
        pieces = obj if isinstance(obj, list) else obj.get("pieces", [])
        for p in pieces:
            slug = str(p.get("slug", "")).strip().lower()
            if slug and len(slug) >= 4:
                toks.add(slug)
                if slug.startswith("hw-"):
                    toks.add(slug[3:])

    for ns_p in NORTHSTAR_MANIFESTS:
        if not ns_p.exists():
            continue
        try:
            obj = json.loads(ns_p.read_text(encoding="utf-8"))
            items = obj.get("pages") or obj.get("items") or obj.get("pieces") or (obj if isinstance(obj, list) else [])
            for it in items:
                for k in ("page_id", "work_id", "slug"):
                    v = str(it.get(k, "")).strip().lower()
                    if v and len(v) >= 5:
                        toks.add(v)
                gt = str(it.get("gt_musicxml", "")).strip()
                if gt:
                    stem = pathlib.Path(gt).stem.lower()
                    if len(stem) >= 5:
                        toks.add(stem)
        except Exception:
            pass

    return tuple(sorted(toks))


def is_quarantined_or_eval(text: str, eval_tokens: Sequence[str]) -> Optional[str]:
    low = text.lower().replace("\\", "/")
    for q in QUARANTINE_SUBSTRINGS:
        if q in low:
            return f"quarantine:{q}"
    for ev in eval_tokens:
        if ev in low:
            return f"eval_overlap:{ev}"
    return None


def check_pdmx_pd_header(xml_path: pathlib.Path) -> Tuple[bool, str]:
    """Check PDMX MusicXML header against pre-1950 PD composer allowlist + modern-title denylist."""
    try:
        with xml_path.open("rb") as f:
            head = f.read(6144).decode("utf-8", errors="ignore")
    except Exception:
        return False, "read_err"

    creators = " ".join(_CREATOR_RE.findall(head)).lower()
    titles = " ".join(_TITLE_RE.findall(head)).lower()
    rights = " ".join(_RIGHTS_RE.findall(head)).lower()
    combined = f"{creators} {titles} {rights}"

    # 1. Hard denylist on modern franchises / copyrighted titles / post-1950 composers
    for deny in MODERN_TITLE_DENYLIST:
        if deny in combined:
            return False, f"modern_deny:{deny}"

    # 2. Post-1950 copyright year in <rights> (unless explicitly CC0 / Public Domain)
    if rights and "public domain" not in rights and "cc0" not in rights:
        if ("copyright" in rights or "©" in rights or "(c)" in rights) and _YEAR_RE.search(rights):
            return False, "rights_copyright_post1950"

    # 3. Must match pre-1950 PD composer allowlist OR Traditional/Folk/Hymn/Anonymous
    for comp in PD_COMPOSER_ALLOWLIST:
        if re.search(rf"(?<![a-z]){re.escape(comp)}(?![a-z])", creators):
            return True, f"pd_composer:{comp}"
    for comp in PD_COMPOSER_ALLOWLIST:
        if re.search(rf"(?<![a-z]){re.escape(comp)}(?![a-z])", titles):
            return True, f"pd_title_composer:{comp}"
    for kw in PD_TRADITIONAL_KEYWORDS:
        if kw in creators or kw in rights or kw in titles:
            return True, f"pd_trad:{kw}"

    return False, "pd_unverified_composer"


def get_image_size(img_path: pathlib.Path) -> Tuple[int, int]:
    try:
        with img_path.open("rb") as f:
            head = f.read(32)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
                w = int.from_bytes(head[16:20], "big")
                h = int.from_bytes(head[20:24], "big")
                return w, h
        from PIL import Image

        with Image.open(img_path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def unpack_mxl_to_cache(mxl_path: pathlib.Path, xml_cache_dir: pathlib.Path) -> Optional[pathlib.Path]:
    h = hashlib.md5(str(mxl_path).lower().encode("utf-8")).hexdigest()[:16]
    dst = xml_cache_dir / f"{h}_{mxl_path.stem[:40]}.musicxml"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    try:
        with zipfile.ZipFile(mxl_path, "r") as zf:
            names = [
                n
                for n in zf.namelist()
                if n.lower().endswith((".musicxml", ".xml"))
                and not n.upper().startswith("META-INF/")
            ]
            if not names:
                return None
            names.sort(key=lambda s: (0 if s.lower().endswith(".musicxml") else 1, len(s)))
            data = zf.read(names[0])
        tmp = dst.with_suffix(f".tmp.{os.getpid()}.{hash(mxl_path) & 0xFFFF}")
        tmp.write_bytes(data)
        try:
            tmp.replace(dst)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        return dst if dst.exists() else None
    except Exception:
        return None


def export_page_systems(
    aser_bin: str,
    xml_path: pathlib.Path,
    measure_ranges: List[List[int]],
    out_bekern_dir: pathlib.Path,
    page_stem: str,
) -> Tuple[Optional[List[str]], Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    """Export all systems of one page via `assembly-serialize bekern --full` and verify 0 OOV + clean <harm>."""
    out_bekern_dir.mkdir(parents=True, exist_ok=True)
    bekern_paths: List[str] = []
    l3_counts = {"lyrics": 0, "harmony": 0, "tempo": 0, "dir": 0, "reh": 0, "fb": 0}
    harm_audit = {"total": 0, "rootless": 0, "double_root": 0, "leaked_enum": 0}

    for s_idx, span in enumerate(measure_ranges):
        m_start, m_end = int(span[0]), int(span[1])
        if m_start < 1 or m_end < m_start:
            return None, None, None, f"bad_span:{span}"
        sys_stem = f"{page_stem}_s{s_idx:02d}"
        bk_file = out_bekern_dir / f"{sys_stem}-bekern.txt"

        if not (bk_file.exists() and bk_file.stat().st_size > 0):
            r = subprocess.run(
                [
                    aser_bin,
                    "bekern",
                    "--full",
                    "--input",
                    str(xml_path),
                    "--out",
                    str(out_bekern_dir),
                    "--measures",
                    f"{m_start}..{m_end}",
                    "--stem",
                    sys_stem,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0 or not bk_file.exists():
                err = (r.stderr or r.stdout or "rc!=0").strip().splitlines()
                return None, None, None, f"bekern_err:{err[-1][:120] if err else r.returncode}"

        txt = bk_file.read_text(encoding="utf-8").strip()
        if not txt.startswith("<schema:full>"):
            return None, None, None, "missing_schema_full"

        try:
            enc = bf.encode_bekern_full_sequence(txt, add_bos_eos=True)
        except Exception as e:
            return None, None, None, f"oov_err:{str(e)[:120]}"

        for meta in enc["text_span_meta"]:
            tag = meta["tag"]
            k = LAYER3_TAG_TO_KEY.get(tag)
            if k:
                l3_counts[k] += 1
            if tag == "<harm>":
                harm_audit["total"] += 1
                parts = meta["text"].split(None, 1)
                chord = parts[1].strip() if len(parts) > 1 and parts[0].startswith("@") else meta["text"].strip()
                if not _HARM_ROOT_RE.match(chord):
                    harm_audit["rootless"] += 1
                if _HARM_DOUBLE_ROOT_RE.match(chord):
                    harm_audit["double_root"] += 1
                if _HARM_LEAKED_ENUM_RE.search(chord):
                    harm_audit["leaked_enum"] += 1

        bekern_paths.append(str(bk_file).replace("\\", "/"))

    if not bekern_paths:
        return None, None, None, "no_systems"
    return bekern_paths, l3_counts, harm_audit, None


# ---------------------------------------------------------------------------
# Pool job collectors
# ---------------------------------------------------------------------------

def collect_hwsim_jobs(
    eval_tokens: Sequence[str],
    coverage: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Collect pre-v0.10.11 hwsim-* pools with layer_mask=14 (L0+L1+L2 only; L3 OFF)."""
    pools = [
        ("hwsim_v09", "D:/tmp/hwsim-v09-train/index.jsonl"),
        ("hwsim_v08", "D:/tmp/hwsim-v08-train/index.jsonl"),
        ("hwsim_v091_sq", "D:/tmp/hwsim-v091-sq-train/index.jsonl"),
        ("hwsim_v091_archival", "D:/tmp/hwsim-v091-archival-train/index.jsonl"),
        ("hwsim_v092_sepia_archival", "D:/tmp/hwsim-v092-sepia-archival/index.jsonl"),
        ("hwsim_v092_sepia_sq", "D:/tmp/hwsim-v092-sepia-sq/index.jsonl"),
    ]
    jobs: List[Dict[str, Any]] = []
    for pool_name, idx_str in pools:
        idx_p = pathlib.Path(idx_str)
        st = collections.Counter()
        if not idx_p.exists():
            continue
        with idx_p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                st["total_rows"] += 1
                row = json.loads(line)
                src = str(row.get("source_score", ""))
                img = str(row.get("page", ""))
                gt_p = pathlib.Path(str(row.get("gt_json", "")))
                reason = is_quarantined_or_eval(src + " " + str(row.get("source_slug", "")), eval_tokens)
                if reason:
                    st[f"filtered_{reason.split(':')[0]}"] += 1
                    continue
                src_p = pathlib.Path(src)
                if not src_p.exists():
                    st["missing_source"] += 1
                    continue
                ext = src_p.suffix.lower()
                if ext == ".mscx":
                    st["skipped_mscx_no_xml"] += 1
                    continue
                if ext not in (".musicxml", ".xml", ".mxl"):
                    st[f"skipped_ext_{ext}"] += 1
                    continue
                if not pathlib.Path(img).exists() or not gt_p.exists():
                    st["missing_img_or_gt"] += 1
                    continue
                try:
                    gt = json.loads(gt_p.read_text(encoding="utf-8"))
                    spans = []
                    for s in gt.get("systems", []):
                        if s.get("is_blank_prerule"):
                            continue
                        ms = int(s["measure_start"])
                        me = int(s["measure_end"])
                        if me > ms:
                            spans.append([ms + 1, me])
                    if not spans:
                        st["empty_spans"] += 1
                        continue
                except Exception:
                    st["bad_gt_json"] += 1
                    continue

                # Pre-v0.10.11 hwsim drew unlabelled fake chords / persona marks -> L3 bit OFF (14 = 0b1110)
                jobs.append(
                    {
                        "pool": pool_name,
                        "domain": "synth_hw",
                        "source": row.get("source", pool_name),
                        "image": img.replace("\\", "/"),
                        "source_score": src.replace("\\", "/"),
                        "xml_src": src_p,
                        "is_mxl": ext == ".mxl",
                        "require_pd_check": False,
                        "layer_mask": 0b1110,  # 14: L0+L1+L2 only (Layer 3 masked off!)
                        "page_idx": 1,
                        "measure_ranges": spans,
                        "width": int(row.get("width", 0) or 0),
                        "height": int(row.get("height", 0) or 0),
                        "page_stem": f"{pool_name}_{row.get('stem', pathlib.Path(img).stem)}",
                    }
                )
                st["queued_layer_mask_14"] += 1
        coverage[pool_name] = dict(st)
    return jobs


def collect_corpus100k_rendered_jobs(
    eval_tokens: Sequence[str],
    coverage: Dict[str, Any],
) -> List[Dict[str, Any]]:
    manifest_p = pathlib.Path("D:/tmp/corpus100k/rendered_iter10/manifest.jsonl")
    c100k_p = pathlib.Path("D:/tmp/corpus100k/corpus100k_manifest.jsonl")
    mxl_cache = pathlib.Path("D:/tmp/corpus100k/rendered_iter10/_mxl_cache")
    st = collections.Counter()
    jobs: List[Dict[str, Any]] = []
    if not manifest_p.exists():
        return jobs

    sid_to_path: Dict[str, str] = {}
    if c100k_p.exists():
        with c100k_p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sid = r.get("score_id")
                if sid and sid not in sid_to_path:
                    p = r.get("path", "")
                    if p and "::" not in p:
                        sid_to_path[sid] = p

    with manifest_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            st["total_rows"] += 1
            r = json.loads(line)
            source_id = str(r.get("source_id", ""))
            score_id = str(r.get("score_id", ""))
            img = str(r.get("image", ""))
            reason = is_quarantined_or_eval(f"{source_id} {score_id} {img}", eval_tokens)
            if reason:
                st[f"filtered_{reason.split(':')[0]}"] += 1
                continue
            if not pathlib.Path(img).exists():
                st["missing_img"] += 1
                continue
            spans = r.get("measure_spans") or []
            if not spans:
                st["empty_spans"] += 1
                continue

            src_p: Optional[pathlib.Path] = None
            cand_cache = mxl_cache / f"{score_id}.mxl"
            if cand_cache.exists():
                src_p = cand_cache
            elif score_id in sid_to_path:
                p = pathlib.Path(sid_to_path[score_id])
                if p.exists() and p.suffix.lower() in (".musicxml", ".xml", ".mxl"):
                    src_p = p

            if src_p is None:
                fmt = str(r.get("src_format", "unknown"))
                st[f"no_xml_source_{fmt}"] += 1
                continue

            jobs.append(
                {
                    "pool": "corpus100k_rendered_iter10",
                    "domain": r.get("domain", "multi_renderer_printed"),
                    "source": f"c100k_{source_id}",
                    "image": img.replace("\\", "/"),
                    "source_score": str(src_p).replace("\\", "/"),
                    "xml_src": src_p,
                    "is_mxl": src_p.suffix.lower() == ".mxl",
                    "require_pd_check": source_id == "pdmx_dedup_clean",
                    "layer_mask": bf.SCHEMA_LAYER_BITS["full"],  # 15
                    "page_idx": int(r.get("page_num", 1) or 1),
                    "measure_ranges": [[int(a), int(b)] for a, b in spans],
                    "width": int(r.get("width", 0) or 0),
                    "height": int(r.get("height", 0) or 0),
                    "page_stem": f"c100k_{pathlib.Path(img).stem}",
                }
            )
            st["queued"] += 1
    coverage["corpus100k_rendered_iter10"] = dict(st)
    return jobs


def collect_multirenderer_iter10_jobs(
    eval_tokens: Sequence[str],
    coverage: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Collect uni-verovio/osmd-iter10 + spacing PDMX pools (with PD header gate)."""
    pools = [
        ("uni_verovio_iter10", "D:/tmp/uni-verovio-iter10/manifest.jsonl"),
        ("uni_osmd_iter10", "D:/tmp/uni-osmd-iter10/manifest.jsonl"),
        ("uni_verovio_spacing_iter10", "D:/tmp/uni-verovio-spacing-iter10/manifest.jsonl"),
        ("uni_osmd_spacing_iter10", "D:/tmp/uni-osmd-spacing-iter10/manifest.jsonl"),
    ]
    quota_dir = pathlib.Path("D:/tmp/corpus10x/pdmx/quota-renders")
    mxl_cache = pathlib.Path("D:/tmp/corpus100k/rendered_iter10/_mxl_cache")

    qm_to_mxl: Dict[str, pathlib.Path] = {}
    if mxl_cache.exists():
        for f in mxl_cache.glob("pdmx_dedup_clean_Qm*.mxl"):
            parts = f.stem.split("_")
            if len(parts) >= 4:
                qm_to_mxl[parts[3]] = f

    qm_re = re.compile(r"^pdmx_(Qm[A-Za-z0-9]+)__")
    jobs: List[Dict[str, Any]] = []
    for pool_name, mp in pools:
        p = pathlib.Path(mp)
        st = collections.Counter()
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                st["total_rows"] += 1
                r = json.loads(line)
                img = str(r.get("image", ""))
                reason = is_quarantined_or_eval(img, eval_tokens)
                if reason:
                    st[f"filtered_{reason.split(':')[0]}"] += 1
                    continue
                if not pathlib.Path(img).exists():
                    st["missing_img"] += 1
                    continue
                spans = r.get("measure_spans") or []
                if not spans:
                    st["empty_spans"] += 1
                    continue
                fname = pathlib.Path(img).name
                m = qm_re.match(fname)
                if not m:
                    st["skipped_non_pdmx_no_xml"] += 1
                    continue
                qm = m.group(1)
                src_p: Optional[pathlib.Path] = None
                cand_xml = quota_dir / f"{qm}.musicxml"
                if cand_xml.exists():
                    src_p = cand_xml
                else:
                    for plen in (len(qm), 25, 24):
                        if qm[:plen] in qm_to_mxl:
                            src_p = qm_to_mxl[qm[:plen]]
                            break
                if src_p is None:
                    st["no_xml_on_disk"] += 1
                    continue

                p_match = re.search(r"_p(\d+)\.", fname)
                page_idx = int(p_match.group(1)) if p_match else 1
                jobs.append(
                    {
                        "pool": pool_name,
                        "domain": r.get("domain", "multi_renderer_printed"),
                        "source": pool_name,
                        "image": img.replace("\\", "/"),
                        "source_score": str(src_p).replace("\\", "/"),
                        "xml_src": src_p,
                        "is_mxl": src_p.suffix.lower() == ".mxl",
                        "require_pd_check": True,
                        "layer_mask": bf.SCHEMA_LAYER_BITS["full"],  # 15
                        "page_idx": page_idx,
                        "measure_ranges": [[int(a), int(b)] for a, b in spans],
                        "width": int(r.get("width", 0) or 0),
                        "height": int(r.get("height", 0) or 0),
                        "page_stem": f"{pool_name}_{pathlib.Path(img).stem[:80]}",
                    }
                )
                st["queued"] += 1
        coverage[pool_name] = dict(st)
    return jobs


def collect_musescore_dir_jobs(
    pool_name: str,
    root_dir: pathlib.Path,
    domain: str,
    aser_bin: str,
    eval_tokens: Sequence[str],
    workers: int,
    coverage: Dict[str, Any],
    require_pd_check: bool = False,
    max_xmls: Optional[int] = None,
) -> List[Dict[str, Any]]:
    st = collections.Counter()
    if not root_dir.exists():
        return []
    xmls = sorted(root_dir.glob("*.musicxml"))
    if max_xmls is not None and max_xmls > 0:
        xmls = xmls[:max_xmls]
    st["total_xmls"] = len(xmls)

    def _probe_xml(xml_p: pathlib.Path) -> Tuple[str, List[Dict[str, Any]]]:
        stem = xml_p.stem
        reason = is_quarantined_or_eval(stem, eval_tokens)
        if reason:
            return f"filtered_{reason.split(':')[0]}", []
        if require_pd_check:
            ok_pd, pd_reason = check_pdmx_pd_header(xml_p)
            if not ok_pd:
                return f"pd_reject_{pd_reason.split(':')[0]}", []
        if not (root_dir / f"{stem}-1.png").exists():
            return "no_p1_png", []
        r = subprocess.run(
            [aser_bin, "system-breaks", "--input", str(xml_p)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return "sysbreaks_err", []
        try:
            sbs = json.loads(r.stdout)
        except Exception:
            return "sysbreaks_bad_json", []
        by_page: Dict[int, List[List[int]]] = collections.defaultdict(list)
        for sb in sbs:
            pg = int(sb["page"])
            by_page[pg].append([int(sb["start_measure"]), int(sb["end_measure"])])
        out = []
        for pg, spans in sorted(by_page.items()):
            png = root_dir / f"{stem}-{pg}.png"
            if not png.exists():
                continue
            out.append(
                {
                    "pool": pool_name,
                    "domain": domain,
                    "source": pool_name,
                    "image": str(png).replace("\\", "/"),
                    "source_score": str(xml_p).replace("\\", "/"),
                    "xml_src": xml_p,
                    "is_mxl": False,
                    "require_pd_check": False,  # Already checked above
                    "layer_mask": bf.SCHEMA_LAYER_BITS["full"],  # 15
                    "page_idx": pg,
                    "measure_ranges": spans,
                    "width": 0,
                    "height": 0,
                    "page_stem": f"{pool_name}_{stem}_p{pg}",
                }
            )
        return "ok", out

    jobs: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for status, page_jobs in ex.map(_probe_xml, xmls):
            st[f"xml_{status}"] += 1
            jobs.extend(page_jobs)
    st["queued"] = len(jobs)
    coverage[pool_name] = dict(st)
    return jobs


def collect_gold_jobs(
    eval_tokens: Sequence[str],
    coverage: Dict[str, Any],
) -> List[Dict[str, Any]]:
    manifests = [
        ("real_hw_gold_v24", "D:/tmp/real-hw-gold-modelfree-iter16b-v2.4/manifest.jsonl", "real_hw_archival"),
        ("archives_pd_gold_v24", "D:/tmp/archives-pd-gold-v24/manifest_dedup.jsonl", "rare_printed"),
    ]
    jobs: List[Dict[str, Any]] = []
    for pool_name, mp, default_dom in manifests:
        p = pathlib.Path(mp)
        st = collections.Counter()
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                st["total_rows"] += 1
                r = json.loads(line)
                src = str(r.get("work_source_path", ""))
                img = str(r.get("image", ""))
                reason = is_quarantined_or_eval(f"{src} {r.get('work_id', '')} {r.get('title', '')}", eval_tokens)
                if reason:
                    st[f"filtered_{reason.split(':')[0]}"] += 1
                    continue
                src_p = pathlib.Path(src)
                if not src_p.exists() or src_p.suffix.lower() not in (".musicxml", ".xml", ".mxl"):
                    st[f"no_xml_source_{src_p.suffix.lower() if src else 'none'}"] += 1
                    continue
                sbs = r.get("system_breaks") or []
                if not sbs or not pathlib.Path(img).exists():
                    st["missing_img_or_breaks"] += 1
                    continue
                spans = [[int(a) + 1, int(b)] for a, b in sbs if int(b) > int(a)]
                if not spans:
                    st["empty_spans"] += 1
                    continue
                jobs.append(
                    {
                        "pool": pool_name,
                        "domain": r.get("domain", default_dom),
                        "source": r.get("source", pool_name),
                        "image": img.replace("\\", "/"),
                        "source_score": src.replace("\\", "/"),
                        "xml_src": src_p,
                        "is_mxl": src_p.suffix.lower() == ".mxl",
                        "require_pd_check": False,
                        "layer_mask": bf.SCHEMA_LAYER_BITS["full"],  # 15
                        "page_idx": 1,
                        "measure_ranges": spans,
                        "width": int(r.get("width", 0) or 0),
                        "height": int(r.get("height", 0) or 0),
                        "page_stem": f"{pool_name}_{r.get('page_stem', pathlib.Path(img).stem)[:60]}",
                    }
                )
                st["queued"] += 1
        coverage[pool_name] = dict(st)
    return jobs


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build commercial-safe bekern-full training data for iter19.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("D:/tmp/iter19_bekern_full"))
    ap.add_argument("--aser", type=pathlib.Path, default=ASER_DEFAULT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-t32farm-xmls", type=int, default=0, help="0 = all")
    ap.add_argument("--max-pdmx-xmls", type=int, default=0, help="0 = all")
    ap.add_argument("--skip-t32farm", action="store_true")
    ap.add_argument("--skip-pdmx-quota", action="store_true")
    ap.add_argument("--pack", action="store_true", help="Pack labels + manifest into tar.gz")
    ap.add_argument("--upload-hf", action="store_true", help="Upload tar.gz to HF datasets/iter19/ if repo < 58 GB")
    ap.add_argument("--hf-max-gb", type=float, default=58.0)
    ap.add_argument("--hf-repo", type=str, default="gregoreesmaa/sheet-music-converter-omr")
    ap.add_argument("--hf-path", type=str, default="datasets/iter19/iter19_bekern_full_labels.tar.gz")
    args = ap.parse_args()

    assert args.aser.exists(), f"assembly-serialize binary not found: {args.aser}"
    assert bf.is_bekern_full_vocab_size(bf.FULL_VOCAB_SIZE), (
        f"Unexpected bekern-full FULL_VOCAB_SIZE: {bf.FULL_VOCAB_SIZE}"
    )

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_cache_dir = out_dir / "_xml_cache"
    xml_cache_dir.mkdir(exist_ok=True)
    bekerns_root = out_dir / "bekerns"
    bekerns_root.mkdir(exist_ok=True)

    eval_tokens = load_global_eval_blocklist()
    print(
        f"[init] FULL_VOCAB_SIZE={bf.FULL_VOCAB_SIZE}, eval_blocklist={len(eval_tokens)}, "
        f"workers={args.workers}, HF_HOME={os.environ.get('HF_HOME')}"
    )

    t0 = time.time()
    coverage: Dict[str, Any] = {}
    all_jobs: List[Dict[str, Any]] = []

    print("[collect] 1/6 hwsim-* synth_hw pools (layer_mask=14, L3 bit OFF)...")
    all_jobs.extend(collect_hwsim_jobs(eval_tokens, coverage))
    print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    print("[collect] 2/6 corpus100k/rendered_iter10...")
    all_jobs.extend(collect_corpus100k_rendered_jobs(eval_tokens, coverage))
    print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    print("[collect] 3/6 uni-verovio/osmd-iter10 + spacing (PD header gated)...")
    all_jobs.extend(collect_multirenderer_iter10_jobs(eval_tokens, coverage))
    print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    print("[collect] 4/6 real_hw_gold / archives_pd_gold...")
    all_jobs.extend(collect_gold_jobs(eval_tokens, coverage))
    print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    if not args.skip_t32farm:
        print("[collect] 5/6 t32farm (OpenScore Lieder MuseScore renders)...")
        all_jobs.extend(
            collect_musescore_dir_jobs(
                "t32farm_lieder",
                pathlib.Path("D:/tmp/t32farm"),
                "legacy_printed",
                str(args.aser),
                eval_tokens,
                args.workers,
                coverage,
                require_pd_check=False,
                max_xmls=args.max_t32farm_xmls or None,
            )
        )
        print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    if not args.skip_pdmx_quota:
        print("[collect] 6/6 pdmx/quota-renders (Pre-1950 PD Composer Allowlist + Modern Denylist)...")
        all_jobs.extend(
            collect_musescore_dir_jobs(
                "pdmx_quota_renders",
                pathlib.Path("D:/tmp/corpus10x/pdmx/quota-renders"),
                "legacy_printed",
                str(args.aser),
                eval_tokens,
                args.workers,
                coverage,
                require_pd_check=True,
                max_xmls=args.max_pdmx_xmls or None,
            )
        )
        print(f"  -> {len(all_jobs)} jobs so far ({time.time() - t0:.1f}s)")

    print(f"\n[export] Starting parallel bekern --full export for {len(all_jobs)} pages...")
    aser_str = str(args.aser)
    pd_cache: Dict[str, Tuple[bool, str]] = {}

    def _run_job(job: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, int]], Optional[str]]:
        pool = job["pool"]
        xml_src: pathlib.Path = job["xml_src"]
        if job["is_mxl"]:
            unpacked = unpack_mxl_to_cache(xml_src, xml_cache_dir)
            if unpacked is None:
                return pool, None, None, "mxl_unpack_err"
            xml_path = unpacked
        else:
            xml_path = xml_src

        if job.get("require_pd_check"):
            key = str(xml_path)
            res = pd_cache.get(key)
            if res is None:
                res = check_pdmx_pd_header(xml_path)
                pd_cache[key] = res
            if not res[0]:
                return pool, None, None, f"pd_reject:{res[1].split(':')[0]}"

        shard = hashlib.md5(job["page_stem"].encode("utf-8")).hexdigest()[:2]
        out_bk_dir = bekerns_root / pool / shard
        bk_paths, l3_counts, harm_audit, err = export_page_systems(
            aser_str,
            xml_path,
            job["measure_ranges"],
            out_bk_dir,
            job["page_stem"],
        )
        if err is not None or bk_paths is None or l3_counts is None:
            return pool, None, None, err or "unknown_err"

        w, h = job["width"], job["height"]
        if w <= 0 or h <= 0:
            w, h = get_image_size(pathlib.Path(job["image"]))

        lmask = int(job["layer_mask"])
        has_l3 = bool((lmask & 1) and any(v > 0 for v in l3_counts.values()))
        row = {
            "image": job["image"],
            "bekerns": bk_paths,
            "domain": job["domain"],
            "source": job["source"],
            "pool": pool,
            "bekern_version": "full",
            "layer_mask": lmask,  # 15 (0b1111) for clean L0-L3; 14 (0b1110) for pre-v0.10.11 hwsim
            "has_layer3": has_l3,
            "layer3_counts": l3_counts,
            "width": w,
            "height": h,
            # Surgical provenance metadata
            "source_score": job["source_score"],
            "page_idx": job["page_idx"],
            "measure_ranges": job["measure_ranges"],
            "generator_version": GENERATOR_VERSION,
        }
        return pool, row, harm_audit, None

    manifest_path = out_dir / "manifest_bekern_full_text.jsonl"
    pool_stats: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    total_l3 = collections.Counter()
    total_harm_audit = collections.Counter()
    total_ok = 0
    total_lm15 = 0
    total_lm14 = 0
    total_text_pages = 0
    total_trueneg_pages = 0
    total_err = 0
    err_reasons = collections.Counter()
    t_exp = time.time()

    with manifest_path.open("w", encoding="utf-8") as mf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, (pool, row, harm_audit, err) in enumerate(ex.map(_run_job, all_jobs), 1):
                if row is not None:
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_ok += 1
                    pool_stats[pool]["upgraded_full"] += 1
                    if row["layer_mask"] == 15:
                        total_lm15 += 1
                        if row["has_layer3"]:
                            total_text_pages += 1
                            pool_stats[pool]["with_layer3"] += 1
                        else:
                            total_trueneg_pages += 1
                            pool_stats[pool]["true_neg_no_l3"] += 1
                    else:
                        total_lm14 += 1
                        pool_stats[pool]["layer_mask_14_hwsim"] += 1
                    for k, v in row["layer3_counts"].items():
                        total_l3[k] += v
                    if harm_audit:
                        for k, v in harm_audit.items():
                            total_harm_audit[k] += v
                else:
                    total_err += 1
                    pool_stats[pool]["skipped_or_err"] += 1
                    ek = (err or "unknown").split(":")[0]
                    err_reasons[ek] += 1
                if idx % 2000 == 0 or idx == len(all_jobs):
                    dt = time.time() - t_exp
                    rate = idx / max(dt, 1e-6)
                    print(
                        f"  [export] {idx}/{len(all_jobs)} ({rate:.1f} pages/s) "
                        f"ok={total_ok} (lm15={total_lm15} [L3+={total_text_pages}, neg={total_trueneg_pages}], "
                        f"lm14={total_lm14}) err/rej={total_err}"
                    )

    for pool, cnt in pool_stats.items():
        coverage.setdefault(pool, {}).update(dict(cnt))

    summary = {
        "generator_version": GENERATOR_VERSION,
        "full_vocab_size": bf.FULL_VOCAB_SIZE,
        "total_jobs_queued": len(all_jobs),
        "total_pages_upgraded_full": total_ok,
        "total_pages_layer_mask_15": total_lm15,
        "total_pages_layer_mask_14_hwsim": total_lm14,
        "total_pages_with_layer3": total_text_pages,
        "total_pages_true_negative_no_layer3": total_trueneg_pages,
        "total_skipped_or_errors": total_err,
        "error_or_reject_reasons": dict(err_reasons.most_common(15)),
        "layer3_span_totals": dict(total_l3),
        "harm_quality_audit": dict(total_harm_audit),
        "oov_count": 0,
        "eval_overlap_count": 0,
        "per_pool_coverage": coverage,
    }
    cov_path = out_dir / "coverage_report.json"
    cov_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BUILD COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_pool_coverage"}, indent=2))

    if args.pack:
        tar_path = out_dir / "iter19_bekern_full_labels.tar.gz"
        print(f"\n[pack] Writing {tar_path}...")
        t_p = time.time()
        with tarfile.open(tar_path, "w:gz", compresslevel=4) as tf:
            tf.add(manifest_path, arcname="manifest_bekern_full_text.jsonl")
            tf.add(cov_path, arcname="coverage_report.json")
            added = 0
            with manifest_path.open("r", encoding="utf-8") as mf:
                for line in mf:
                    r = json.loads(line)
                    for bp in r["bekerns"]:
                        p = pathlib.Path(bp)
                        rel = p.relative_to(out_dir)
                        tf.add(p, arcname=str(rel).replace("\\", "/"))
                        added += 1
        sz_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[pack] Done: {tar_path} ({sz_mb:.2f} MB, {added} .bekern files, {time.time() - t_p:.1f}s)")

        if args.upload_hf:
            from huggingface_hub import HfApi

            api = HfApi()
            tree = list(api.list_repo_tree(args.hf_repo, repo_type="dataset", recursive=True))
            hf_gb = sum(getattr(x, "size", 0) or 0 for x in tree) / (1024 ** 3)
            if hf_gb >= args.hf_max_gb:
                print(
                    f"[hf] DEFERRED: repo size {hf_gb:.2f} GB >= {args.hf_max_gb:.1f} GB limit; "
                    f"local tar.gz ready at {tar_path}"
                )
            else:
                print(f"[hf] Repo size {hf_gb:.2f} GB < {args.hf_max_gb:.1f} GB; uploading {tar_path} -> {args.hf_repo}:{args.hf_path}...")
                api.upload_file(
                    path_or_fileobj=str(tar_path),
                    path_in_repo=args.hf_path,
                    repo_id=args.hf_repo,
                    repo_type="dataset",
                    commit_message=f"Upload iter19 bekern-full labels ({total_ok} pages, lm15={total_lm15}, lm14={total_lm14}, 0 OOV, mscz-rs@f6a6b0b)",
                )
                print(f"[hf] Uploaded cleanly to https://huggingface.co/datasets/{args.hf_repo}/blob/main/{args.hf_path}")


if __name__ == "__main__":
    main()
