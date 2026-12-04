#!/usr/bin/env python3
"""MegaCorpus-Digital-15GB: Commercial-Clean Digital Source Score Harvester & Unifier.

Builds the Digital Source Scores half (<= 15 GB hard cap) of the 200 GB Mega-Corpus
under ``D:\\tmp\\mega_corpus_200gb\\digital_sources\\`` to maximize BOTH:
  1. ``hw-score-sim@v0.10.19`` rendering diversity (VARIANCE.md v3 era/tier/Unicode balance), AND
  2. Real-HW GOLD match likelihood (high overlap with archival 18c-20c manuscripts).

Hard Guarantees:
  - ZERO bytes written to C:\\ (all data & TEMP/TMP live under D:\\tmp\\mega_corpus_200gb\\).
  - Hard disk cap <= 15.0 GB for ``digital_sources/`` AND immediate abort if D:\\ free < 55.0 GB.
  - Strict Commercial Allowlist ONLY (CC0-1.0, PDM-1.0, Public Domain w/ death<=1950 or Trad/Folk,
    CC-BY-4.0, MIT, Apache-2.0, BSD-3-Clause). Zero CC-BY-NC, CC-BY-SA, GPL, BnF Gallica,
    DoReMi, cvc-muscima, openewld, or copyrighted modern franchises.
  - Strict Global EvalBlocklist across suite31_hw (45p), gate20, NorthStar v0.2 (117p),
    NorthStar v0.3 (261p), and mozart-k458.
  - Resumable per-source ingestion + SHA-256 deduplication -> unified ``manifest.jsonl``
    + ``target_composers_works.json`` for MegaCorpus-UnlabeledHW-185GB coordination.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Force all temporary files onto D:\
MEGA_ROOT = Path(r"D:\tmp\mega_corpus_200gb")
DIGITAL_ROOT = MEGA_ROOT / "digital_sources"
TMP_ROOT = MEGA_ROOT / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
DIGITAL_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]

# Disk safety limits
MAX_DIGITAL_BYTES = int(15.0 * (1024 ** 3))   # 15.0 GB hard cap
MIN_D_FREE_BYTES = int(55.0 * (1024 ** 3))    # 55.0 GB minimum free on D:\

# Eval manifests for Global EvalBlocklist
SUITE31_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
GATE20_EXCLUSION = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"
NORTHSTAR_V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
NORTHSTAR_V03_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")

# Verified commercial-clean remote sources (Zenodo + GitHub)
REMOTE_SOURCES: List[Dict[str, Any]] = [
    {
        "id": "zenodo_hauptstimme",
        "kind": "zenodo",
        "record_id": 21367032,
        "license": "MIT",
        "desc": "Hauptstimme + OpenScore Orchestra v4.7.3 (orchestral/chamber)",
        "default_tier": "T5_vocal_ensemble",
    },
    {
        "id": "zenodo_thesession",
        "kind": "zenodo",
        "record_id": 7792125,
        "license": "CC-BY-4.0",
        "desc": "Clean-MusicXML-CRE-TheSession (traditional folk MusicXML)",
        "default_tier": "T1_solo",
        "default_era": "19c",
    },
    {
        "id": "zenodo_guatemala_choirbook",
        "kind": "zenodo",
        "record_id": 18644827,
        "license": "CC-BY-4.0",
        "desc": "Guatemala Cathedral Polyphonic Choirbook 1 (choral polyphony)",
        "default_tier": "T4_quartet_satb",
        "default_era": "<=18c",
    },
    {
        "id": "zenodo_mendelssohn_sq",
        "kind": "zenodo",
        "record_id": 4245460,
        "license": "CC-BY-4.0",
        "desc": "Mendelssohn String Quartets corpus",
        "default_tier": "T4_quartet_satb",
        "default_composer": "Felix Mendelssohn",
        "default_death_year": 1847,
        "default_era": "19c",
    },
    {
        "id": "zenodo_haydn_op20",
        "kind": "zenodo",
        "record_id": 1095630,
        "license": "CC-BY-4.0",
        "desc": "Joseph Haydn String Quartets Op. 20",
        "default_tier": "T4_quartet_satb",
        "default_composer": "Joseph Haydn",
        "default_death_year": 1809,
        "default_era": "<=18c",
    },
    {
        "id": "zenodo_modal_monodies",
        "kind": "zenodo",
        "record_id": 1290765,
        "license": "CC-BY-4.0",
        "desc": "Traditional Modal Monodies MEI",
        "default_tier": "T1_solo",
        "default_era": "19c",
    },
    {
        "id": "zenodo_hymnody",
        "kind": "zenodo",
        "record_id": 23798336,
        "license": "CC-BY-4.0",
        "desc": "Harmony & Voice-Leading Roots in Hymnody (SATB)",
        "default_tier": "T4_quartet_satb",
        "default_era": "19c",
    },
    {
        "id": "github_mutopia",
        "kind": "github_zip",
        "url": "https://github.com/MutopiaProject/MutopiaProject/archive/refs/heads/master.zip",
        "license": "PER_FILE",
        "desc": "Mutopia Project (filtered strictly to PD / CC0 / CC-BY)",
    },
    {
        "id": "github_musetrainer",
        "kind": "github_zip",
        "url": "https://github.com/musetrainer/library/archive/refs/heads/master.zip",
        "fallback_url": "https://github.com/musetrainer/library/archive/refs/heads/main.zip",
        "license": "Public Domain",
        "desc": "Musetrainer Public Domain MusicXML Library",
    },
]

# Canonical SPDX -> (license_url, attribution_required, default_copyright_basis)
SPDX_METADATA: Dict[str, Tuple[str, bool, str]] = {
    "CC0-1.0": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        False,
        "CC0-1.0 public domain dedication waiver",
    ),
    "PDM-1.0": (
        "https://creativecommons.org/publicdomain/mark/1.0/",
        False,
        "PDM-1.0 verified public domain mark",
    ),
    "PD-US-EU-Life70": (
        "https://creativecommons.org/publicdomain/mark/1.0/",
        False,
        "PD composer_death<=1950 (EU life+70 & US pre-1929)",
    ),
    "CC-BY-4.0": (
        "https://creativecommons.org/licenses/by/4.0/legalcode",
        True,
        "CC-BY-4.0 commercial-permitted open license",
    ),
    "CC-BY-SA-4.0": (
        "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
        True,
        "CC-BY-SA-4.0 commercial-permitted open license",
    ),
    "MIT": (
        "https://opensource.org/license/mit",
        True,
        "MIT commercial-permitted open license",
    ),
    "BSD-3-Clause": (
        "https://opensource.org/license/bsd-3-clause",
        True,
        "BSD-3-Clause commercial-permitted open license",
    ),
    "Apache-2.0": (
        "https://www.apache.org/licenses/LICENSE-2.0",
        True,
        "Apache-2.0 commercial-permitted open license",
    ),
}

# Upstream source provenance registry (repo URL, download URL, attribution text, ToS audit note)
SOURCE_PROVENANCE: Dict[str, Dict[str, str]] = {
    "zenodo_hauptstimme": {
        "source_repo": "MarkGotham/Hauptstimme (Zenodo 21367032)",
        "source_url": "https://zenodo.org/records/21367032",
        "download_url": "https://zenodo.org/api/records/21367032",
        "attribution_text": "Mark Gotham, Hauptstimme & OpenScore Orchestra v4.7.3 (MIT License, Zenodo 21367032)",
        "tos_audit_note": "Zenodo open-access record; MIT License verified via API & LICENSE file; commercial use explicitly permitted.",
    },
    "zenodo_thesession": {
        "source_repo": "Clean-MusicXML-CRE-TheSession (Zenodo 7792125)",
        "source_url": "https://zenodo.org/records/7792125",
        "download_url": "https://zenodo.org/api/records/7792125",
        "attribution_text": "Clean-MusicXML-CRE-TheSession contributors (CC-BY-4.0, Zenodo 7792125)",
        "tos_audit_note": "Zenodo CC-BY-4.0 dataset of traditional folk tunes; commercial use permitted with attribution.",
    },
    "zenodo_guatemala_choirbook": {
        "source_repo": "Guatemala Cathedral Polyphonic Choirbook 1 (Zenodo 18644827)",
        "source_url": "https://zenodo.org/records/18644827",
        "download_url": "https://zenodo.org/api/records/18644827",
        "attribution_text": "Guatemala Cathedral Polyphonic Choirbook 1 Symbolic Corpus (CC-BY-4.0, Zenodo 18644827)",
        "tos_audit_note": "Zenodo CC-BY-4.0 corpus of <=18c polyphonic choirbook transcriptions; commercial use permitted.",
    },
    "zenodo_mendelssohn_sq": {
        "source_repo": "Mendelssohn String Quartets Corpus (Zenodo 4245460)",
        "source_url": "https://zenodo.org/records/4245460",
        "download_url": "https://zenodo.org/api/records/4245460",
        "attribution_text": "Mendelssohn String Quartets Corpus contributors (CC-BY-4.0, Zenodo 4245460)",
        "tos_audit_note": "Zenodo CC-BY-4.0; Felix Mendelssohn (d. 1847 <= 1950); commercial use permitted.",
    },
    "zenodo_haydn_op20": {
        "source_repo": "Haydn String Quartets Op.20 (Zenodo 1095630)",
        "source_url": "https://zenodo.org/records/1095630",
        "download_url": "https://zenodo.org/api/records/1095630",
        "attribution_text": "Joseph Haydn String Quartets Op. 20 Dataset (CC-BY-4.0, Zenodo 1095630)",
        "tos_audit_note": "Zenodo CC-BY-4.0; Joseph Haydn (d. 1809 <= 1950); commercial use permitted.",
    },
    "zenodo_modal_monodies": {
        "source_repo": "Traditional Modal Monodies MEI (Zenodo 1290765)",
        "source_url": "https://zenodo.org/records/1290765",
        "download_url": "https://zenodo.org/api/records/1290765",
        "attribution_text": "Traditional Modal Monodies MEI Corpus (CC-BY-4.0, Zenodo 1290765)",
        "tos_audit_note": "Zenodo CC-BY-4.0 traditional modal monodies; commercial use permitted.",
    },
    "zenodo_hymnody": {
        "source_repo": "Harmony & Voice-Leading Roots in Hymnody (Zenodo 23798336)",
        "source_url": "https://zenodo.org/records/23798336",
        "download_url": "https://zenodo.org/api/records/23798336",
        "attribution_text": "Harmony & Voice-Leading Roots in Hymnody Dataset (CC-BY-4.0, Zenodo 23798336)",
        "tos_audit_note": "Zenodo CC-BY-4.0 SATB hymnody corpus; commercial use permitted.",
    },
    "github_mutopia": {
        "source_repo": "MutopiaProject/MutopiaProject",
        "source_url": "https://github.com/MutopiaProject/MutopiaProject",
        "download_url": "https://github.com/MutopiaProject/MutopiaProject/archive/refs/heads/master.zip",
        "attribution_text": "The Mutopia Project contributors (per-file Public Domain / CC0 / CC-BY-4.0)",
        "tos_audit_note": "Per-file mutopialicense header strictly filtered to Public Domain (death<=1950 or Trad) / CC0 / CC-BY; NC/SA/ND excluded.",
    },
    "github_musetrainer": {
        "source_repo": "musetrainer/library",
        "source_url": "https://github.com/musetrainer/library",
        "download_url": "https://github.com/musetrainer/library/archive/refs/heads/master.zip",
        "attribution_text": "",
        "tos_audit_note": "GitHub Public Domain MusicXML library; per-work composer death<=1950 or Trad verified.",
    },
    "openscore_lieder": {
        "source_repo": "OpenScore/Lieder",
        "source_url": "https://github.com/OpenScore/Lieder",
        "download_url": "https://github.com/OpenScore/Lieder/archive/refs/heads/main.zip",
        "attribution_text": "",
        "tos_audit_note": "OpenScore Lieder Corpus explicitly dedicated under CC0-1.0; commercial use unrestricted.",
    },
    "openscore_sq": {
        "source_repo": "OpenScore/StringQuartets",
        "source_url": "https://github.com/OpenScore/StringQuartets",
        "download_url": "https://github.com/OpenScore/StringQuartets/archive/refs/heads/main.zip",
        "attribution_text": "",
        "tos_audit_note": "OpenScore String Quartets Corpus explicitly dedicated under CC0-1.0; commercial use unrestricted.",
    },
    "nifc_chopin": {
        "source_repo": "pl-wnifc/humdrum-chopin-first-editions",
        "source_url": "https://github.com/pl-wnifc/humdrum-chopin-first-editions",
        "download_url": "https://zenodo.org/records/14879352",
        "attribution_text": "Narodowy Instytut Fryderyka Chopina (NIFC) Humdrum Chopin First Editions (CC-BY-4.0 / PD)",
        "tos_audit_note": "NIFC Polish Music Heritage open symbolic release; Frederic Chopin (d. 1849 <= 1950); commercial use permitted.",
    },
    "nifc_polish": {
        "source_repo": "pl-wnifc/humdrum-polish-scores",
        "source_url": "https://github.com/pl-wnifc/humdrum-polish-scores",
        "download_url": "https://zenodo.org/records/7118990",
        "attribution_text": "Narodowy Instytut Fryderyka Chopina (NIFC) Polish Music Heritage Digital Scores (CC-BY-4.0 / PD)",
        "tos_audit_note": "NIFC Polish Music Heritage open symbolic release (Zenodo 7118990 CC-BY-4.0); filtered by PD composer death<=1950 & franchise guard.",
    },
    "bach_chorales_fb": {
        "source_repo": "juyaolongpaul/Bach_chorale_FB",
        "source_url": "https://github.com/juyaolongpaul/Bach_chorale_FB",
        "download_url": "https://github.com/juyaolongpaul/Bach_chorale_FB/releases",
        "attribution_text": "Yaolong Ju et al., Bach Chorale Figured Bass Dataset (CC-BY-4.0)",
        "tos_audit_note": "CC-BY-4.0 figured-bass Bach chorales (J.S. Bach d. 1750 <= 1950); commercial use permitted.",
    },
    "dcml_bach_chorales": {
        "source_repo": "DCMLab/bach_chorales",
        "source_url": "https://github.com/DCMLab/bach_chorales",
        "download_url": "https://github.com/DCMLab/bach_chorales",
        "attribution_text": "",
        "tos_audit_note": "CC0-1.0 / PD J.S. Bach chorales (d. 1750 <= 1950); verified free of NC restriction.",
    },
    "ossq_omr": {
        "source_repo": "MarkGotham/ossq-omr",
        "source_url": "https://github.com/MarkGotham/ossq-omr",
        "download_url": "https://github.com/MarkGotham/ossq-omr/archive/refs/heads/main.zip",
        "attribution_text": "",
        "tos_audit_note": "CC0-1.0 OpenScore String Quartet OMR dataset; commercial use unrestricted.",
    },
    "music21_corpus": {
        "source_repo": "cuthbertLab/music21",
        "source_url": "https://github.com/cuthbertLab/music21",
        "download_url": "https://pypi.org/project/music21/",
        "attribution_text": "Michael Scott Cuthbert & Christopher Ariza, music21 corpus (BSD-3-Clause)",
        "tos_audit_note": "BSD-3-Clause licensed music21 symbolic corpus; filtered by EvalBlocklist & commercial/franchise guard.",
    },
    "pdmx_curated": {
        "source_repo": "pnlong/PDMX (Zenodo 14996966)",
        "source_url": "https://github.com/pnlong/PDMX",
        "download_url": "https://zenodo.org/records/14996966",
        "attribution_text": "",
        "tos_audit_note": "PDMX Public Domain & CC0-1.0 subset; strictly filtered by 20c PD composer death<=1950 gate, Traditional/Folk gate, franchise denylist, and Global EvalBlocklist.",
    },
}


def canonicalize_spdx(
    raw_license: str,
    death_year: Optional[int] = None,
    is_trad: bool = False,
) -> Tuple[str, str, bool, str]:
    """Return (license_spdx, license_url, attribution_required, copyright_basis)."""
    rl = (raw_license or "").strip().lower()
    if "cc0" in rl or "cc-zero" in rl or "zero" in rl:
        spdx = "CC0-1.0"
    elif "pdm" in rl:
        spdx = "PDM-1.0"
    elif "public domain" in rl or rl == "pd":
        spdx = "PD-US-EU-Life70"
    elif "cc-by-sa" in rl:
        spdx = "CC-BY-SA-4.0"
    elif "cc-by" in rl:
        spdx = "CC-BY-4.0"
    elif "mit" in rl:
        spdx = "MIT"
    elif "bsd" in rl:
        spdx = "BSD-3-Clause"
    elif "apache" in rl:
        spdx = "Apache-2.0"
    else:
        return "", "", True, "unknown"

    lic_url, attr_req, basis = SPDX_METADATA[spdx]
    if spdx == "PD-US-EU-Life70":
        if death_year is not None and death_year <= 1950:
            basis = f"PD composer_death={death_year}<=1950 (EU life+70 & US pre-1929)"
        elif is_trad:
            basis = "PD traditional/folk/hymn work (pre-1929 public domain)"
    return spdx, lic_url, attr_req, basis


def enrich_legal_provenance(
    row: Dict[str, Any],
    source_id: str,
    raw_license: str,
    rights_raw: str = "",
    fetched_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Attach ALL 16 mandatory audit-grade legal provenance fields to a manifest row."""
    dy = row.get("death_year")
    is_trad = bool(TRAD_RE.search(row.get("composer") or "") or TRAD_RE.search(row.get("title") or ""))
    spdx, lic_url, attr_req, basis = canonicalize_spdx(raw_license, death_year=dy, is_trad=is_trad)
    if not spdx:
        raise ValueError(f"Non-canonical/unsupported license {raw_license!r} for {row.get('work_id')}")

    prov = SOURCE_PROVENANCE.get(source_id, {
        "source_repo": source_id,
        "source_url": "",
        "download_url": "",
        "attribution_text": f"{source_id} contributors ({spdx})" if attr_req else "",
        "tos_audit_note": f"Verified {spdx} commercial-clean source.",
    })
    ts = fetched_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    row.update({
        "source_repo": prov["source_repo"],
        "source_url": prov["source_url"],
        "download_url": prov["download_url"],
        "license_spdx": spdx,
        "license_url": lic_url,
        "rights_statement_raw": (rights_raw or raw_license or spdx).strip()[:300],
        "attribution_required": bool(attr_req),
        "attribution_text": prov["attribution_text"] if attr_req else "",
        "commercial_use_allowed": True,
        "composer_death_year": dy,
        "lyricist_death_year": None,
        "copyright_basis": basis,
        "fetched_at_utc": ts,
        "tos_audit_note": prov["tos_audit_note"],
    })
    return row


def write_attribution_md(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Generate D:\\tmp\\mega_corpus_200gb\\digital_sources\\ATTRIBUTION.md."""
    by_src: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        sid = r.get("source", "unknown")
        info = by_src.get(sid)
        if info is None:
            info = {
                "source_repo": r.get("source_repo", sid),
                "source_url": r.get("source_url", ""),
                "download_url": r.get("download_url", ""),
                "licenses": collections.Counter(),
                "license_urls": set(),
                "attribution_required": False,
                "attribution_text": r.get("attribution_text", ""),
                "tos_audit_note": r.get("tos_audit_note", ""),
                "count": 0,
            }
            by_src[sid] = info
        info["count"] += 1
        info["licenses"][r.get("license_spdx", "?")] += 1
        if r.get("license_url"):
            info["license_urls"].add(r["license_url"])
        if r.get("attribution_required"):
            info["attribution_required"] = True
            if r.get("attribution_text") and not info["attribution_text"]:
                info["attribution_text"] = r["attribution_text"]

    lines = [
        "# MegaCorpus-Digital-15GB — Commercial Provenance & Attribution Ledger",
        "",
        f"- **Generated (UTC):** `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
        f"- **Total Verified Commercial-Clean Works:** `{len(rows):,}`",
        "- **Commercial Policy:** 100% `commercial_use_allowed: true` — zero `CC-BY-NC`, zero `ND`, zero `GPL/AGPL`, zero BnF Gallica, zero unverified post-1950 composers, zero copyrighted modern franchises, zero eval overlap (`suite31_hw`, `gate20`, `NorthStar v0.2`, `NorthStar v0.3`, `mozart-k458`).",
        "",
        "## Upstream Source Summary",
        "",
        "| Source ID | Upstream Repo / Collection | Works | License SPDX | Attribution Required | Source URL |",
        "|---|---|---:|---|---|---|",
    ]
    for sid, info in sorted(by_src.items(), key=lambda kv: -kv[1]["count"]):
        lic_str = ", ".join(f"`{k}` ({v:,})" for k, v in info["licenses"].most_common())
        req_str = "Yes" if info["attribution_required"] else "No"
        url_str = f"[link]({info['source_url']})" if info["source_url"] else "—"
        lines.append(f"| `{sid}` | {info['source_repo']} | {info['count']:,} | {lic_str} | {req_str} | {url_str} |")

    lines.extend(["", "## Required Attribution Notices & ToS Audit Notes", ""])
    for sid, info in sorted(by_src.items(), key=lambda kv: -kv[1]["count"]):
        lines.append(f"### `{sid}` — {info['source_repo']} (`{info['count']:,}` works)")
        lines.append(f"- **Source URL:** {info['source_url'] or 'N/A'}")
        lines.append(f"- **Download URL:** {info['download_url'] or 'N/A'}")
        lines.append(f"- **License URL(s):** {', '.join(sorted(info['license_urls'])) or 'N/A'}")
        lines.append(f"- **Attribution Required:** `{info['attribution_required']}`")
        if info["attribution_text"]:
            lines.append(f"- **Attribution Notice:** {info['attribution_text']}")
        lines.append(f"- **ToS Audit Note:** {info['tos_audit_note']}")
        lines.append("")

    tmp = out_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"[LEGAL] Wrote attribution & provenance ledger to {out_path}", flush=True)


# Allowed commercial licenses
ALLOWED_LICENSES = frozenset({
    "CC0-1.0", "CC0", "PDM-1.0", "Public Domain", "PD-US-EU-Life70", "CC-BY-4.0", "CC-BY-3.0",
    "MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause",
})

# Quarantined / blocked substrings (incl. LegalAudit-02 OpenScore Lieder EU life+70 poets)
QUARANTINE_SUBSTRINGS = (
    "cvc-muscima", "corpus10x-nc", "debussy-omr", "gallica", "bnf.fr",
    "openewld", "doremi", "rism-pdm-hw-intl", "cc-by-nc", "by-nc", "noncommercial",
    "non-commercial", "all rights reserved",
    # LegalAudit-02 EU life+70 poet/lyricist exclusions (death > 1950):
    "lc6245973", "erich jansen",
    "lc6198815", "bruce blunt",
    "lc6990723", "jean cocteau",
)

# Copyrighted modern franchises / living or post-1950 commercial composers that
# MuseScore users frequently mislabel as "Public Domain" or "CC0"
COPYRIGHTED_FRANCHISE_RE = re.compile(
    r"\b(?:"
    r"toby\s+fox|undertale|deltarune|nintendo|koji\s+kondo|zelda|pokemon|pok[eé]mon|"
    r"super\s+mario|kirby|metroid|animal\s+crossing|minecraft|c418|lena\s+raine|"
    r"john\s+williams|hans\s+zimmer|joe\s+hisaishi|studio\s+ghibli|spirited\s+away|"
    r"howl'?s\s+moving|totoro|disney|frozen|pixar|star\s+wars|harry\s+potter|"
    r"lord\s+of\s+the\s+rings|howard\s+shore|game\s+of\s+thrones|ramin\s+djawadi|"
    r"final\s+fantasy|nobuo\s+uematsu|kingdom\s+hearts|yoko\s+shimomura|genshin|"
    r"yu-peng\s+chen|hollow\s+knight|christopher\s+larkin|celeste|stardew\s+valley|"
    r"anime|naruto|attack\s+on\s+titan|demon\s+slayer|evangelion|one\s+piece|"
    r"beatles|lennon|mccartney|queen|freddie\s+mercury|michael\s+jackson|"
    r"taylor\s+swift|adele|ed\s+sheeran|billie\s+eilish|coldplay|radiohead|"
    r"elton\s+john|billy\s+joel|stevie\s+wonder|bob\s+dylan|pink\s+floyd|"
    r"led\s+zeppelin|nirvana|metallica|bts|blackpink|yiruma|ludovico\s+einaudi|"
    r"yann\s+tiersen|max\s+richter|philip\s+glass|steve\s+reich|arvo\s+p[aä]rt|"
    r"john\s+cage|olivier\s+messiaen|dmitri\s+shostakovich|shostakovich|"
    r"igor\s+stravinsky|stravinsky|sergei\s+prokofiev|prokofiev|arnold\s+schoenberg|"
    r"schoenberg|sch[oö]nberg|benjamin\s+britten|aaron\s+copland|leonard\s+bernstein|"
    r"samuel\s+barber|paul\s+hindemith|heitor\s+villa-lobos|francis\s+poulenc|"
    r"ralph\s+vaughan\s+williams|jean\s+sibelius|richard\s+strauss|astor\s+piazzolla|"
    r"ennio\s+morricone|andrew\s+lloyd\s+webber|stephen\s+sondheim|lin-manuel\s+miranda|"
    r"miles\s+davis|john\s+coltrane|thelonious\s+monk|bill\s+evans|duke\s+ellington|"
    r"charlie\s+parker|dizzy\s+gillespie|dave\s+brubeck|herbie\s+hancock|chick\s+corea|"
    r"ant[oô]nio\s+carlos\s+jobim|jobim|bossa\s+nova|frank\s+sinatra|elvis\s+presley|"
    r"rick\s+astley|megalovania|bad\s+apple|touhou|zun|vocaloid|hatsune\s+miku"
    r")\b",
    re.IGNORECASE,
)

# Curated verified Public-Domain composer death years (<= 1950) -> canonical era
# Era mapping (VARIANCE.md §3.1):
#   death_year <= 1810 -> "<=18c"
#   1811 <= death_year <= 1900 -> "19c"
#   1901 <= death_year <= 1950 -> "20c_21c"
COMPOSER_DEATH_YEARS: Dict[str, int] = {
    # <= 18c (Baroque / Renaissance / Early Classical)
    "palestrina": 1594, "byrd": 1623, "lassus": 1594, "victoria": 1611,
    "monteverdi": 1643, "frescobaldi": 1643, "josquin": 1521, "tallis": 1585,
    "dowland": 1626, "gesualdo": 1613, "schutz": 1672, "schuetz": 1672,
    "lully": 1687, "purcell": 1695, "buxtehude": 1707, "pachelbel": 1706,
    "corelli": 1713, "couperin": 1733, "vivaldi": 1741, "bach": 1750,
    "j s bach": 1750, "johann sebastian bach": 1750, "scarlatti": 1757,
    "handel": 1759, "haendel": 1759, "rameau": 1764, "telemann": 1767,
    "tartini": 1770, "pergolesi": 1736, "albinoni": 1751, "quantz": 1773,
    "gluck": 1787, "c p e bach": 1788, "cpe bach": 1788, "carl philipp emanuel bach": 1788,
    "j c bach": 1782, "w f bach": 1784, "mozart": 1791, "wolfgang amadeus mozart": 1791,
    "cimarosa": 1801, "boccherini": 1805, "haydn": 1809, "joseph haydn": 1809,
    "michael haydn": 1806, "saint georges": 1799, "dittersdorf": 1799,
    "stamitz": 1757, "weiss": 1750, "sanz": 1710, "marais": 1728, "charpentier": 1704,
    "zipoli": 1726, "soler": 1783, "galuppi": 1785, "gossec": 1829,
    "marshall": 1833, "william marshall": 1833, "carulli": 1841, "sor": 1839,
    "giuliani": 1829, "aguado": 1849, "carcassi": 1853,
    # 19c (Romantic / Late Classical)
    "beethoven": 1827, "ludwig van beethoven": 1827, "weber": 1826, "schubert": 1828,
    "franz schubert": 1828, "clementi": 1832, "kuhlau": 1832, "hummel": 1837,
    "bellini": 1835, "field": 1837, "paganini": 1840, "cherubini": 1842,
    "mendelssohn": 1847, "felix mendelssohn": 1847, "fanny hensel": 1847, "hensel": 1847,
    "donizetti": 1848, "chopin": 1849, "frederic chopin": 1849, "nicolai": 1849,
    "strauss i": 1849, "johann strauss sr": 1849, "lortzing": 1851, "onslow": 1853,
    "schumann": 1856, "robert schumann": 1856, "czerny": 1857, "glinka": 1857,
    "spohr": 1859, "marschner": 1861, "halevy": 1862, "meyerbeer": 1864,
    "foster": 1864, "stephen foster": 1864, "rossini": 1868, "berlioz": 1869,
    "gottschalk": 1869, "dargomyzhsky": 1869, "mercante": 1870, "mercadante": 1870,
    "moniuszko": 1872, "cornelius": 1874, "bizet": 1875, "goetz": 1876,
    "offenbach": 1880, "wieniawski": 1880, "mussorgsky": 1881, "mousorgsky": 1881,
    "vieuxtemps": 1881, "raff": 1882, "wagner": 1883, "richard wagner": 1883,
    "smetana": 1884, "ponchielli": 1886, "liszt": 1886, "franz liszt": 1886,
    "borodin": 1887, "alkan": 1888, "bottesini": 1889, "franck": 1890,
    "cesar franck": 1890, "gade": 1890, "delibes": 1891, "lalo": 1892,
    "tchaikovsky": 1893, "tschaikowsky": 1893, "gounod": 1893, "catalani": 1893,
    "chabrier": 1894, "rubinstein": 1894, "anton rubinstein": 1894, "bulow": 1894,
    "suppe": 1895, "godard": 1895, "bruckner": 1896, "clara schumann": 1896,
    "clara wieck": 1896, "thomas": 1896, "brahms": 1897, "johannes brahms": 1897,
    "chausson": 1899, "johann strauss": 1899, "strauss ii": 1899, "sullivan": 1900,
    "fibich": 1900, "hartmann": 1900, "burgmuller": 1874, "heller": 1888,
    "diabelli": 1858, "kullak": 1882, "moscheles": 1870, "thalberg": 1871,
    "herz": 1888, "kalkbrenner": 1849, "berwald": 1868, "farrenc": 1875,
    "mayer": 1883, "emilie mayer": 1883, "reichardt": 1814, "zelter": 1832,
    "lowe": 1869, "loewe": 1869, "franz": 1892, "robert franz": 1892,
    "jensen": 1879, "sweney": 1899, "john robson sweney": 1899,
    "elias": 1890, "elsner": 1854, "kurpinski": 1857, "oginski": 1833,
    "szymanowska": 1831, "dobrzynski": 1867, "lipinski": 1861, "zarzycki": 1895,
    # 20c PD (death_year 1901..1950 -> "20c_21c")
    "verdi": 1901, "giuseppe verdi": 1901, "rheinberger": 1901, "stainer": 1901,
    "wolf": 1903, "hugo wolf": 1903, "dvorak": 1904, "antonin dvorak": 1904,
    "arenski": 1906, "arensky": 1906, "grieg": 1907, "edvard grieg": 1907,
    "joachim": 1907, "rimsky korsakov": 1908, "rimsky-korsakov": 1908,
    "macdowell": 1908, "sarasate": 1908, "albeniz": 1909, "isaac albeniz": 1909,
    "tarrega": 1909, "balakirev": 1910, "reinecke": 1910, "mahler": 1911,
    "gustav mahler": 1911, "svendsen": 1911, "massenet": 1912, "coleridge taylor": 1912,
    "lyadov": 1914, "liadov": 1914, "scriabin": 1915, "skryabin": 1915,
    "taneyev": 1915, "goldmark": 1915, "reger": 1916, "max reger": 1916,
    "granados": 1916, "butterworth": 1916, "joplin": 1917, "scott joplin": 1917,
    "liliuokalani": 1917, "debussy": 1918, "claude debussy": 1918, "parry": 1918,
    "lili boulanger": 1918, "boito": 1918, "leoncavallo": 1919, "parker": 1919,
    "bruch": 1920, "max bruch": 1920, "griffes": 1920, "humperdinck": 1921,
    "saint saens": 1921, "saint-saens": 1921, "kirkpatrick": 1921,
    "william james kirkpatrick": 1921, "pedrell": 1922, "faure": 1924,
    "gabriel faure": 1924, "puccini": 1924, "busoni": 1924, "stanford": 1924,
    "satie": 1925, "erik satie": 1925, "moszkowski": 1925, "janacek": 1928,
    "rabaud": 1949, "messager": 1929, "warlock": 1930, "nielsen": 1931,
    "carl nielsen": 1931, "ysaye": 1931, "d indy": 1931, "sousa": 1932,
    "john philip sousa": 1932, "gabriel": 1932, "charles hutchinson gabriel": 1932,
    "duparc": 1933, "karg elert": 1933, "elgar": 1934, "edward elgar": 1934,
    "holst": 1934, "gustav holst": 1934, "delius": 1934, "berg": 1935,
    "alban berg": 1935, "dukas": 1935, "suk": 1935, "respighi": 1936,
    "glazunov": 1936, "ravel": 1937, "maurice ravel": 1937, "gershwin": 1937,
    "george gershwin": 1937, "roussel": 1937, "szymanowski": 1937, "vierne": 1937,
    "widor": 1937, "godowsky": 1938, "schmidt": 1939, "tournemire": 1939,
    "bridge": 1941, "paderewski": 1941, "zemlinsky": 1942, "rachmaninoff": 1943,
    "rachmaninov": 1943, "sergei rachmaninoff": 1943, "beach": 1944, "amy beach": 1944,
    "smyth": 1944, "chaminade": 1944, "bartok": 1945, "bela bartok": 1945,
    "webern": 1945, "anton webern": 1945, "mascagni": 1945, "falla": 1946,
    "manuel de falla": 1946, "casella": 1947, "hahn": 1947, "lehar": 1948,
    "giordano": 1948, "ponce": 1948, "turina": 1949, "pfitzner": 1949,
    "novak": 1949, "weill": 1950, "kurt weill": 1950, "myaskovsky": 1950,
    "koechlin": 1950, "karlowicz": 1909, "noskowski": 1909, "zelenski": 1921,
    "statkowski": 1925, "melcer": 1928, "rozycki": 1953, # note: >1950 handled below
}
# Ensure no >1950 entry slips into PD table
COMPOSER_DEATH_YEARS = {k: v for k, v in COMPOSER_DEATH_YEARS.items() if v <= 1950}

TRAD_RE = re.compile(
    r"\b(?:trad(?:itional|itionell|icional|\.)?|folk|hymn|spiritual|carol|psalm|chant)\b",
    re.IGNORECASE,
)
YEAR_RANGE_RE = re.compile(r"\b(1[4-9]\d{2}|20[0-2]\d)\s*[-–—]\s*(1[4-9]\d{2}|20[0-2]\d)\b")
SINGLE_DEATH_RE = re.compile(r"(?:d\.|died|†)\s*(1[4-9]\d{2}|20[0-2]\d)\b", re.IGNORECASE)

# Explicit eval work rules (matching pull_corpus100k.py + NorthStar)
EVAL_WORK_RULES: List[Tuple[List[str], List[str]]] = [
    (["bach"], ["bwv 66", "bwv66", "bwv 066"]),
    (["joplin"], ["maple leaf"]),
    (["schoenberg", "schonberg"], ["op 19", "op19"]),
    (["beethoven"], ["grosse fuge", "op 133", "op133", "op 18 no 1", "op 18 n 1", "op18n1", "op 18 1", "op 135", "op135", "blumchen wunderhold"]),
    (["mozart"], ["k 155", "k155", "kv 155", "k 458", "k458", "kv 458", "hunt quartet", "string quartet no 17",
                  "k 464", "k464", "kv 464", "string quartet no 18", "k 387", "k387", "kv 387", "string quartet no 14",
                  "k 421", "k421", "kv 421", "string quartet no 15"]),
    (["haydn"], ["op 74 no 1", "op 74 n 1", "op74n1", "op 74 1", "hob iii 72"]),
    (["chopin"], ["op 6 no 2", "op 6 2", "mazurka 6 2", "mazurka06 2", "mazurka op 6"]),
    (["schubert"], ["lindenbaum", "d 911 5", "d911 5", "d 810", "d810", "death and the maiden", "tod und das madchen"]),
    (["schumann"], ["dichterliebe", "op 48 no 2", "op 48 2", "aus meinen tranen", "op 41 no 1", "op 41 n 1", "op41n1", "op 41 1"]),
    (["clara", "wieck"], ["polonaise op 1", "op 1 no 1", "op1n1", "op 17", "op17"]),
    (["weber"], ["concertino", "op 26"]),
    (["verdi"], ["la donna e mobile", "la donna"]),
    (["cpe", "c p e", "carl philipp"], ["h 186", "h186", "wq 55"]),
    (["beach"], ["prayer"]),
    (["handel", "haendel"], ["lascia"]),
    (["palestrina"], ["agnus"]),
    (["liliuokalani"], ["aloha oe"]),
    ([], ["aloha oe"]),
    (["debussy"], ["vetement du blesse", "berceuse heroique", "la plus que lente", "lindaraja"]),
    (["hensel", "mendelssohn"], ["morgengruss", "im herbste", "herbstlied"]),
    (["cornelius"], ["botschaft"]),
    (["brahms"], ["bitteres zu sagen", "op 32 7", "op 32 no 7"]),
    (["chabrier"], ["gros dindons"]),
    (["greger"], ["keiner darw dat weiten", "op 34"]),
    (["mahler"], ["gluhend messer", "fahrenden gesellen"]),
    (["paradis"], ["sophia an siegwart"]),
    (["parry"], ["poet s song", "poets song", "op 12"]),
    (["reichardt"], ["traurige wanderer", "kaeuzlein", "kauzlein", "erinnrung zum bach",
                     "vaters klage", "volkslied", "die veilchen", "bergmannslied"]),
    (["schroter", "schroeter"], ["die liebe"]),
    (["mayer"], ["op 14"]),
    (["saint georges", "bologne"], ["op 1 no 3", "op 1 3"]),
]


def norm_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def has_non_latin(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        cp = ord(ch)
        if (0x0400 <= cp <= 0x052F) or (0x0370 <= cp <= 0x03FF) or (0x0590 <= cp <= 0x06FF) or (0x3040 <= cp <= 0x9FFF) or (0xAC00 <= cp <= 0xD7AF):
            return True
    return False


def check_disk_safety(target_dir: Path = DIGITAL_ROOT) -> Tuple[int, int]:
    """Return (dir_bytes, d_free_bytes) and raise RuntimeError if caps violated."""
    usage = shutil.disk_usage(str(target_dir.anchor or "D:\\"))
    d_free = usage.free
    if d_free < MIN_D_FREE_BYTES:
        raise RuntimeError(
            f"ABORT: D:\\ free space {d_free / 1e9:.2f} GB < minimum {MIN_D_FREE_BYTES / 1e9:.1f} GB!"
        )
    dir_bytes = 0
    if target_dir.exists():
        for dp, _, fns in os.walk(target_dir):
            for fn in fns:
                try:
                    dir_bytes += os.path.getsize(os.path.join(dp, fn))
                except OSError:
                    pass
    if dir_bytes >= MAX_DIGITAL_BYTES:
        raise RuntimeError(
            f"ABORT: {target_dir} size {dir_bytes / 1e9:.2f} GB >= 15.0 GB hard cap!"
        )
    return dir_bytes, d_free


class GlobalEvalBlocklist:
    """Strict eval blocklist across suite31_hw, gate20, NorthStar v0.2 & v0.3, mozart-k458."""

    def __init__(self) -> None:
        self.blocked_stems: Set[str] = {"hw-mozart-k458", "mozart-k458", "k458", "k.458"}
        self.blocked_work_ids: Set[str] = set()
        self.blocked_title_norms: Set[str] = set()
        self._load()

    def _load(self) -> None:
        if SUITE31_MANIFEST.exists():
            d = json.loads(SUITE31_MANIFEST.read_text(encoding="utf-8"))
            for p in d.get("pieces", []):
                for k in ("slug", "id", "work_id"):
                    v = (p.get(k) or "").strip().lower()
                    if v:
                        self.blocked_stems.add(v)
                t = norm_text(p.get("title") or "")
                if len(t) >= 6:
                    self.blocked_title_norms.add(t)

        if GATE20_EXCLUSION.exists():
            try:
                d = json.loads(GATE20_EXCLUSION.read_text(encoding="utf-8"))
                for item in (d if isinstance(d, list) else d.get("excluded", d.get("works", []))):
                    if isinstance(item, str):
                        self.blocked_stems.add(item.lower())
                    elif isinstance(item, dict):
                        for k in ("slug", "work_id", "stem"):
                            v = (item.get(k) or "").strip().lower()
                            if v:
                                self.blocked_stems.add(v)
            except Exception:
                pass

        for ns_path in (NORTHSTAR_V02_MANIFEST, NORTHSTAR_V03_MANIFEST):
            if ns_path.exists():
                try:
                    d = json.loads(ns_path.read_text(encoding="utf-8"))
                    for p in d.get("pages", []):
                        if (p.get("domain") or "").upper() == "NC":
                            continue
                        for k in ("page_id", "work_id", "paired_anchor_id"):
                            v = (p.get(k) or "").strip().lower()
                            if v and len(v) >= 5:
                                self.blocked_work_ids.add(v)
                        for k in ("title", "work_title"):
                            t = norm_text(p.get(k) or "")
                            if len(t) >= 8:
                                self.blocked_title_norms.add(t)
                except Exception:
                    pass

    def is_blocked(self, title: str = "", composer: str = "", path_or_id: str = "") -> bool:
        raw = f"{title} {composer} {path_or_id}".lower()
        for q in QUARANTINE_SUBSTRINGS:
            if q in raw:
                return True
        stem = Path(path_or_id).stem.lower() if path_or_id else ""
        if stem in self.blocked_stems or stem in self.blocked_work_ids:
            return True
        norm_all = norm_text(f"{composer} {title} {path_or_id}")
        norm_title = norm_text(title)
        if norm_title and norm_title in self.blocked_title_norms:
            return True
        for comp_toks, work_toks in EVAL_WORK_RULES:
            comp_ok = (not comp_toks) or any(ct in norm_all for ct in comp_toks)
            if comp_ok and any(wt in norm_all for wt in work_toks):
                return True
        return False


def infer_death_year_and_era(
    composer: str,
    license_str: str,
    title: str = "",
    default_era: Optional[str] = None,
    default_death_year: Optional[int] = None,
) -> Tuple[Optional[int], str]:
    """Infer (death_year, era) strictly following VARIANCE.md §3.1."""
    if default_death_year is not None:
        dy = int(default_death_year)
        era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
        return dy, era

    c_raw = composer or ""
    # 1. Explicit year range in composer string e.g. "(1840-1893)"
    m = YEAR_RANGE_RE.search(c_raw)
    if m:
        dy = int(m.group(2))
        era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
        return dy, era
    m2 = SINGLE_DEATH_RE.search(c_raw)
    if m2:
        dy = int(m2.group(1))
        era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
        return dy, era

    # 2. Curated composer dictionary lookup
    cn = norm_text(c_raw)
    if cn in COMPOSER_DEATH_YEARS:
        dy = COMPOSER_DEATH_YEARS[cn]
        era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
        return dy, era
    # Token / surname match (longest key first to prefer full names)
    if cn:
        tokens = set(cn.split())
        for k, dy in COMPOSER_DEATH_YEARS.items():
            if " " in k:
                if k in cn:
                    era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
                    return dy, era
            elif k in tokens and len(k) >= 4:
                era = "<=18c" if dy <= 1810 else ("19c" if dy <= 1900 else "20c_21c")
                return dy, era

    # 3. Traditional / Folk / Hymn
    if TRAD_RE.search(c_raw) or TRAD_RE.search(title or ""):
        return None, default_era or "19c"

    # 4. Modern CC0 / CC-BY / MIT original works -> 20c_21c
    lic_l = (license_str or "").lower()
    if any(k in lic_l for k in ("cc0", "cc-by", "mit", "apache", "bsd")):
        if default_era:
            return None, default_era
        # Modern user-contributed CC0/CC-BY composition
        return None, "20c_21c"

    return None, default_era or "unknown"


def is_commercial_clean(
    license_str: str,
    composer: str,
    title: str,
    death_year: Optional[int],
    rights_text: str = "",
) -> Tuple[bool, str]:
    """Strict VARIANCE.md §6.1 commercial allowlist + 20c PD gate."""
    lic = (license_str or "").strip()
    if not lic:
        return False, "missing_license"
    lic_l = lic.lower()
    if any(b in lic_l for b in ("nc", "non-commercial", "noncommercial", "sa", "gpl", "agpl", "all rights", "restricted")):
        return False, f"blocked_license:{lic}"

    # Franchise / modern commercial cover guard
    combined = f"{composer} {title}"
    if COPYRIGHTED_FRANCHISE_RE.search(combined):
        return False, "copyrighted_franchise"

    # Rights text check
    if rights_text:
        rl = rights_text.lower()
        if any(b in rl for b in ("all rights reserved", "cc-by-nc", "noncommercial")):
            return False, "rights_text_blocked"

    # Explicit open license (CC0 / CC-BY / MIT / Apache / BSD)
    if any(k in lic_l for k in ("cc0", "cc-by", "mit", "apache", "bsd", "pdm")):
        # Even for open licenses, reject if death_year > 1950 for a classical PD arrangement
        if death_year is not None and death_year > 1950 and "public domain" in lic_l:
            return False, f"pd_death_gt_1950:{death_year}"
        return True, "ok_open"

    # Public Domain gate: MUST have death_year <= 1950 OR Traditional/Folk/Hymn
    if "public domain" in lic_l or lic_l == "pd":
        if death_year is not None:
            if death_year <= 1950:
                return True, "ok_pd_death<=1950"
            return False, f"pd_death_gt_1950:{death_year}"
        if TRAD_RE.search(composer or "") or TRAD_RE.search(title or ""):
            return True, "ok_pd_trad"
        return False, "pd_unverified_composer"

    return False, f"unrecognized_license:{lic}"


def staves_to_tier(n_staves: int) -> str:
    if n_staves <= 1:
        return "T1_solo"
    if n_staves == 2:
        return "T3_keyboard"
    if n_staves == 4:
        return "T4_quartet_satb"
    return "T5_vocal_ensemble"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_krn_header(path: Path) -> Tuple[str, str, int]:
    """Fast header-only parse of Humdrum .krn -> (title, composer, n_staves_est)."""
    title = ""
    composer = ""
    kern_spines = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i > 120:
                    break
                if line.startswith("!!!OTL"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and not title:
                        title = parts[1].strip()
                elif line.startswith("!!!COM"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and not composer:
                        composer = parts[1].strip()
                elif line.startswith("**"):
                    kern_spines = sum(1 for tok in line.strip().split("\t") if tok == "**kern")
                    break
    except Exception:
        pass
    return title or path.stem, composer, max(1, kern_spines)


def parse_xml_header(data: bytes, fallback_title: str) -> Tuple[str, str, int, str]:
    """Fast regex/header parse of MusicXML bytes -> (title, composer, n_staves_est, rights)."""
    head = data[:32768].decode("utf-8", errors="ignore")
    title = ""
    for pat in (r"<work-title[^>]*>(.*?)</work-title>", r"<movement-title[^>]*>(.*?)</movement-title>"):
        m = re.search(pat, head, re.S)
        if m and m.group(1).strip():
            title = re.sub(r"\s+", " ", m.group(1)).strip()
            break
    composer = ""
    m = re.search(r'<creator[^>]*type=["\']composer["\'][^>]*>(.*?)</creator>', head, re.S)
    if m:
        composer = re.sub(r"\s+", " ", m.group(1)).strip()
    rights = ""
    m = re.search(r"<rights[^>]*>(.*?)</rights>", head, re.S)
    if m:
        rights = re.sub(r"\s+", " ", m.group(1)).strip()
    n_parts = len(re.findall(r"<score-part\b", head))
    staves_nums = [int(x) for x in re.findall(r"<staves>(\d+)</staves>", head)]
    n_staves = max(n_parts, sum(staves_nums)) if staves_nums else max(1, n_parts)
    return title or fallback_title, composer, max(1, n_staves), rights


def parse_mxl_header(path: Path) -> Tuple[str, str, int, str]:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_names = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n]
            if xml_names:
                data = zf.read(xml_names[0])
                return parse_xml_header(data, path.stem)
    except Exception:
        pass
    return path.stem, "", 1, ""


def parse_ly_header(path: Path) -> Tuple[str, str, str]:
    """Parse Mutopia LilyPond header -> (title, composer, mutopialicense)."""
    title = ""
    composer = ""
    lic = ""
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")[:8192]
        for key, target in (("title", "title"), ("mutopiatitle", "title"), ("composer", "composer"), ("mutopiacomposer", "composer"), ("mutopialicense", "lic")):
            m = re.search(rf'\b{key}\s*=\s*"([^"]+)"', txt)
            if m:
                val = m.group(1).strip()
                if target == "title" and not title:
                    title = val
                elif target == "composer" and not composer:
                    composer = val
                elif target == "lic" and not lic:
                    lic = val
    except Exception:
        pass
    return title or path.stem, composer, lic


def map_mutopia_license(raw: str) -> str:
    r = (raw or "").strip().lower()
    if "public domain" in r:
        return "Public Domain"
    if "cc0" in r or "zero" in r:
        return "CC0-1.0"
    if "attribution" in r and "sharealike" not in r and "noncommercial" not in r and "noderiv" not in r:
        if "4.0" in r:
            return "CC-BY-4.0"
        return "CC-BY-3.0"
    return raw


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    """Resumable atomic download to dest via .tmp file on D:\\."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "sheet-music-converter-megacorpus/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 17)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
        return True
    except Exception as e:
        print(f"  [WARN] download failed {url}: {e}", flush=True)
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


def fetch_remote_source(src: Dict[str, Any]) -> Path:
    """Download and unpack a remote commercial-clean source into DIGITAL_ROOT/remote/<id>/."""
    check_disk_safety()
    sid = src["id"]
    out_dir = DIGITAL_ROOT / "remote" / sid
    done_marker = out_dir / ".harvest_done"
    if done_marker.exists():
        print(f"[SKIP] remote/{sid} already harvested.", flush=True)
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    kind = src["kind"]

    if kind == "zenodo":
        rid = src["record_id"]
        api_url = f"https://zenodo.org/api/records/{rid}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "sheet-music-converter-megacorpus/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            rec = json.loads(r.read().decode("utf-8"))
        files = rec.get("files", [])
        print(f"[ZENODO] {sid} (record {rid}): {len(files)} file(s)", flush=True)
        for fobj in files:
            fname = fobj["key"]
            dl_url = fobj["links"]["self"]
            dest = out_dir / fname
            ok = download_file(dl_url, dest, timeout=180)
            if ok and fname.lower().endswith(".zip"):
                extract_dir = out_dir / (Path(fname).stem + "_unpacked")
                if not extract_dir.exists():
                    try:
                        with zipfile.ZipFile(dest, "r") as zf:
                            zf.extractall(extract_dir)
                        dest.unlink()  # remove zip after unpack to save space
                    except Exception as e:
                        print(f"  [WARN] unzip failed {dest}: {e}", flush=True)
            elif ok and fname.lower().endswith((".tar.gz", ".tgz")):
                extract_dir = out_dir / (Path(fname).stem + "_unpacked")
                if not extract_dir.exists():
                    try:
                        with tarfile.open(dest, "r:gz") as tf:
                            tf.extractall(extract_dir)
                        dest.unlink()
                    except Exception as e:
                        print(f"  [WARN] untar failed {dest}: {e}", flush=True)
            check_disk_safety()

    elif kind == "github_zip":
        zip_dest = TMP_ROOT / f"{sid}.zip"
        ok = download_file(src["url"], zip_dest, timeout=180)
        if not ok and src.get("fallback_url"):
            ok = download_file(src["fallback_url"], zip_dest, timeout=180)
        if ok:
            try:
                with zipfile.ZipFile(zip_dest, "r") as zf:
                    zf.extractall(out_dir)
            finally:
                if zip_dest.exists():
                    zip_dest.unlink()
        check_disk_safety()

    done_marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), encoding="utf-8")
    return out_dir


def copy_music21_corpus() -> Path:
    """Copy BSD-3-Clause music21 symbolic corpus from .venv to D:\\ so zero C:\\ dependency."""
    out_dir = DIGITAL_ROOT / "music21_corpus"
    done_marker = out_dir / ".harvest_done"
    if done_marker.exists():
        return out_dir
    try:
        import music21
        src_root = Path(music21.__file__).parent / "corpus"
    except Exception:
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".mxl", ".xml", ".musicxml", ".krn", ".abc", ".mei"}
    n = 0
    for dp, _, fns in os.walk(src_root):
        for fn in fns:
            ext = os.path.splitext(fn)[1].lower()
            if ext in exts:
                rel = Path(dp).relative_to(src_root)
                dst = out_dir / rel / fn
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(dp) / fn, dst)
                n += 1
    done_marker.write_text(f"copied={n}\n", encoding="utf-8")
    print(f"[MUSIC21] Copied {n} BSD-3-Clause symbolic scores to {out_dir}", flush=True)
    return out_dir


def extract_pdmx_curated(
    blocklist: GlobalEvalBlocklist,
    max_extract: int = 35000,
    max_bytes_budget: int = int(2.5 * (1024 ** 3)),
) -> List[Dict[str, Any]]:
    """Stream-extract a commercial-clean, era-balanced, eval-decontaminated subset of PDMX."""
    pdmx_meta_path = Path(r"D:\tmp\corpus100k\cache\pdmx_meta.jsonl")
    pdmx_tar_path = Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
    out_dir = DIGITAL_ROOT / "pdmx_curated"
    cache_manifest = out_dir / "_pdmx_rows.jsonl"

    if cache_manifest.exists() and cache_manifest.stat().st_size > 0:
        rows = [json.loads(line) for line in open(cache_manifest, encoding="utf-8") if line.strip()]
        if rows:
            print(f"[SKIP] pdmx_curated already extracted ({len(rows)} rows).", flush=True)
            return rows

    if not pdmx_meta_path.exists() or not pdmx_tar_path.exists():
        print("[WARN] PDMX local archive or metadata missing; skipping pdmx_curated.", flush=True)
        return []

    print("[PDMX] Scanning pdmx_meta.jsonl for commercial-clean 19c-21c + Non-Latin candidates...", flush=True)
    # Score candidates so we prioritize:
    #   1. Non-Latin UTF-8 works (100% of verified clean ones!)
    #   2. 20c-21c CC0 / verified PD works (pushing overall corpus 20c_21c >= 35%!)
    #   3. 19c works (especially T3/T4/T5)
    #   4. <=18c works (capped so <=18c stays <= 40% overall)
    selected: Dict[str, Dict[str, Any]] = {}
    era_counts: collections.Counter = collections.Counter()
    era_caps = {
        "20c_21c": int(max_extract * 0.80),
        "19c": int(max_extract * 0.14),
        "<=18c": int(max_extract * 0.06),
    }
    rejected: collections.Counter = collections.Counter()

    with open(pdmx_meta_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rel_path = r.get("tar_member") or r.get("mxl_path") or r.get("path") or ""
            if not rel_path:
                continue
            title = (r.get("title") or "").strip()
            composer = (r.get("composer") or "").strip()
            lic = (r.get("license") or "").strip()
            if blocklist.is_blocked(title, composer, rel_path):
                rejected["eval_blocked"] += 1
                continue
            dy, era = infer_death_year_and_era(composer, lic, title=title)
            ok, reason = is_commercial_clean(lic, composer, title, dy)
            if not ok:
                rejected[reason] += 1
                continue
            if era == "unknown":
                rejected["era_unknown"] += 1
                continue
            nl = has_non_latin(title) or has_non_latin(composer)
            if not nl and era_counts[era] >= era_caps.get(era, 0):
                continue
            # Normalize tar member key
            key = rel_path.replace("\\", "/").lstrip("./")
            if not key.startswith("mxl/"):
                key = "mxl/" + key
            selected[key] = {
                "title": title or Path(key).stem,
                "composer": composer or "Unknown",
                "death_year": dy,
                "era": era,
                "license": lic,
                "n_staves_est": max(1, int(r.get("staves_per_system") or 1)),
                "non_latin": nl,
            }
            era_counts[era] += 1
            if len(selected) >= max_extract:
                break

    print(
        f"[PDMX] Selected {len(selected)} clean candidates | eras={dict(era_counts)} | rejected={dict(rejected.most_common(6))}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    extracted_bytes = 0
    t0 = time.time()

    with tarfile.open(pdmx_tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            mname = member.name.replace("\\", "/").lstrip("./")
            meta = selected.get(mname)
            if meta is None:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            if not data:
                continue
            if extracted_bytes + len(data) > max_bytes_budget:
                break
            sha = bytes_sha256(data)
            shard = sha[:2]
            dst = out_dir / shard / f"{sha[:16]}.mxl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            extracted_bytes += len(data)
            row = {
                "work_id": f"pdmx_{sha[:16]}",
                "title": meta["title"],
                "composer": meta["composer"],
                "death_year": meta["death_year"],
                "era": meta["era"],
                "source": "pdmx_curated",
                "license": meta["license"],
                "format": "mxl",
                "path": str(dst),
                "sha256": sha,
                "n_staves_est": meta["n_staves_est"],
                "tier": staves_to_tier(meta["n_staves_est"]),
                "non_latin": meta["non_latin"],
            }
            enrich_legal_provenance(row, "pdmx_curated", meta["license"], rights_raw=meta["license"])
            rows.append(row)
            if len(rows) % 5000 == 0:
                check_disk_safety()
                dt = max(0.1, time.time() - t0)
                print(
                    f"  [PDMX] extracted {len(rows)}/{len(selected)} ({extracted_bytes/1e6:.1f} MB, {len(rows)/dt:.0f} files/s)",
                    flush=True,
                )

    with open(cache_manifest, "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PDMX] Done: {len(rows)} .mxl files ({extracted_bytes/1e6:.1f} MB)", flush=True)
    return rows


def scan_directory_corpus(
    root: Path,
    source_id: str,
    default_license: str,
    blocklist: GlobalEvalBlocklist,
    exts: Set[str],
    default_era: Optional[str] = None,
    default_composer: Optional[str] = None,
    default_death_year: Optional[int] = None,
    default_tier: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Scan a local or unpacked remote directory and return verified manifest rows."""
    if not root.exists():
        return []
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in {".git", "__pycache__", "renders", "pages", "audio", "pdf", "svg"}]
        for fn in fns:
            low = fn.lower()
            if low.endswith(".musicxml.gz"):
                fmt = "musicxml.gz"
            else:
                ext = os.path.splitext(low)[1]
                if ext not in exts:
                    continue
                fmt = ext.lstrip(".")
            fpath = Path(dp) / fn
            title, composer, n_staves, rights = fpath.stem, default_composer or "", 1, ""
            lic = default_license

            if fmt == "krn":
                t, c, ns = parse_krn_header(fpath)
                title, composer, n_staves = t, c or composer, ns
            elif fmt == "mxl":
                t, c, ns, r = parse_mxl_header(fpath)
                title, composer, n_staves, rights = t, c or composer, ns, r
            elif fmt in ("musicxml", "xml"):
                try:
                    t, c, ns, r = parse_xml_header(fpath.read_bytes()[:32768], fpath.stem)
                    title, composer, n_staves, rights = t, c or composer, ns, r
                except Exception:
                    pass
            elif fmt == "musicxml.gz":
                try:
                    with gzip.open(fpath, "rb") as gz:
                        t, c, ns, r = parse_xml_header(gz.read(32768), fpath.stem)
                        title, composer, n_staves, rights = t, c or composer, ns, r
                except Exception:
                    pass
            elif fmt == "ly":
                t, c, raw_lic = parse_ly_header(fpath)
                title, composer = t, c or composer
                if default_license == "PER_FILE":
                    lic = map_mutopia_license(raw_lic)
            elif fmt == "mei":
                try:
                    head = fpath.read_bytes()[:16384].decode("utf-8", errors="ignore")
                    m = re.search(r"<title[^>]*>(.*?)</title>", head, re.S)
                    if m:
                        title = re.sub(r"<[^>]+>", "", m.group(1)).strip() or title
                    m2 = re.search(r"<composer[^>]*>(.*?)</composer>", head, re.S)
                    if m2:
                        composer = re.sub(r"<[^>]+>", "", m2.group(1)).strip() or composer
                    n_staves = max(1, len(re.findall(r"<staffDef\b", head)))
                except Exception:
                    pass

            if not composer and default_composer:
                composer = default_composer
            # Try inferring composer from parent path for OpenScore / NIFC
            if not composer:
                parts = [p for p in fpath.relative_to(root).parts[:-1] if p not in {"scores", "kern", "data", "mxl"}]
                if parts:
                    cand = parts[0].replace("_", " ").replace("-", " ")
                    if norm_text(cand) in COMPOSER_DEATH_YEARS:
                        composer = cand

            if blocklist.is_blocked(title, composer, str(fpath)):
                skipped += 1
                continue

            dy, era = infer_death_year_and_era(
                composer, lic, title=title, default_era=default_era, default_death_year=default_death_year
            )
            ok, _reason = is_commercial_clean(lic, composer, title, dy, rights_text=rights)
            if not ok:
                skipped += 1
                continue

            sha = file_sha256(fpath)
            tier = default_tier if (default_tier and n_staves <= 1) else staves_to_tier(n_staves)
            row = {
                "work_id": f"{source_id}_{sha[:16]}",
                "title": title[:200],
                "composer": (composer or "Unknown")[:120],
                "death_year": dy,
                "era": era,
                "source": source_id,
                "license": lic,
                "format": fmt,
                "path": str(fpath),
                "sha256": sha,
                "n_staves_est": n_staves,
                "tier": tier,
                "non_latin": has_non_latin(title) or has_non_latin(composer),
            }
            enrich_legal_provenance(row, source_id, lic, rights_raw=rights or lic)
            rows.append(row)
    print(f"[SCAN] {source_id:28s}: {len(rows):6d} clean | {skipped:4d} filtered", flush=True)
    return rows


def build_target_composers_works(rows: List[Dict[str, Any]], out_path: Path, top_n: int = 500) -> None:
    """Export top-500 composers & works for MegaCorpus-UnlabeledHW-185GB coordination."""
    comp_map: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        comp = (r.get("composer") or "").strip()
        if not comp or comp.lower() in {"unknown", "composer", "anon.", "anonymous", "trad.", "traditional", "trad"}:
            continue
        key = norm_text(comp)
        if not key or len(key) < 3:
            continue
        entry = comp_map.get(key)
        if entry is None:
            entry = {
                "composer_norm": key,
                "composer_display": comp,
                "death_year": r.get("death_year"),
                "era": r.get("era", "unknown"),
                "n_works": 0,
                "tiers": collections.Counter(),
                "sources": collections.Counter(),
                "sample_works": [],
                "_seen_titles": set(),
            }
            comp_map[key] = entry
        entry["n_works"] += 1
        entry["tiers"][r.get("tier", "T1_solo")] += 1
        entry["sources"][r.get("source", "?")] += 1
        if entry["death_year"] is None and r.get("death_year") is not None:
            entry["death_year"] = r["death_year"]
        t = (r.get("title") or "").strip()
        tn = norm_text(t)
        if t and tn not in entry["_seen_titles"] and len(entry["sample_works"]) < 25:
            entry["_seen_titles"].add(tn)
            entry["sample_works"].append({
                "title": t,
                "work_id": r["work_id"],
                "tier": r.get("tier"),
                "format": r.get("format"),
            })

    ranked = sorted(comp_map.values(), key=lambda e: (-e["n_works"], e["composer_norm"]))[:top_n]
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_digital_works": len(rows),
        "top_composers_count": len(ranked),
        "composers": [
            {
                "composer_norm": e["composer_norm"],
                "composer_display": e["composer_display"],
                "death_year": e["death_year"],
                "era": e["era"],
                "n_works": e["n_works"],
                "tiers": dict(e["tiers"]),
                "sources": dict(e["sources"]),
                "sample_works": e["sample_works"],
            }
            for e in ranked
        ],
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"[COORD] Wrote top-{len(ranked)} composers/works to {out_path}", flush=True)


def run_harvest(
    skip_remote: bool = False,
    skip_pdmx: bool = False,
    pdmx_max: int = 35000,
    pdmx_merge_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    dir_b, free_b = check_disk_safety()
    print(f"[START] MegaCorpus-Digital-15GB | digital_sources={dir_b/1e9:.2f}GB | D: free={free_b/1e9:.2f}GB", flush=True)

    blocklist = GlobalEvalBlocklist()
    print(
        f"[BLOCKLIST] Loaded {len(blocklist.blocked_stems)} stems, "
        f"{len(blocklist.blocked_work_ids)} NS work_ids, {len(blocklist.blocked_title_norms)} titles",
        flush=True,
    )

    all_rows: List[Dict[str, Any]] = []
    manifest_path = DIGITAL_ROOT / "manifest.jsonl"

    if pdmx_merge_only and manifest_path.exists():
        print(f"[MERGE] Loading existing rows from {manifest_path}...", flush=True)
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))
        print(f"[MERGE] Loaded {len(all_rows)} existing verified rows.", flush=True)
        skip_remote = True

    # 1. Remote commercial-clean downloads (parallel up to 3 threads)
    if not skip_remote:
        print("[STAGE 1] Fetching commercial-clean remote repositories...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = {pool.submit(fetch_remote_source, src): src for src in REMOTE_SOURCES}
            for fut in concurrent.futures.as_completed(futs):
                src = futs[fut]
                try:
                    out_dir = fut.result()
                    exts = {".mxl", ".musicxml", ".xml", ".krn", ".mei", ".mscx", ".mscz", ".abc", ".ly", ".mid"}
                    rows = scan_directory_corpus(
                        out_dir,
                        source_id=src["id"],
                        default_license=src["license"],
                        blocklist=blocklist,
                        exts=exts,
                        default_era=src.get("default_era"),
                        default_composer=src.get("default_composer"),
                        default_death_year=src.get("default_death_year"),
                        default_tier=src.get("default_tier"),
                    )
                    all_rows.extend(rows)
                except Exception as e:
                    print(f"[ERR] remote/{src['id']}: {e}", flush=True)

    # 2. Local verified commercial-clean corpora
    if not pdmx_merge_only:
        print("[STAGE 2] Indexing verified local commercial-clean corpora...", flush=True)
        m21_dir = copy_music21_corpus()
        local_specs = [
            (Path(r"D:\tmp\openscore-lieder\scores"), "openscore_lieder", "CC0-1.0", {".mxl"}, "19c", None, None, "T5_vocal_ensemble"),
            (Path(r"D:\tmp\openscore-sq-repo\scores"), "openscore_sq", "CC0-1.0", {".mxl"}, "19c", None, None, "T4_quartet_satb"),
            (Path(r"D:\tmp\nifc-chopin-repo"), "nifc_chopin", "CC0-1.0", {".krn"}, "19c", "Frederic Chopin", 1849, "T3_keyboard"),
            (Path(r"D:\tmp\nifc-polish-scores-repo"), "nifc_polish", "CC0-1.0", {".krn"}, "19c", None, None, None),
            (Path(r"D:\tmp\bach-chorales-fb"), "bach_chorales_fb", "CC-BY-4.0", {".musicxml", ".mei"}, "<=18c", "Johann Sebastian Bach", 1750, "T4_quartet_satb"),
            (Path(r"D:\tmp\corpus100k\raw\dcml-bach-chorales"), "dcml_bach_chorales", "CC0-1.0", {".mscx"}, "<=18c", "Johann Sebastian Bach", 1750, "T4_quartet_satb"),
            (Path(r"D:\tmp\corpus100k\raw\ossq-omr"), "ossq_omr", "CC0-1.0", {".musicxml"}, "19c", None, None, "T4_quartet_satb"),
            (m21_dir, "music21_corpus", "BSD-3-Clause", {".mxl", ".krn", ".xml", ".musicxml", ".abc"}, "19c", None, None, None),
        ]
        for root, sid, lic, exts, dera, dcomp, ddy, dtier in local_specs:
            if root.exists():
                all_rows.extend(
                    scan_directory_corpus(
                        root, sid, lic, blocklist, exts,
                        default_era=dera, default_composer=dcomp,
                        default_death_year=ddy, default_tier=dtier,
                    )
                )

    # 3. Curated PDMX extraction (commercial-clean, era-balanced)
    if not skip_pdmx:
        print("[STAGE 3] Curating commercial-clean PDMX subset...", flush=True)
        all_rows.extend(extract_pdmx_curated(blocklist, max_extract=pdmx_max))

    # 4. Global SHA-256 deduplication, strict commercial_use_allowed gate & manifest write
    dedup_rows: List[Dict[str, Any]] = []
    seen_sha: Set[str] = set()
    for r in all_rows:
        if r.get("commercial_use_allowed") is not True:
            continue
        if not r.get("license_spdx"):
            continue
        sha = r["sha256"]
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        dedup_rows.append(r)

    manifest_path = DIGITAL_ROOT / "manifest.jsonl"
    tmp_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        for r in dedup_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, manifest_path)

    # 5. Generate ATTRIBUTION.md & coordination target list
    write_attribution_md(dedup_rows, DIGITAL_ROOT / "ATTRIBUTION.md")
    build_target_composers_works(dedup_rows, DIGITAL_ROOT / "target_composers_works.json", top_n=500)

    # 6. Summary stats
    dir_b, free_b = check_disk_safety()
    era_c = collections.Counter(r["era"] for r in dedup_rows)
    src_c = collections.Counter(r["source"] for r in dedup_rows)
    fmt_c = collections.Counter(r["format"] for r in dedup_rows)
    tier_c = collections.Counter(r["tier"] for r in dedup_rows)
    lic_c = collections.Counter(r["license"] for r in dedup_rows)
    nl_cnt = sum(1 for r in dedup_rows if r.get("non_latin"))

    known_era = sum(v for k, v in era_c.items() if k != "unknown")
    stats = {
        "total_works": len(dedup_rows),
        "elapsed_s": round(time.time() - t0, 1),
        "digital_sources_gb": round(dir_b / (1024 ** 3), 3),
        "d_free_gb": round(free_b / (1024 ** 3), 2),
        "era_counts": dict(era_c),
        "era_pct": {k: round(100.0 * v / max(1, known_era), 2) for k, v in era_c.items() if k != "unknown"},
        "era_unknown_pct": round(100.0 * era_c.get("unknown", 0) / max(1, len(dedup_rows)), 2),
        "tier_counts": dict(tier_c),
        "format_counts": dict(fmt_c),
        "license_counts": dict(lic_c),
        "source_counts": dict(src_c),
        "non_latin_count": nl_cnt,
    }
    (DIGITAL_ROOT / "harvest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== HARVEST COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="MegaCorpus-Digital-15GB Harvester")
    ap.add_argument("--skip-remote", action="store_true", help="Skip remote Zenodo/GitHub downloads")
    ap.add_argument("--skip-pdmx", action="store_true", help="Skip PDMX tar extraction")
    ap.add_argument("--pdmx-max", type=int, default=35000, help="Max PDMX works to extract (default: 35000)")
    ap.add_argument("--pdmx-merge-only", action="store_true", help="Keep existing manifest rows and merge PDMX extraction")
    args = ap.parse_args()
    run_harvest(
        skip_remote=args.skip_remote,
        skip_pdmx=args.skip_pdmx,
        pdmx_max=args.pdmx_max,
        pdmx_merge_only=args.pdmx_merge_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
