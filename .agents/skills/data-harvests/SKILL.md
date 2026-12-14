---
name: data-harvests
description: Mandatory registry and operational playbook for tracking every external, archival, synthetic, and real-HW OMR data source in flat `harvests/<source-slug>/` directories. Activate BEFORE probing any new archive or dataset (to avoid repeating dead ends like Cloudflare-blocked `loc.gov`) and IMMEDIATELY whenever any source is probed, harvested, aligned, pseudo-labeled, promoted, or quarantined.
---

# Data Harvests Registry & Source-Tracking Playbook

Every data source ever probed, harvested, aligned, pseudo-labeled, promoted, or quarantined in `sheet-music-converter` is tracked in a single, strictly flat registry under `harvests/<source-slug>/`.

## Mandatory Operational Rules

1. **Check `harvests/` FIRST before probing any archive:** Before running any scraper, IIIF probe, API query, or download script against an external archive or dataset, inspect `harvests/` to verify whether the source was already probed, exhausted, rate-limited, license-quarantined, or technically blocked (e.g., Cloudflare-blocked `loc.gov`, BnF Gallica non-commercial quarantine). Never repeat documented dead ends.
2. **Update immediately on every state change:** Whenever ANY source is probed, harvested, aligned, pseudo-labeled, promoted into a training manifest, or quarantined, update its `harvests/<source-slug>/` folder immediately in the same work unit (and commit & push with the change).
3. **Strictly flat directory structure — NO sub-subfolders:** Every source lives at exactly one level deep: `harvests/<source-slug>/`. Never create nested hierarchies for multi-collection archives (e.g., use flat `harvests/rism-onb/`, `harvests/rism-slub/`, `harvests/nifc-partbooks/` — **never** `harvests/rism/onb/`). Use lowercase hyphenated slugs (`<provider>-<subcollection>` when needed).
4. **Commercial Allowlist & Variance Compliance:** Every promoted source MUST satisfy [`VARIANCE.md`](../../../VARIANCE.md) (`v5` commercial allowlist: `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`; era floors/caps; `0` eval overlap with `OMR-NorthStar v0.3`, `suite31_hw`, `Vault-60`, `gate20`, `cvc-muscima`). Real historical handwritten GOLD matches MUST also pass [`.agents/skills/hw-gold-harvest/SKILL.md`](../hw-gold-harvest/SKILL.md) before entering any training manifest.

---

## Required 6-File Structure per Source (`harvests/<source-slug>/`)

Every `harvests/<source-slug>/` directory is self-contained and MUST contain all 6 markdown files:

| File | Purpose & Required Contents |
|---|---|
| `GOAL.md` | What this source is, why we want it (target era, domain, instrumentation/tier gap in `VARIANCE.md`), expected yield, and target quality tier. |
| `PROGRESS.md` | Chronological log of probes, download waves, alignment/pseudo-label runs, Kaggle/local job IDs, blockers encountered, and next concrete action. |
| `RESULT.md` | Current **Outcome Enum** (exact token from table below), verified counts (probed / downloaded / aligned / promoted / rejected), and summary verdict. |
| `QUALITY.md` | Current **Quality Enum** (exact token from table below), eyeball QA notes, known noise/failure modes, `audit_hw_variance.py` status, and eval-overlap verification (`0` leakage). |
| `LICENSE.md` | Exact license string, provenance URL/citation, commercial-allowlist verdict (`ALLOWED` vs `QUARANTINED`), and any attribution or redistribution constraints. |
| `POINTERS.md` | Exact on-disk paths (`D:\tmp\...`), Hugging Face Private Dataset Hub paths (`gregoreesmaa/sheet-music-converter-omr`), manifest filenames, scripts/commands used, and upstream archive URLs. |

---

## Exact Outcome Enums (use verbatim in `RESULT.md`)

| Outcome Enum | Meaning |
|---|---|
| `EXHAUSTED` | All usable, allowlisted items from this source have been harvested and processed; no meaningful yield remains. |
| `PARTIAL_ACTIVE` | Harvesting, alignment, or pseudo-labeling is actively underway or has additional untapped slices ready to pull. |
| `DOWNLOADED_UNLABELED` | Raw images/PDFs are downloaded on disk or HF Hub, awaiting alignment, pseudo-labeling, or RLVR ingestion. |
| `BLOCKED_ALIGNMENT` | Raw scores/manuscripts exist, but automated alignment/slicing is currently blocked (e.g., missing digital counterparts, multi-movement drift, single-staff ambiguity). |
| `BLOCKED_ERA_CAP` | Source is usable and allowlisted, but paused to respect `VARIANCE.md v5` era concentration caps (e.g., `<=18c <= 45%`). |
| `QUARANTINED_LICENSE` | Source is **DO NOT TRAIN** due to non-commercial (`CC-BY-NC`), copyleft/restrictive terms (e.g., BnF Gallica), or unverified copyright status. |
| `FAILED_TECHNICAL` | Source cannot be harvested reliably due to hard technical blocks (e.g., Cloudflare/anti-bot walls like `loc.gov`, broken IIIF endpoints, corrupt scans). Never bypass anti-bot/CAPTCHA gates; record and move on. |
| `PLANNED_UNTAPPED` | Identified candidate source not yet probed or downloaded. |

---

## Exact Quality Enums (use verbatim in `QUALITY.md`)

| Quality Enum | Meaning |
|---|---|
| `GOLD_VERIFIED` | Exact real-world ground truth verified via single-page alignment + 3-way visual eyeball QA (`hw-gold-harvest` Stage 4 `PROMOTE-AS-IS` / verified `SURGICAL-FIX`). |
| `GOLD_AUTO_ALIGNED` | Automatically aligned single-page real-world pairs passing strict margin/grammar/compile gates, pending or spot-checked via eyeball QA. |
| `PSEUDO_DUAL_TEACHER` | Standalone single-page pseudo-labels filtered by dual-teacher consensus (`pseudo_consensus_filter.py`, `standalone_page_only=True`). |
| `PSEUDO_SINGLE_TEACHER` | Standalone single-page pseudo-labels from a single teacher checkpoint (gated by grammar/compile/confidence filters). |
| `WEAK_METADATA_ONLY` | Only catalog metadata, incipits, or work-level labels available (not yet page-aligned to full notation). |
| `UNLABELED_MUSIC_ONLY` | Verified sheet-music pages (`neg_control_gate` passed) with no notation labels — eligible for unlabeled RLVR (`--rlvr-grpo`) or future pseudo-labeling. |
| `RAW_UNFILTERED` | Unfiltered archival/web scrape containing mixed title pages, blank folios, prose, or non-music pages. |
| `SYNTHETIC_EXACT` | Programmatically rendered or simulated scores (`score-render`, `hw-score-sim`, `photo-degrade`) with exact engraver-derived MusicXML/`bekern` ground truth. |

---

## Quick Checklist When Touching Any Source

1. Check `harvests/<source-slug>/` first — if `FAILED_TECHNICAL`, `QUARANTINED_LICENSE`, or `EXHAUSTED`, **stop** unless new upstream evidence invalidates the block.
2. Create or update all 6 files (`GOAL.md`, `PROGRESS.md`, `RESULT.md`, `QUALITY.md`, `LICENSE.md`, `POINTERS.md`) in the flat `harvests/<source-slug>/` directory.
3. Stamp the exact **Outcome Enum** in `RESULT.md` and exact **Quality Enum** in `QUALITY.md`.
4. Record exact `D:\tmp\...` and HF Hub paths in `POINTERS.md` and license proof in `LICENSE.md`.
5. Commit & push the updated `harvests/<source-slug>/` files immediately.
