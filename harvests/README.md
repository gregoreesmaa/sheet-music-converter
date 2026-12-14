# `harvests/` — Flat Data-Source Registry

This directory is the canonical, self-contained registry of every external, archival, real-HW, pseudo-labeled, unlabeled, and synthetic data source probed or used by `sheet-music-converter`.

**Operational Playbook:** [`.agents/skills/data-harvests/SKILL.md`](../.agents/skills/data-harvests/SKILL.md)

> **Check `harvests/` FIRST before probing any archive** so we never repeat documented dead ends (such as Cloudflare-blocked `loc.gov` or non-commercial/quarantined collections). Whenever any source is probed, harvested, aligned, pseudo-labeled, promoted, or quarantined, update its `harvests/<source-slug>/` folder immediately.

---

## Flat Folder Layout (Strictly Flat — No Sub-Subfolders)

Every flat `harvests/<source-slug>/` directory is **completely self-contained** and sits at exactly one level under `harvests/`. **Never** create nested sub-subfolders for hierarchical archives (e.g., use `harvests/rism-onb/` and `harvests/rism-slub/`, never `harvests/rism/onb/`).

Each `harvests/<source-slug>/` folder contains exactly **6 required markdown files**:

1. **`GOAL.md`** — Target domain/era/tier gap (`VARIANCE.md`), rationale, expected yield, and target quality tier.
2. **`PROGRESS.md`** — Chronological log of probes, download/alignment waves, job IDs, blockers, and next actions.
3. **`RESULT.md`** — Current **Outcome Enum** (see below) + verified probed/downloaded/aligned/promoted counts.
4. **`QUALITY.md`** — Current **Quality Enum** (see below) + eyeball QA findings, variance audit status, and `0`-leakage verification.
5. **`LICENSE.md`** — Exact license terms, commercial-allowlist verdict (`ALLOWED` vs `QUARANTINED`), and provenance URL.
6. **`POINTERS.md`** — Exact local (`D:\tmp\...`), Hugging Face Private Hub, manifest, script, and upstream URL pointers.

---

## Outcome Enums (`RESULT.md`)

- `EXHAUSTED` — All usable, allowlisted items harvested; no meaningful yield remains.
- `PARTIAL_ACTIVE` — Harvesting, alignment, or pseudo-labeling is active or has untapped slices remaining.
- `DOWNLOADED_UNLABELED` — Raw images/PDFs downloaded on disk or HF Hub, awaiting alignment, pseudo-labeling, or RLVR.
- `BLOCKED_ALIGNMENT` — Raw pages exist, but alignment/slicing is currently blocked (e.g., missing digital counterparts or multi-movement drift).
- `BLOCKED_ERA_CAP` — Usable and allowlisted, but paused to satisfy `VARIANCE.md v5` era concentration caps (e.g., `<=18c <= 45%`).
- `QUARANTINED_LICENSE` — **DO NOT TRAIN** (non-commercial `CC-BY-NC`, restrictive archive terms, or unverified copyright).
- `FAILED_TECHNICAL` — Hard technical block (e.g., Cloudflare/anti-bot gate like `loc.gov`, broken IIIF endpoint, corrupt media).
- `PLANNED_UNTAPPED` — Candidate source identified, not yet probed or downloaded.

---

## Quality Enums (`QUALITY.md`)

- `GOLD_VERIFIED` — Real-world ground truth verified via single-page alignment + 3-way visual eyeball QA (`hw-gold-harvest` Stage 4).
- `GOLD_AUTO_ALIGNED` — Auto-aligned single-page real-world pairs passing strict margin/grammar/compile gates.
- `PSEUDO_DUAL_TEACHER` — Standalone single-page pseudo-labels filtered by dual-teacher consensus (`standalone_page_only=True`).
- `PSEUDO_SINGLE_TEACHER` — Standalone single-page pseudo-labels from a single teacher checkpoint with strict grammar/compile gating.
- `WEAK_METADATA_ONLY` — Catalog metadata, incipits, or work-level tags only (not page-aligned to full notation).
- `UNLABELED_MUSIC_ONLY` — Verified sheet-music pages (`neg_control_gate` passed) with no notation labels (usable for RLVR).
- `RAW_UNFILTERED` — Unfiltered scrape containing mixed music, title pages, blank folios, or prose.
- `SYNTHETIC_EXACT` — Programmatically rendered/simulated scores (`score-render`, `hw-score-sim`, `photo-degrade`) with exact ground truth.
