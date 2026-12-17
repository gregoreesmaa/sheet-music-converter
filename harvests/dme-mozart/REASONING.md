# Legal & TDM Reasoning — `dme-mozart` (*Digital Mozart Edition / DIME / NMA Online*)

- **Decision:** `NOT PULLED / QUARANTINED (Legal Red-Team 9/10 — Binding Click-Wrap Contract on NMA Online + No Downloadable Autograph Facsimiles + Upstream Library Opt-Outs)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `NONE` (zero files downloaded)

---

## 1. Source Profile

- **Name:** *Digital Mozart Edition (DME)* — *Digital Interactive Mozart Edition (DIME / MoVi)* (`https://dme.mozarteum.at/movi/en`) and *NMA Online* (`https://dme.mozarteum.at/DME/nma/`), Internationale Stiftung Mozarteum Salzburg & Packard Humanities Institute.
- **GitHub Org:** `https://github.com/ism-dme` (contains tooling only — `DIME-tools`, `encoding-tools`, `verovio`, etc.; zero MEI score corpus or facsimile images).
- **Facsimile Inspection (`2026-12-17`):** Live inspection of `https://dme.mozarteum.at/movi/file/458/1` confirmed that DME MoVi `<facsimile>` tags (`page57.tif`, etc.) point strictly to **NMA Online printed Bärenreiter edition scans** (`NMA1`, BA 4530-01, `nma_cont.php?vsep=175&p1=57`), NOT downloadable Mozart autograph manuscript facsimiles. Diplomatic autograph entries (e.g., `K 458 Autograph`) are Verovio-rendered MEI XML only.

---

## 2. Live Opt-Out & Click-Wrap Audit (`2026-12-17`)

- `https://dme.mozarteum.at/robots.txt` -> `User-agent: * / Disallow: /wp-admin/` (open).
- **CRITICAL BLOCKER 1 — Binding Click-Wrap Contract on NMA Online:** `NMA Online` gates access behind a live-verified binding click-wrap agreement (`YES` button). Under **EU CDSM Directive Art. 7(1)** (commercial Art. 4 TDM is **NOT** contract-override protected, unlike Art. 3 scientific research), clicking a binding NC contract overrides the statutory Art. 4 exception. We NEVER bypass or accept NC click-wrap contracts.
- **CRITICAL BLOCKER 2 — Upstream Holding-Library Opt-Outs & Zero Paired HW Facsimiles:** DME/DIME does not host downloadable Mozart autograph facsimile images; external autograph scans reside at libraries with machine-readable opt-outs (SBB `Disallow: /`, ÖNB `Disallow: /`, SLUB AI-bot block).
- **CRITICAL BLOCKER 3 — Zero Symbolic-Only ROI:** Symbolic MEI without cleared paired handwritten facsimiles yields zero ROI given our existing `54,652` Tier-1 commercially allowlisted symbolic scores.

---

## 3. Verdict

- **DO NOT PULL / DO NOT TRAIN.** Permanently recorded as `QUARANTINED_LICENSE` in `harvests/dme-mozart/`.
