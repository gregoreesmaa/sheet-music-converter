# Legal & TDM Reasoning — `freischutz-digital` (*Freischütz Digital*)

- **Decision:** `NOT PULLED / QUARANTINED (Legal Red-Team 9/10 — Facsimile Host Opt-Outs + AGPL-3.0 Tooling + Zero Symbolic ROI)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `NONE` (aborted and purged; zero files retained on disk)

---

## 1. Source Profile

- **Name:** *Freischütz Digital* (`https://freischuetz-digital.de`, `https://github.com/Freischuetz-Digital/data-music`)
- **MEI Encoding License:** `CC-BY-NC-SA-4.0` (`Freischuetz-Digital/data-music/LICENSE`).
- **Project Tooling / XSLTs:** `AGPL-3.0` / `GPL-3.0` (`https://freischuetz-digital.de/licences.html` — incompatible with our permissive MIT/BSD/Apache stack).
- **Facsimile Rights Notice (`licences.html`):** *"Sämtliche Rechte an den Faksimiles ... bleiben bei den bewahrenden Bibliotheken, Archiven und Privatbesitzern. Abdrucke, auch auszugsweise, sind nicht gestattet."*

---

## 2. Live Opt-Out & Access Audit (`2026-12-17`)

- `https://freischuetz-digital.de/robots.txt` -> `HTTP 200`, `User-agent: *` (open).
- **Upstream Holding Library Facsimile Hosts (CRITICAL BLOCKERS):**
  - **SBB Berlin** (`https://content.staatsbibliothek-berlin.de/robots.txt`, holding Weber's autograph `A` `PPN65499935X` and 3 additional manuscripts): **`User-agent: * / Disallow: /`** (machine-readable opt-out).
  - **ÖNB Vienna** (`A-Wn`, holding `KA2`): **`Disallow: /`** (machine-readable opt-out).
  - **SLUB Dresden** (holding copyist manuscripts): **AI-bot block**.
- **Zero Symbolic ROI:** Pulling MEI-only encodings without cleared paired facsimiles yields zero ROI when the training corpus already contains `54,652` Tier-1 commercially allowlisted symbolic scores.

---

## 3. Verdict

- **DO NOT PULL / DO NOT TRAIN.** Permanently recorded as `QUARANTINED_LICENSE` in `harvests/freischutz-digital/` so no future agent repeats this probe.
