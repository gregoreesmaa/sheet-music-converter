# Legal & TDM Reasoning — `jazzmus` (`PRAIG/JAZZMUS`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\jazzmus\train-00000-of-00001.parquet` (`136,875,139` bytes / `130.5 MB`, `293` rows)

---

## 1. Dataset Profile

- **Dataset Name:** `PRAIG/JAZZMUS` (*Optical Music Recognition of Jazz Lead Sheets*, ISMIR 2025; University of Alicante PRAIG + JKU Linz)
- **Canonical Source URL:** `https://huggingface.co/datasets/PRAIG/JAZZMUS` (paper: `https://arxiv.org/abs/2509.05329`, Zenodo paper record: `https://zenodo.org/records/17811464`)
- **Direct Data File URL:** `https://huggingface.co/datasets/PRAIG/JAZZMUS/resolve/main/data/train-00000-of-00001.parquet`
- **Exact License String:** `CC-BY-NC-4.0` (`license: cc-by-nc-4.0` in Hugging Face dataset card)
- **Volume & Format:** `293` handwritten jazz lead-sheet pages (`train` split) with system-level bounding boxes, `**kern`, and `MusicXML` full-page encodings.
- **Era & Underlying Work Status:** `20c–21c` modern handwritten jazz lead sheets. Many underlying jazz standards are **In-Copyright** (composers/lyricists died post-1955 or still living), alongside some pre-1928/early-20c standards. Therefore, this dataset relies squarely on the **EU Art. 4 / AutÕS § 19² statutory TDM exception** and **US § 107 Fair Use**, NOT on Public Domain status.

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** Live Hugging Face API check (`https://huggingface.co/api/datasets/PRAIG/JAZZMUS`) confirmed `"private": false`, `"gated": false`, `"disabled": false`. Unauthenticated `HTTP HEAD` and `GET` to `data/train-00000-of-00001.parquet` returned `HTTP 200 OK` (`Content-Length: 136875139`).
- **Live `robots.txt` Check (`https://huggingface.co/robots.txt`):** Returns `HTTP 200 OK` with `User-agent: * / Allow: /`. **Zero** AI/TDM disallow rules.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to the parquet file and API:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
  - `X-Robots-Tag`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** Although the YAML frontmatter contains a vestigial `extra_gated_fields: Affiliation: text` field, gating is **disabled** (`"gated": false`) and the dataset is publicly downloadable without login, without clicking any agreement, and without signing any NC contract.

---

## 3. Specific Legal Reasoning (EU + US)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² (Commercial TDM Exception):**
   - `PRAIG/JAZZMUS` is openly and lawfully accessible on Hugging Face without gating or authentication bypass, and carries **no** machine-readable Art. 4(3) reservation of rights (`robots.txt` allows all; zero `tdm-reservation`/`Content-Signal` headers).
   - Under EU CDSM Art. 4 and **Estonian AutÕS § 19²**, commercial TDM reproductions and extractions for training statistical OMR model weights are expressly permitted on lawfully accessible copyrighted works (including in-copyright 20c–21c jazz lead sheets) absent a machine-readable opt-out.
   - Supported by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)**, confirming statutory TDM protection for lawful-access dataset ingestion and AI model training.

2. **EU CDSM Art. 14 / *Painer* + US *Bridgeman v. Corel*:**
   - Not relied upon as the primary basis here because the handwritten jazz lead sheets and most underlying 20c–21c jazz compositions are contemporary/in-copyright works (for the minor subset of pre-1928 PD melodies, Art. 14 / *Bridgeman* reinforces non-protection of slavish scans, while EU Art. 4 / US § 107 covers the entire corpus uniformly).

3. **Creative Commons 4.0 § 2(a)(2) (Statutory Exceptions Supersede `-NC`):**
   - **CC-BY-NC-4.0 § 2(a)(2)** explicitly states that the license does not reduce, limit, or restrict any statutory exception or limitation (such as EU Art. 4 / AutÕS § 19² TDM or US § 107 Fair Use).
   - The `CC-BY-NC-4.0` tag is a license grant for redistribution/adaptation — **not** an Art. 4(3) machine-readable TDM opt-out. Because UniOMR is trained strictly under statutory TDM/Fair Use without redistributing the dataset, the `-NC` clause does not restrict commercial deployment of the trained OMR weights.

4. **US 17 U.S.C. § 107 Fair Use:**
   - Intermediate copying of `293` handwritten jazz lead sheets to train a **functional, non-generative OMR transcription model** (converting user-supplied images into editable notation) is quintessentially transformative under ***Google Books* (2d Cir. 2015)** and ***HathiTrust* (2d Cir. 2014)**.
   - UniOMR cannot and does not output or substitute for the jazz standards in `JAZZMUS`; it only reads chord symbols, jazz handwriting, and lead-sheet layout from *the user's own input sheet music*.
   - Cleanly distinguishable from ***Thomson Reuters v. Ross Intelligence* (D. Del. 2025)** (non-transformative competing legal-search product) and ***Bartz v. Anthropic* (N.D. Cal. 2025)** (pirated shadow-library books; here access is completely lawful and open).

5. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-purpose OMR vision-to-notation model**, outside the scope of General-Purpose AI (GPAI) models defined in **EU AI Act Art. 3(63)**.

---

## 4. Operational Safeguards

- **Private Storage Only:** Stored strictly at `D:\tmp\hw-nc-cleared\jazzmus\` (outside Git) and private HF storage if backed up.
- **Zero Redistribution:** Raw images, `**kern`, and `MusicXML` annotations from `PRAIG/JAZZMUS` are **NEVER** redistributed, committed to Git, or bundled in any shipped app or benchmark.
- **EU Art. 4(2) Retention Hygiene:** Tagged `license_class=NC_TDM_CLEARED_PRIVATE`; raw copies retained solely for private TDM training and purgeable after training completion.
- **OMR-NorthStar v0.3 Eval-Leakage Check:** Verify `0` overlap (hash + title/work ID) against `OMR-NorthStar v0.3` (`261` pages) prior to manifest promotion.
