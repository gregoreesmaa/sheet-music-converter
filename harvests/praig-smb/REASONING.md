# Legal & TDM Reasoning — `praig-smb` (`PRAIG/SMB` — Sheet Music Benchmark)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\praig-smb\test-00000-of-00001.parquet` (`366,854,135` bytes / `349.9 MB`, `685` pages)

---

## 1. Dataset Profile

- **Dataset Name:** `PRAIG/SMB` (*SMB: A Multi-Texture Sheet Music Recognition Benchmark*, University of Alicante — Pattern Recognition and Artificial Intelligence Group, PRAIG; arXiv `2506.10488`)
  - *Catalog Note:* Sometimes informally referenced as "Spanish Music Baroque" in earlier intake notes, the actual live Hugging Face dataset at `PRAIG/SMB` is **Sheet Music Benchmark** (`685` full-page printed Common Western Modern Notation scores with multi-texture backgrounds, region bounding boxes, and `**kern` / `ekern` transcriptions).
- **Canonical Source URL:** `https://huggingface.co/datasets/PRAIG/SMB`
- **Direct Data File URL:** `https://huggingface.co/datasets/PRAIG/SMB/resolve/main/data/test-00000-of-00001.parquet`
- **Exact License String:** `CC-BY-NC-4.0` (`license: cc-by-nc-4.0` in Hugging Face dataset card)
- **Volume & Format:** `685` full-page scores (`test` split) with per-region bounding boxes (`x, y, width, height` percentages), `raw`, `**kern`, and `ekern` encodings, plus `page_texture` metadata.
- **Era & Underlying Work Status:** Underlying compositions are **Public Domain** classical repertoire (Bach, Beethoven, Chopin, Grieg, Haydn, Hummel, Joplin, Landini, Liszt, Mozart, Ravel [d. 1937, `life+70` expired 2008], Scarlatti, Sousa [d. 1932], Weber — all `life+70` expired in both EU and US). The multi-texture renderings and aligned `ekern`/region annotations are contemporary academic creations by PRAIG.

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** Live Hugging Face API check (`https://huggingface.co/api/datasets/PRAIG/SMB`, commit `1b75cc87bb47791c647f4bd1e7a27016246bc1dd`, modified `2026-09-29`) confirmed `"private": false`, `"gated": false`, `"disabled": false`. Unauthenticated `HTTP HEAD` and `GET` to `data/test-00000-of-00001.parquet` returned `HTTP 200 OK` (`Content-Length: 366854135`).
- **Live `robots.txt` Check (`https://huggingface.co/robots.txt`):** Returns `HTTP 200 OK` with `User-agent: * / Allow: /`. **Zero** AI/TDM disallow rules.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to the parquet file:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
  - `X-Robots-Tag`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** Although the README retains historical instructions mentioning "Requesting access" and YAML frontmatter has a vestigial `extra_gated_fields: Affiliation: text`, Hugging Face gating is **completely disabled** (`"gated": false`) and the parquet file downloaded directly with zero login, zero click-through acceptance, and zero signed NC agreement.

---

## 3. Specific Legal Reasoning (EU + US)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² (Commercial TDM Exception):**
   - `PRAIG/SMB` is publicly and lawfully accessible on Hugging Face (`"gated": false`, unauthenticated `HTTP 200`) with zero machine-readable Art. 4(3) TDM opt-out (`robots.txt` clean, no `tdm-reservation`/`Content-Signal` headers).
   - Commercial TDM ingestion for OMR neural network training is statutorily permitted under **EU CDSM Art. 4** and **Estonian AutÕS § 19²**, as confirmed by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)**.

2. **EU CDSM Art. 14 / *Painer* + US *Bridgeman v. Corel*:**
   - Every underlying musical composition in `PRAIG/SMB` (Bach, Beethoven, Chopin, Grieg, Haydn, Hummel, Joplin, Landini, Liszt, Mozart, Ravel, Scarlatti, Sousa, Weber) is **Public Domain** in both the EU (`life+70` expired) and US. Faithful visual reproductions of PD works attract no new copyright under **EU Art. 14**, ***Painer***, and ***Bridgeman v. Corel***. Any original selection/arrangement or `ekern` annotation rights held by PRAIG are squarely covered by EU Art. 4 / AutÕS § 19².

3. **Creative Commons 4.0 § 2(a)(2) (Statutory Exceptions Supersede `-NC`):**
   - **CC-BY-NC-4.0 § 2(a)(2)** expressly preserves all statutory exceptions and limitations.
   - `CC-BY-NC-4.0` is not a machine-readable Art. 4(3) opt-out. Training proceeds under statutory TDM/Fair Use without redistributing the dataset, so the `-NC` restriction does not restrict commercial use of the trained OMR model weights.

4. **US 17 U.S.C. § 107 Fair Use:**
   - Intermediate copying of `685` multi-texture score pages and `**kern` labels to train a **functional, non-generative OMR engine** is transformative under ***Google Books*** and ***HathiTrust***, with zero market substitution and completely lawful open acquisition (distinguishable from ***Thomson Reuters v. Ross*** and ***Bartz v. Anthropic***).

5. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-task OMR model**, outside the EU AI Act Art. 3(63) GPAI definition.

---

## 4. Operational Safeguards

- **Private Storage Only:** Stored strictly at `D:\tmp\hw-nc-cleared\praig-smb\` (outside Git).
- **Zero Redistribution:** Raw images, `**kern`, `ekern`, and region JSONs from `PRAIG/SMB` are **NEVER** redistributed or bundled into shipped products.
- **EU Art. 4(2) Retention Hygiene:** Tagged `license_class=NC_TDM_CLEARED_PRIVATE`; raw files retained solely for private TDM training/ablation and purgeable post-training.
- **OMR-NorthStar v0.3 Eval-Leakage Check:** **MANDATORY** — Because `PRAIG/SMB` is itself a public benchmark of classical works (`bach`, `beethoven`, `chopin`, `mozart`, `scarlatti`, etc.), verify `0` image-hash and work-level overlap against `OMR-NorthStar v0.3` (`261` pages) before promoting any row into a training manifest.
