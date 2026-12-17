# Legal & TDM Reasoning — `praig-smb` (`PRAIG/SMB` — Sheet Music Benchmark)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution, STRICT EU_LOCAL_ONLY, 30-Day Post-Training Purge TTL)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\praig-smb\test-00000-of-00001.parquet` (`366,854,135` bytes / `349.9 MB`, `685` raw pages; `8` CCARH ARR rows explicitly dropped prior to conversion)

---

## 1. Dataset Profile

- **Dataset Name:** `PRAIG/SMB` (*SMB: A Multi-Texture Sheet Music Recognition Benchmark*, University of Alicante — Pattern Recognition and Artificial Intelligence Group, PRAIG; arXiv `2506.10488`)
  - *Catalog Note:* Sometimes informally referenced as "Spanish Music Baroque" in earlier intake notes, the actual live Hugging Face dataset at `PRAIG/SMB` is **Sheet Music Benchmark** (`685` full-page printed Common Western Modern Notation scores with multi-musical-texture engravings, region bounding boxes, and `**kern` / `ekern` transcriptions).
- **Canonical Source URL:** `https://huggingface.co/datasets/PRAIG/SMB`
- **Direct Data File URL:** `https://huggingface.co/datasets/PRAIG/SMB/resolve/main/data/test-00000-of-00001.parquet`
- **Exact License String:** `CC-BY-NC-4.0` (`license: cc-by-nc-4.0` in Hugging Face dataset card; upstream KernScores/humdrum annotations include `CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0` notices, plus `8` CCARH All-Rights-Reserved rows which are **explicitly dropped**).
- **Volume & Format:** `685` full-page scores (`test` split) with per-region bounding boxes (`x, y, width, height` percentages), `raw`, `**kern`, and `ekern` encodings, plus `page_texture` metadata.
  - **`page_texture` Semantics (Musical Texture, NOT Paper Texture):** `page_texture` classifies the **musical/scoring texture** of the engraved score — `Pianoform` (`469`), `Monophonic` (`115`), `Quartet` (`79`), `PianoAndVoice` (`12`), and `Other` (`10`) — **not** physical paper grain or visual background texture.
- **Era & Underlying Work Status (`100% EU Public Domain` — STRICT `EU_LOCAL_ONLY`):**
  - Every underlying musical composition in `PRAIG/SMB` comes from `14` classical composers who **all died `<= 1937`** (Bach, Beethoven, Chopin, Grieg, Haydn, Hummel, Joplin, Landini, Liszt, Mozart, Ravel [d. 1937], Scarlatti, Sousa [d. 1932], Weber). Under EU `life+70`, **100% of underlying compositions entered the EU Public Domain by `2008`**.
  - **US URAA Caveat (Why `EU_LOCAL_ONLY` Is Mandatory):** Late works by Maurice Ravel (e.g., works first published `>= 1931`) may remain protected in the United States under **US URAA (17 U.S.C. § 104A)** 95-year publication terms. We therefore make **NO** US-PD claim for late Ravel and instead enforce **STRICT `EU_LOCAL_ONLY`** processing: all raw files, converted JSONL rows (`eu_local_only=True`), and training steps execute **exclusively on local hardware in Estonia (RTX 4080 SUPER)** with **zero upload to US servers** (zero Hugging Face Hub, Colab, Kaggle, or Modal transfer). Under territorial copyright principles (*Subafilms, Ltd. v. MGM-Pathe Communications Co.*, 24 F.3d 1088 (9th Cir. 1994) (en banc) and *Getty Images v. Stability AI* [2025] EWHC 2863 (Ch) on extraterritorial training), wholly non-US training on EU-PD works does not trigger US Title 17 reproduction liability.
- **Explicit Exclusion of `8` CCARH ARR Rows:**
  - `8` Haydn string quartet rows (`00014` `haydn_op76n6_04_p0`, `00033` `haydn_op74n1_02_p0`, `00139` `haydn_op77n2_02_p0`, `00290` `haydn_op74n2_01_p0`, `00509` `haydn_op74n3_03_p0`, `00528` `haydn_op76n1_02_p0`, `00537` `haydn_op76n2_03_p0`, `00632` `haydn_op74n2_03_p0`) carry embedded CCARH All-Rights-Reserved notices (`"Rights to all derivative editions reserved"` / `Copyright (c) 1994, 2000 Center for Computer Assisted Research in the Humanities`). All `8` rows are **hard-dropped** during conversion and never enter `D:\tmp\iter36_praig_smb_eu_pd.jsonl`.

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

## 3. Specific Legal Reasoning (EU / Estonia + Calibrated Risk Caveats)

1. **100% EU Public Domain Compositions + EU CDSM Art. 14 / *Painer*:**
   - All `14` composers died `<= 1937` (EU Public Domain by `2008`). Faithful visual engravings of EU-PD compositions attract no new visual copyright under **EU CDSM Art. 14** and ***Painer* (CJEU C-145/10)**.
   - Dropping the `8` CCARH ARR rows removes the only embedded All-Rights-Reserved edition notices in the corpus.

2. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² + § 75⁴ / § 75⁶ (Commercial TDM & Database Extraction):**
   - Remaining PRAIG `ekern`/region annotations and `CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0` encodings are lawfully and publicly accessible on Hugging Face (`"gated": false`, unauthenticated `HTTP 200`) with zero machine-readable Art. 4(3) TDM opt-out (`robots.txt` clean, no `tdm-reservation`/`Content-Signal` headers).
   - Commercial TDM reproductions and database extractions for OMR neural network training are statutorily permitted under **EU CDSM Art. 4** and **Estonian AutÕS § 19²** (copyright TDM) alongside **Estonian AutÕS § 75⁴ / § 75⁶** (*sui generis* database right TDM).
   - **Creative Commons 4.0 § 2(a)(2):** Expressly preserves all statutory exceptions and limitations; `-NC` / `-NC-SA` terms do not override EU Art. 4 / AutÕS § 19² / § 75⁴–§ 75⁶ when raw data is never redistributed.

3. **Calibrated Case-Law Caveats (*Kneschke*, *GEMA*, *Ross* 3d Cir. Sept 2026):**
   - ***Kneschke v. LAION* (OLG Hamburg, Dec 10, 2025, 5 U 104/24):** Supports Art. 4 TDM legality where no machine-readable opt-out exists, though appellate/CJEU harmonization on exact opt-out syntax remains evolving; we maintain zero-opt-out verification logs and strict retention hygiene.
   - ***GEMA v. OpenAI* (LG München I, Nov 2025):** Highlights that Art. 4 covers analytical TDM extraction, **not** verbatim memorization or reproduction of protected expression in model outputs. UniOMR (`144M` parameters) is a **non-generative, image-conditioned OMR transcription engine** (it cannot generate music from memory; it only transcribes a user-supplied page image), and all underlying compositions in `PRAIG/SMB` are EU PD.
   - ***Thomson Reuters v. Ross Intelligence* (3d Cir., Sept 2026):** Reinforces that US Fair Use (§ 107) is narrow when training on protected non-PD annotations for competing uses. We do **not** rely on US § 107 for `PRAIG/SMB` — instead, `PRAIG/SMB` is strictly quarantined to **`EU_LOCAL_ONLY`** (Estonia RTX 4080S, zero US cloud upload) under EU PD + EU Art. 4 / AutÕS § 19² & § 75⁴–§ 75⁶, with *Subafilms* (9th Cir.) and *Getty v. Stability AI* [2025] confirming territorial boundaries.

4. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-task OMR model**, outside the EU AI Act Art. 3(63) GPAI definition.

---

## 4. Operational Safeguards

- **STRICT `EU_LOCAL_ONLY`:** All raw parquet files, extracted pages/bekerns, and `D:\tmp\iter36_praig_smb_eu_pd.jsonl` stay strictly on local Estonian hardware (`RTX 4080 SUPER`). **NEVER** upload to US Hugging Face Hub, Google Colab, Kaggle, or Modal.
- **Zero Redistribution:** Raw images, `**kern`, `ekern`, and region JSONs from `PRAIG/SMB` are **NEVER** redistributed or committed to Git.
- **30-Day Post-Training Local Purge TTL (`retention_ttl_days=30`):** Per **EU Art. 4(2)** retention hygiene, every row is tagged `private_train_art4=True`, `art4_slug="praig-smb"`, `eu_local_only=True`, `retention_ttl_days=30`; local raw/extracted artifacts are purged within `30` days after training completion.
- **OMR-NorthStar v0.3 / Vault-60 / `suite31_hw` Eval-Leakage Guard:** Enforced at conversion time (metadata + SHA-256 + perceptual dHash `<= 10`).
