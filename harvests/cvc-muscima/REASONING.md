# Legal & TDM Reasoning — `cvc-muscima` (`CVC-MUSCIMA` + `MUSCIMA++ v2.0`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution)`
- **Review Date:** `2026-12-17`
- **Local Staging Paths:**
  - `D:\tmp\hw-nc-cleared\cvc-muscima\CVCMUSCIMA_WI.zip` (`984,118,102` bytes / `938.5 MB`, `1,000` 21c modern HW pages across 50 writers × 20 pages)
  - `D:\tmp\hw-nc-cleared\muscima-pp\MUSCIMA-pp_v2.0.zip` (`11,080,517` bytes / `10.57 MB`, `140` MuNG symbol-graph annotated pages)

---

## 1. Dataset Profile

- **Dataset Names:**
  - `CVC-MUSCIMA` (Writer Identification / full-page corpus, Computer Vision Center — UAB, Fornés et al. 2012)
  - `MUSCIMA++ v2.0` (ÚFAL, Charles University / OMR-Research, Hajič jr. & Pecina 2017 / v2.0 release)
- **Canonical Source URLs:**
  - `CVC-MUSCIMA WI`: `https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVCMUSCIMA_WI.zip` (official mirror maintained by OMR-Research / `omrdatasettools`; legacy `http://www.cvc.uab.es/cvcmuscima/CVCMUSCIMA_WI.zip` returned `HTTP 404`)
  - `MUSCIMA++ v2.0`: `https://github.com/OMR-Research/muscima-pp/releases/download/v2.0/MUSCIMA-pp_v2.0.zip` (official GitHub release `v2.0`)
- **Exact License Strings:**
  - `CVC-MUSCIMA`: `CC-BY-NC` (Creative Commons Attribution-NonCommercial)
  - `MUSCIMA++ v2.0`: `CC-BY-NC-SA 4.0` (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
- **Volume & Format:** `1,000` modern 21c handwritten pages (`50` adult musicians × `20` standardized pages of classical music) + `140` pages with dense MuNG (Music Notation Graph) XML symbol-level & structural annotations.
- **Era & Underlying Work Status:** Handwritten copies created in `2011–2012` (`21c` modern handwriting style, crucial for `VARIANCE.md v5` 20c–21c real-HW era balance) copying **Public Domain** classical repertoire (e.g., Bach, Mozart, Beethoven, Chopin, Schubert). The physical manuscript images and MuNG annotations are contemporary copyrighted works/databases by UAB CVC & Charles University.

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** Both `CVCMUSCIMA_WI.zip` (`HTTP 200 OK`, `Content-Length: 984118102`) and `MUSCIMA-pp_v2.0.zip` (`HTTP 200 OK`, `Content-Length: 11080517`) are publicly accessible via unauthenticated direct `HTTP GET` from official OMR-Research / `apacha` GitHub Releases.
- **Live `robots.txt` Check:**
  - `http://www.cvc.uab.es/robots.txt` (`HTTP 200 OK`): Disallows only `/wp-admin/`. Zero TDM/AI opt-out.
  - `https://github.com/robots.txt` (`HTTP 200 OK`): Does **not** disallow `/OMR-Research/`, `/apacha/`, or release downloads (`objects.githubusercontent.com`), and carries no TDM reservation on these repositories.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to both release asset URLs:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** Direct public download with zero login, zero click-through form, and zero signed NC contract.

---

## 3. Specific Legal Reasoning (EU + US)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² (Commercial TDM Exception):**
   - Both `CVC-MUSCIMA` and `MUSCIMA++ v2.0` are lawfully and publicly accessible online with **no** machine-readable Art. 4(3) TDM opt-out.
   - Under EU CDSM Art. 4 and **Estonian AutÕS § 19²**, copying lawfully accessible images and XML symbol graphs strictly for commercial TDM (training OMR neural network parameters) is statutorily authorized.
   - Reinforced by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)** affirming statutory TDM coverage for lawful-access training corpora.

2. **EU CDSM Art. 14 / *Painer* + US *Bridgeman v. Corel*:**
   - The underlying musical compositions transcribed by the 50 writers are Public Domain classical works (zero underlying composer copyright risk). While the 21c handwritten renderings and MuNG XML annotations carry contemporary rights of the dataset creators, TDM over those images/annotations is fully covered by EU Art. 4 / AutÕS § 19² and US § 107.

3. **Creative Commons 4.0 § 2(a)(2) (Statutory Exceptions & Non-Attachment of `-NC` / `-SA`):**
   - Under **CC 4.0 § 2(a)(2)** (and corresponding CC 3.0 § 2 "Fair Dealing Rights"), Creative Commons licenses explicitly preserve all statutory exceptions and limitations.
   - Neither `CC-BY-NC` nor `CC-BY-NC-SA 4.0` constitutes a machine-readable Art. 4(3) opt-out.
   - Because training proceeds under statutory TDM/Fair Use without redistributing any dataset files, neither `-NC` nor `-SA` ShareAlike attaches to the trained UniOMR model weights.

4. **US 17 U.S.C. § 107 Fair Use:**
   - Using `CVC-MUSCIMA` / `MUSCIMA++ v2.0` solely as intermediate statistical training data for a **functional, non-generative OMR engine** is strongly transformative under ***Authors Guild v. Google*** and ***Authors Guild v. HathiTrust***.
   - Zero market substitution: UniOMR does not redistribute or compete with an academic OMR benchmark dataset; it transcribes user-provided photographs of sheet music.
   - Distinct from ***Thomson Reuters v. Ross*** (direct headnote competitor) and ***Bartz v. Anthropic*** (pirated books; here files are lawfully and openly published).

5. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-task OMR model**, excluded from GPAI obligations under **EU AI Act Art. 3(63)**.

---

## 4. Operational Safeguards

- **Private Storage Only:** Stored strictly at `D:\tmp\hw-nc-cleared\cvc-muscima\` and `D:\tmp\hw-nc-cleared\muscima-pp\` (outside Git).
- **Zero Redistribution:** Raw images and MuNG XML graphs are **NEVER** redistributed, published, or bundled into shipped artifacts.
- **EU Art. 4(2) Retention Hygiene:** Tagged `license_class=NC_TDM_CLEARED_PRIVATE`; raw files kept only for private training/conversion and purgeable post-training.
- **OMR-NorthStar v0.3 Eval-Leakage Check:** **CRITICAL** — `VARIANCE.md v5` notes that `cvc-muscima` must be checked for any overlap against `OMR-NorthStar v0.3` (`261` pages) and `suite31_hw` / `Vault-60` before any training manifest promotion (`0` overlap required; exclude any colliding pages strictly).
