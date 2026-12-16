# PROGRESS — `nifc-polish-hw`

## Completed Waves
1. **Upstream Corpus Audit (`D:\tmp\nifc_polish_scores\audit_summary.json`):**
   - Audited `8,918` `.krn` files (`8,911` `CC-BY-4.0`, `7` empty header): `5,104` manuscripts (`2,173` `19c`, `268` `20c`, `1,024` `<=18c`, `1,639` `unknown`; `3,465` `death <= 1950`), `2,621` prints, `701` likely print, `492` unclassified. Plus `512` `.krn` in `D:\tmp\nifc-chopin-repo`.
2. **Stage-1 Unlabeled & Symbolic Bootstrap (`tmp-train/mvd/harvest_nifc_polish_hw.py` → `D:\tmp\nifc-polish-hw/`):**
   - `4,869` candidates (`4,837` NIFC `/rekopisy/` across `1,135` unique manuscripts + `32` SBB `PDM-1.0`).
   - Symbolic conversion: `212` attempted → **`202` passed** (`95.28%`, `1,066,593` bekern tokens, `250,315` pitched notes).
   - Harvested **`150` works / `943` pages** (`184` portrait / `759` landscape; `985` files in `pages/`), hardlinked into `D:\tmp\unlabeled-10k-real\nifc_hw\images` (`0` eval overlap).
3. **Diplomatic Full-Score Real-HW GOLD Waves (`scripts/harvest_nifc_gold.py`):**
   - `nifc_wave1`: `221` GOLD pages (`298` imgs, `5,599` bekerns).
   - `nifc_wave2`: `226` GOLD pages (`226` clean + `406` photo imgs, `3,981` bekerns; W1+W2 clean = `312`).
   - `nifc_wave3`: `63` GOLD pages (`63` clean + `82` photo imgs, `1,178` bekerns; W1–3 combined = `374`).
   - `nifc_wave4` (partbooks pilot): `3` GOLD pages (`122` bekerns).
   - `nifc_anon_19c`: `9` GOLD pages (`86` bekerns).
   - Pooled pre-eyeball (`D:\tmp\nifc_all_503_gold_65_35.jsonl`): **`501` rows** across `463` works (`65.1%` photo).
   - Post-eyeball QA cleaned (`D:\tmp\nifc_all_clean_gold_65_35.jsonl`): **`347` rows** across `319` works (`65.4%` photo; `291` `19c`, `56` `20c_21c`).
4. **Historic Engraved Print Waves (`D:\tmp\nifc_engraved_wave1/`, `wave2/`):**
   - `nifc_engraved_wave1`: **`331` `pre_engraved` pages** (`65/35` photo/clean, `5,946` bekerns; `271` `20c_21c`, `60` `19c`).
   - `nifc_engraved_wave2`: `2` pages (`30` bekerns).
5. **Standalone Partbooks Staging & Kaggle `2×T4` Alignment:**
   - Staged **`1,158` works / `25,970` page images / `13,891` part XMLs** in `D:\tmp\nifc_partbooks_staged\`.
   - Kaggle `2×T4` (`omr-hw-gold-align-nifc-pb-t4`, `75`-work batch, teacher `iter27_s2 step_006000_ema.pt`, `10,859.7 s`): **COMPLETE** → **`+55` promoted GOLD pages** (`246` bekern files) uploaded to HF `datasets/iter28/hw_gold_align_nifc_pb_t4/`.
6. **2026-12-16 CPU Model-Free Multi-Staff Alignment (`D:\tmp\rism-gold-aligned-imslp-nifc-v2\`):**
   - Filtered `D:\tmp\nifc-polish-hw\manifest.jsonl` (`150` works) for unaligned dated `1..7`-part works: `103` already active in `v5`/`nifc_all_clean_gold_65_35`, `20` parts out of range (`>=8` orchestral scores), `12` undated `Anonim` (`era=unknown`), leaving **`15` unaligned multi-staff works** (`93` canvases / `161` spread-expanded pages, prioritizing `20c_21c` Paderewski & `19c` Szymanowska/Kurpiński/Dobrzyński).
   - Promoted **`0` pages**: `107` `rej_staff_count_mismatch`, `23` `rej_dp:rej_part_measure_mismatch` (Humdrum→MusicXML RH/LH measure-count mismatch in Paderewski keyboard works), `12` `rej_dp:no_valid_dp_path`, `14` `rej_dp:tier1_decoy_fail` (`11` `s0`, `3` `s1`), `3` `rej_dp:tier3_low_sys_score_s0`, `3` `skip_xml_shape_out_of_range`, `2` `rej_dp:tier2_low_staff_r_s0`.
7. **Active Training Manifest Integration:**
   - **`712` real-scan NIFC rows** (`350` `real_hw_gold` + `362` `pre_engraved`) + **`3,223` synthetic HW rows** (`2,757` `hw_sim` + `466` `synth_hw`) live in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`711` real + `2,670` `hw_sim` in `iter29`).

## Remaining / Active Backlog
- Ingest the `+55` HF-uploaded `omr-hw-gold-align-nifc-pb-t4` partbook GOLD pages (after eyeball QA) into the next training manifest.
- Dispatch remaining `~1,083` staged partbook works (`D:\tmp\nifc_partbooks_staged\`) in further free Kaggle `2×T4` batches as needed.
