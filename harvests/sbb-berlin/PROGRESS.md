# Progress — `sbb-berlin`

## Chronological Pipeline Log

1. **2026-11-23..24 — Initial RISM `D-B` Route A & OpenScore Lieder Autographs (`harvest_rism_pdm.py`, `harvest_pdm_openscore.py`):**
   - Downloaded `2,963` `D-B` `PDM-1.0` pages inside `D:\tmp\rism-pdm-hw\`.
   - Harvested `D-B` Romantic autographs paired with OpenScore Lieder/chamber works into `D:\tmp\pdm-openscore-hw\` (e.g., Schumann `was-weinst-du-blumlein-d-b`, `o-lust-o-lust-d-b`, Cornelius `auftrag-d-b`, `trost-d-b`, Mendelssohn `op. 44 no. 1 d-b`), while reserving `5` commercial-safe SBB portrait works strictly for `suite31_hw` evaluation holdout.
2. **2026-12-02..03 — Targeted `archive_bsb_sbb` Wave (`harvest_bsb_sbb.py`):**
   - Harvested `308` `PDM-1.0` SBB pages across `46` unique works into `D:\tmp\hw_scale_100x\archive_bsb_sbb\` (alongside `1,977` BSB pages; `227` NC/InC manifests rejected across BSB+SBB; `0` eval overlap).
3. **2026-12-04 — Mega-Corpus `HWFleet-04` (`fleet_04_sbb`):**
   - Harvested `8,098` `100% 20c_21c` `PDM-1.0` pages across `518` unique works (`4.9386 GB` / `20.0 GB` quota; `7.68%` landscape; `76.3%` 3+ staves; `0.267 MB/s`, `25.6 pages/min`; `ATTRIBUTION_fleet_04.md` logged `8,280` / `5.053 GB` prior to final dedup).
   - Stopped early at `4.94 / 20.0 GB` due to `disk_guard_triggered:<55.5GB` on `D:\`.
   - Rejected `215` pages during harvest (`153` `no_stafflines`, `34` `dup_dhash`, `14` `bad_luminance`, `10` `bad_ink_frac`, `2` `too_low_res`, `2` `dup_sha256`).
4. **2026-12-04..05 — Music-Only Pruning, RLVR Packing, & `imslp_sbb_wien_gold1` GOLD Wave:**
   - Visual music-only pruning retained `6,711 / 8,098` (`82.9%`) SBB pages in `manifest_all_fleets_music_only.jsonl` (`100% 20c_21c`; `1,387` pruned; `44` also tagged in `megacorp_archival_prints_music_only.jsonl`).
   - Packed `551` SBB pages into `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar`; `639` `.jpg` files currently remain loose on disk in `fleet_04_sbb\`.
   - `D:\tmp\imslp_sbb_wien_gold1\` (`run_gold_harvest_wave1.py`): queued `36` works across SBB/BSB/Wien -> downloaded `279` canvases (`221` rejected for staff-count mismatch) -> promoted `1` verified SBB GOLD page (`SBB_PPN833525425_c008.jpg`, `19c`, `T5_vocal_ensemble`).
5. **2026-12-05..08 — Active Training Manifest Integration:**
   - Integrated `44` strict SBB rows into `uni_fullpage_v3_140m_v5.jsonl` (`27` `real_hw_pseudo`, `17` `real_hw_gold`).

## Key Bottlenecks

- **Polite IIIF Rate Limit & Local Disk Guard:** SBB IIIF throttled throughput to `0.267 MB/s` (`25.6 pages/min`, concurrency `<= 3`), and `HWFleet-04` tripped `disk_guard_triggered:<55.5GB` at `4.94 / 20.0 GB`, leaving `~15 GB` of `20c_21c` quota untapped.
- **GOLD Staff-Count Mismatch:** `imslp_sbb_wien_gold1` rejected `221/279` downloaded canvases for staff-count mismatch, yielding only `1` promoted SBB page in that wave.

## Experiment & Transcript References

- **Experiments:** `experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/`, `experiments/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold/`.
- **Transcripts:** `dd842155-8931-4f97-9016-33cda7cc365a`, `0b1d164b-4636-4df0-87f3-ee3807ce2f60`, `d51b5fd5-ba6f-4364-aca6-2e57d57bcfd8`, `31bd850a-5d36-4ea2-9494-6ec332d82eb3`, `0c80f7b8-7fc2-4f17-a36a-df7f82709a6a`.
