# Result — `rlvr-megacorp-10k`

- **Outcome Enum:** `DOWNLOADED_UNLABELED`

## Measured Pack Inventory (`rlvr_megacorp_unlabeled_10k_summary.json`)

| Metric | Measured Value |
|---|---:|
| **Total Packed Pages** | **`10,000`** (`domain="real_hw"`, `0` symbolic labels) |
| **Unique Works** | **`3,381`** (`~2.96` pages/work avg) |
| **Archive Size** | **`2.702 GB`** (`rlvr_megacorp_unlabeled_10k.tar`, `max_edge <= 1536`, JPEG `q=80`) |
| **Era Mix (`20c_21c` / `19c` / `<=18c` / `unk`)** | **`4,700` (`47.0%`) / `3,300` (`33.0%`) / `2,000` (`20.0%`) / `0` (`0.0%`)** (`80.0%` `19c–21c`) |
| **Multi-Staff (`3+` staves)** | **`8,861` (`88.61%`)** |
| **Pack Time** | `264.3 s` (local CPU) |
| **Archival Prints Split Out** | `44,496` pages → `megacorp_archival_prints_music_only.jsonl` |

## Institutional Archive Breakdown (`10,000` Pages Across `12` Archives)
1. **Digital Memory of Catalonia (MDC CSUC):** `2,897` (`28.97%`)
2. **SLUB Dresden (`D-Dl`):** `1,934` (`19.34%`)
3. **Austrian National Library / ÖNB Vienna (`A-Wn`):** `1,356` (`13.56%`)
4. **Bavarian State Library / BSB Munich MDZ (`D-Mbs`):** `1,038` (`10.38%`)
5. **Badische Landesbibliothek Karlsruhe (`D-KA`):** `883` (`8.83%`)
6. **Wienbibliothek im Rathaus (Vienna City Library):** `735` (`7.35%`)
7. **Berlin State Library / SBB (`D-B`):** `551` (`5.51%`)
8. **ULB Darmstadt:** `345` (`3.45%`)
9. **e-manuscripta.ch — `CH-Bu` (Basel):** `110` (`1.10%`)
10. **e-manuscripta.ch — `CH-Zz` (Zürich):** `108` (`1.08%`)
11. **Digital Commonwealth / Boston Public Library:** `25` (`0.25%`)
12. **e-manuscripta.ch — `CH-SO` (Solothurn):** `10` (`0.10%`)

## Why `DOWNLOADED_UNLABELED`
The `10,000`-page pure-HW corpus is 100% downloaded, pruned, balanced, packed (`2.702 GB`), and staged locally and on HF Private Hub as an **unlabeled** RLVR and dual-teacher consensus input pool (`0` ground-truth `bekern` labels inside the pack itself).
