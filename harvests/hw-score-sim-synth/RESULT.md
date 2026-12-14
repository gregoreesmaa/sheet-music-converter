# Result — `hw-score-sim-synth`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Wave / Pool | Rows / Pages | Engine / Provenance | Status |
|---|---:|---|---|
| **`EXP-D25..D30` Certified Zero-Bug `v5`** (`30/30` Kaggle CPU shards) | **`32,942`** | `hw-score-sim@a66d471` + `doc-photo-degrade@d49019e` | **PROMOTED** (`54/54` eyeball PASS) |
| **`EXP-D11..D21` Pre-R1 `v0.10.19+`/`v4`** (`11` Kaggle CPU waves) | **`48,556`** unpacked (`49,088` raw) | `hw-score-sim@dc3d9d3..9ccd127` + `doc-photo-degrade@bcd03ad..345de60` | **PROMOTED** (on `D:\tmp\`) |
| **`EXP-D8..D9` + Local `v0.10.19` / `20c21c` Waves** | **`13,223`** (`1,500 + 4,500 + 5,000 + 1,223 + 1,000`) | `hw-score-sim@v0.10.14..v0.10.19` | On disk (`D:\tmp\`) |
| **`EXP-D22..D24` (incl. `EXP-D22b` `3,750`)** | `3,750+` | Pre-`sim50_r4` Bug-B / R1–R8 | **QUARANTINED** (excluded from SFT) |
| **`v5` Certified Training Slice** (`uni_fullpage_v3_140m_v5.jsonl`) | **`28,670`** (`25,333` `hw_sim` + `3,337` `synth_hw`) | `49.13%` of `58,352`-row `v5` corpus | **ACTIVE IN `v5` SFT** |
| **`EXP-D31` Dense/Percussion/TAB/Jazz Refresh** | `6,000–7,500` (target, `<=50%` `hw_sim`) | Kaggle 5-way CPU (`$0 / 0 CU`) | **PLANNED / READY** |

## Certified `v5` Slice Breakdown (`28,670` rows)
- **Era Breakdown:** `20c_21c`: **`18,406`** (`64.20%` — at `65.0%` `[P0]` cap!) · `<=18c`: **`5,656`** (`19.73%`) · `19c`: **`4,608`** (`16.07%`) · `unknown`: **`0`**.
- **Capture Parity:** `photo`: **`18,718`** (`65.29%`) · `clean`: **`9,952`** (`34.71%`).
- **Top Subclusters (`v5`):** `dense_choir_orch` (`4,509`), `cont_clef_sq` (`3,026`), `modern_tablet_stylus` (`2,906`), `modern_ballpoint_black` (`2,264`), `modern_rehearsal_annotated` (`2,028`), `modern_fineliner_jazz` (`2,019`), `dense_piano_2staff` (`1,618`), `cont_clef_chamber_vocal` (`1,499`), `hwsim_v01019_5k_bach_t4_fb` (`714`), `modern_pencil_hb` (`515`), `hwsim_v01019_5k_nonlatin` (`497`), `modern_ballpoint_blue` (`483`), `hwsim_v01019_5k_jazz_slash` (`424`), `hwsim_v01019_5k_multiling_l3` (`368`).

## Why `PARTIAL_ACTIVE`
`81,498+` clean verified full-page synthetic-HW pages (`32,942` certified `a66d471` + `48,556` `EXP-D11..D21`) are already generated and `28,670` are active in `v5` SFT, while `EXP-D31` is planned to target remaining NorthStar v0.3 long-tail deficits (dense `T6` jazz/big-band, 2-voice percussion, dual Standard+TAB, `ProseLayoutHead`) without breaching the `65.0%` `hw_sim 20c_21c` era cap.
