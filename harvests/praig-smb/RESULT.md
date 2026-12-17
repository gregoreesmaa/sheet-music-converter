# Result — `praig-smb`

- **Outcome Enum:** `ACTIVE_PRIVATE_EU_LOCAL_ONLY` *(re-pulled, CCARH ARR rows dropped, NorthStar v0.3 / Vault-60 / `suite31_hw` leakage-checked, converted to `bekern-full` `rust_compile_ok=true`, and strict-audited `EXIT 0 PASS` on `2026-12-17`)*

## Measured Inventory Summary

| Artifact | Scope / Counts (`2026-12-17`) | Notes |
|---|---|---|
| `D:\tmp\hw-nc-cleared\praig-smb\test-00000-of-00001.parquet` | `685` raw rows (`366,854,135` bytes / `349.9 MB`) | Musical `page_texture`: `Pianoform` `469`, `Monophonic` `115`, `Quartet` `79`, `PianoAndVoice` `12`, `Other` `10` |
| `D:\tmp\hw-nc-cleared\praig-smb\README.md` | `5,459` bytes | Dataset card & citation (`arXiv:2506.10488`) |
| **CCARH ARR Dropped** | **`8`** rows | Haydn Op. 74 / Op. 76 / Op. 77 quartets (`00014`, `00033`, `00139`, `00290`, `00509`, `00528`, `00537`, `00632`) |
| **Eval-Leakage Dropped** | **`52`** rows | `32` perceptual `dhash <= 10` + `20` `eval_guard` metadata matches against NorthStar v0.3 / Vault-60 / `suite31_hw` |
| **Parse Skipped** | **`13`** rows | `m21_smb` Humdrum parse failures |
| **`D:\tmp\iter36_praig_smb_eu_pd.jsonl`** | **`612` converted rows** | `bekern-full`, `rust_compile_ok=true`, `bekern_canon` lyrics-free, RGB-only, `private_train_art4=True`, `art4_slug="praig-smb"`, `eu_local_only=True`, `retention_ttl_days=30` |

## Summary Verdict
**KEEP (`EU_LOCAL_ONLY`, `612` converted rows).** `100%` EU Public Domain underlying compositions (all `14` composers died `<= 1937` → EU PD by `2008`), `8` CCARH ARR rows dropped, `52` eval-leakage rows dropped, `CC-BY-NC-4.0`/`CC-BY-NC-SA-4.0` annotations cleared under EU CDSM Art. 4 / Estonian AutÕS § 19² & § 75⁴/§ 75⁶ + CC 4.0 § 2(a)(2). Restricted strictly to local Estonian RTX 4080 SUPER training (`zero` US cloud upload) with a `30`-day post-training local purge TTL. See [`REASONING.md`](REASONING.md).
