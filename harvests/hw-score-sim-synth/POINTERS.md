# Pointers — `hw-score-sim-synth`

## Companion Engine Repos
- `C:\Users\grego\projects\hw-score-sim` (`hw-score-sim@a66d471` certified zero-bug release)
- `C:\Users\grego\projects\doc-photo-degrade` (`doc-photo-degrade@d49019e` `VarianceV4` phone-photo engine)
- `C:\Users\grego\projects\mscz-rs` (`mscz-rs@ac51588` `bekern --full` serializer/validator)

## Local Disk Artifacts (`D:\tmp\`)
- **Certified Zero-Bug `v5` Unpacked Waves (`32,942` rows):**
  - `D:\tmp\exp_d25_unpacked\manifest_exp_d25_local.jsonl` (`5,507`)
  - `D:\tmp\exp_d26_unpacked\manifest_exp_d26_local.jsonl` (`5,501`)
  - `D:\tmp\exp_d27_unpacked\manifest_exp_d27_local.jsonl` (`5,505`)
  - `D:\tmp\exp_d28_unpacked\manifest_exp_d28_local.jsonl` (`5,530`)
  - `D:\tmp\exp_d29_unpacked\manifest_exp_d29_local.jsonl` (`5,441`)
  - `D:\tmp\exp_d30_unpacked\manifest_exp_d30_local.jsonl` (`5,458`)
- **Pre-R1 `v0.10.19+`/`v4` Unpacked Waves (`48,556` rows):**
  - `D:\tmp\exp_d11_unpacked\` .. `D:\tmp\exp_d21_unpacked\` (`manifest_exp_d{11..21}_local.jsonl`)
- **Local & Earlier Waves:**
  - `D:\tmp\hwsim_v01019_5k\manifest.jsonl` (`5,000`), `D:\tmp\hwsim_20c21c_local_1200\manifest.jsonl` (`1,223`), `D:\tmp\hwsim_20c21c_local_wave2_1000\manifest.jsonl` (`1,000`), `D:\tmp\exp_d8_unpacked\` (`1,500`), `D:\tmp\exp_d9_unpacked\` (`4,500`).
- **Quarantined (DO NOT MERGE):** `D:\tmp\exp_d22b_unpacked\` (`3,750` pre-`sim50_r4` Bug-B).
- **Certified `v5` Training Manifest (`28,670` rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- Certified `v5` waves: `exp_d{25..30}{a..e}_hwsim_v5_cert_full/` (`10` `.tar` shards + manifests + summaries per wave)
- `v4` waves: `datasets/iter20/exp_d{11..21}_hwsim_*_full/`
- Planned `EXP-D31`: `datasets/exp_d31_dense_hw_refresh/exp_d31{a..e}/`
- Public HF release (`5,000` pages subset): `Open Sheet Music Archive` → `synthetic-handwritten-music-5k`

## Repo Scripts & Experiment Docs
- Local renderers & builders: `tmp-train/mvd/build_hwsim_v01019_5k.py`, `tmp-train/mvd/render_hwsim_20c21c_local.py`, `tmp-train/mvd/audit_hw_variance.py`
- Key experiment outcomes & plans:
  - `experiments/2026-12-06T16-00-exp-d21-hwsim-v4-dc2b776-full/OUTCOME.md`
  - `experiments/2026-12-07T15-15-exp-d25-hwsim-v5-cert-full/OUTCOME.md` .. `experiments/2026-12-08T02-07-exp-d30-hwsim-v5-cert-full/OUTCOME.md`
  - `experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md`
