# Pointers — `scorestroke`

## Upstream Source
- **Hugging Face Dataset:** `https://huggingface.co/datasets/Dddixyy/music-ocr-vectors` (`ScoreStroke`)

## Local Disk Paths
- **Raw HF Snapshot:** `D:\tmp\music_ocr_vectors\repo\` (`28` folders under `data/`, `239` PNG + SVG + `metadata.jsonl`)
- **Audit Script & Contact Sheet:** `D:\tmp\music_ocr_vectors\audit_vectors.py`, `D:\tmp\music_ocr_vectors\contact_sheet_10.png`
- **Converted `VARIANCE.md v5` Outputs:** `D:\tmp\scorestroke_v5\`
  - Clean RGB PNGs (`95`): `D:\tmp\scorestroke_v5\pages_clean\`
  - Photo-Degraded JPEGs (`144`): `D:\tmp\scorestroke_v5\pages_photo\`
  - Canonical `bekern-full` Targets (`239`): `D:\tmp\scorestroke_v5\bekerns\`
  - Intermediate MusicXML (`239`): `D:\tmp\scorestroke_v5\xml\`
  - Standalone Manifest (`239` rows): `D:\tmp\scorestroke_v5\manifest.jsonl`
- **Combined `iter36` Delivery Manifest:** `D:\tmp\iter36_scorestroke_ossq_hw.jsonl`

## Tools & Verification
- **Rust Serializer/Validator:** `converter/assembly-serialize/target/release/assembly-serialize.exe` (`bekern --full`, `bekern-decode`)
- **Phone-Photo Degradation:** `data-gen/photo-degrade/target/release/photo-degrade.exe` (`--format jpeg --seed 20261217`)
- **CI Auditor:** `tmp-train/mvd/audit_hw_variance.py --strict --require-v3-schema --require-bekern-full`
