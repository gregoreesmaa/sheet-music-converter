# Sheet Music Converter

**Phone photo / scan / handwritten sheet music in → MuseScore 4 (`.mscz`) & MusicXML 3.1 out.**

A permissive-licensed (`MIT / BSD / Apache / CC0 / CC-BY / PD` — zero AGPL/GPL in training or inference) optical music recognition (OMR) system and synthetic training-data factory built in **Rust** and **PyTorch**.

- **Accuracy target:** `>= 0.90` Strict Note F1 (`0` median fixes/page) across clean prints, phone photos, and handwritten manuscripts.
- **Deployment target:** Autonomous, zero-human-in-the-loop transcription compact enough for **in-browser WASM/WebGPU** execution (`< 55 MB` core budget; current WebUI default `EXP-L3 step_000400.pt` runs in WebGPU at **`1.28 s` encode / `75.6 tok/s` decode**, `0` OOM).

---

## Measured Scoreboard (OMR-NorthStar v0.3 & `suite31_hw`)

Apples-to-apples **OMR-NorthStar v0.3** (via companion [`omr-northstar`](https://github.com/gregoreesmaa/omr-northstar)) and **`suite31_hw`** Strict Musical Note F1 (`data-gen/score-corpus/suite31/suite31_hw_manifest.json`):

| Checkpoint | Role / Recipe | NorthStar `NS` | `M_geom` / `Tier-W` | `HWM` (`CFR`) | `NC` Pass (`NMHR`) | `suite31_hw` Printed (`Clean/Photo`) | `suite31_hw` `HW11_valid` (`Clean/Photo`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EXP-L5b step_000200.pt`** | **All-Time `24/24`-NC Champion** (`v23` Dr. GRPO on `iter25_s2 6k`) | `55.06` | **`69.91`** / `65.10` | `41.99` (`25.0%`) | **`24/24` (`0.0%`)** | — | `0.5252` / **`0.4658`** (`100%/100%` DecOK) |
| **`EXP-L3 step_000400.pt`** | **Current WebUI Default** (WebGPU `1.28 s` enc / `75.6 tok/s` dec) | **`55.77`** | — | **`42.27` (`15.0%`)** | — | **`0.9739` / `0.9477`** | `0.5212` / `0.4368` |
| **`iter25_s2 4k` EMA** | **Best SFT Baseline** (`ALS 89.53`, `0.00%` CFR on 43 ALS pages) | `54.18` | — | — | — | — | **`0.5425`** / `0.4570` |
| **`iter25_s2 6k` EMA** | SFT Base for `EXP-L5b` | — | — / **`65.51`** | — | — | — | — |

> **Highlights:** `EXP-L5b step_000200.pt` sets all-time records on `M_geom = 69.91`, `ALS = 89.75`, and `HW11_valid` photo (`0.4658`) with `24/24` negative-control pass (`0.0% NMHR`), `CDR = 79.95`, `RWP = 79.26`, `S_note = 0.8550`, `S_struct = 0.9021`, `S_expr_music = 0.8044`, `20c_21c = 64.74`, and `median_wFPP = 16.50`. See [`docs/UNIOMR.md`](docs/UNIOMR.md) for the full architecture, RLVR-Next stack (`train_grpo_rlvr.py`), and benchmark breakdown.

---

## Public Datasets (`Open Sheet Music Archive` — `20,000` Pages)

Published on Hugging Face in Parquet + native `Image()` format:

| Dataset | Size | Description |
| :--- | :---: | :--- |
| **[`gregoreesmaa/archival-handwritten-music-10k`](https://huggingface.co/datasets/gregoreesmaa/archival-handwritten-music-10k)** | `10,000` pages | Real 18c–21c archival handwritten music manuscripts |
| **[`gregoreesmaa/vintage-engraved-music-5k`](https://huggingface.co/datasets/gregoreesmaa/vintage-engraved-music-5k)** | `5,000` pages | Vintage engraved music plates |
| **[`gregoreesmaa/synthetic-handwritten-music-5k`](https://huggingface.co/datasets/gregoreesmaa/synthetic-handwritten-music-5k)** | `5,000` pages | Paired `image` + `bekern` synthetic handwritten scores |

---

## Ecosystem & Repository Layout

Four standalone companion repositories pair with the Rust data-gen/converter crates and neural OMR trainers in this repo:

### Companion Repos

| Repository | Language | Role |
| :--- | :---: | :--- |
| **[`mscz-rs`](https://github.com/gregoreesmaa/mscz-rs)** | Rust | MusicXML 3.1/4.0 ↔ MuseScore 4 (`.mscx` / `.mscz`) serializer, validator, and `bekern` notation compiler |
| **[`hw-score-sim`](https://github.com/gregoreesmaa/hw-score-sim)** | Python | Multi-style vector-stroke handwritten sheet-music simulator (polyphony, slurs, tuplets, lyrics, `bekern` export) |
| **[`doc-photo-degrade`](https://github.com/gregoreesmaa/doc-photo-degrade)** | Rust | Deterministic CPU/WGPU phone-photo degradation engine (paper aging, bend, perspective, optics, noise, UV masks) |
| **[`omr-northstar`](https://github.com/gregoreesmaa/omr-northstar)** | Python | Multi-tier OMR-NorthStar v0.3 benchmark suite (`CDR`, `RWP`, `ALS`, `HWM`, negative controls, weighted fixes/page) |

### In-Repo Rust Crates & Neural Trainer

| Path | What It Does |
| :--- | :--- |
| `data-gen/score-render` | MusicXML/MEI/ABC/MSCX/MSCZ → clean PNG + ground-truth JSON (MuseScore batch / Verovio / LilyPond / stub; multi-font + European metric paper presets) |
| `data-gen/hand-ink` | Deterministic Rust handwritten-ink raster variant (`render → hand-ink → vary → degrade → pack`) |
| `data-gen/notation-vary` | Transpose/respace variants + copy-paste rare symbols (dots, staccato) |
| `data-gen/photo-degrade` | Clean PNG → phone-photo JPEG/PNG + JSON param records (CPU + WGPU `--gpu` backend, geometry-preserving) |
| `data-gen/dataset-pack` | Pair validation by stem, train/val/test split, SHA-256 manifest, DVC-friendly layout |
| `data-gen/pipeline-orchestrator` | Std-only, zero-dep deterministic orchestrator (`render → vary → degrade → pack`) with `--resume` |
| `converter/ingest-cleanup` | Photo → deskewed binary image with EXIF normalization + blur/glare quality gates |
| `converter/layout-staff` | Cleaned image → staff systems JSON + staff-probability map |
| `converter/symbol-detect` | Crops + staff map → glyph boxes/labels JSON (`GlyphDetector` trait + ONNX hook) |
| `converter/assembly-serialize` | Note list / `bekern` → MusicXML 3.1 (4.0 opt-in) + validators → `.mscx` / `.mscz` |
| `converter/eval-harness` | Clean-room `strict-f1`, `strict-xml`, and `notation-f1` musical evaluators |
| `converter/pipeline-orchestrator` | Std-only, zero-dep converter orchestrator (`ingest → layout → symbols → serialize`) |
| `tmp-train/mvd/` | Neural OMR trainers & evaluators: **`uni_omr.py`** (`UniOMR`), **`train_grpo_rlvr.py`** (RLVR-Next Dr. GRPO / DAPO / DensePRM / MVSC), `eval_uni_suite31.py`, `grammar.py` |

---

## European Metric Paper Size Presets (`score-render`)

`data-gen/score-render` supports European metric paper sizes via `--musescore-page-sizes` (plus arbitrary `WxH` in mm, `80..=600`):

| Preset | Dimensions (mm) | Notes |
| :--- | :---: | :--- |
| `a4` | `210 × 297` | Standard European portrait sheet music |
| `a4_land` (`a4-land`) | `297 × 210` | Landscape orchestral / manuscript layout |
| `a5` (`pocket`) | `148 × 210` | Pocket / miniature score (`spatium = 1.45 mm`) |
| `a5_land` (`excerpt`) | `210 × 148` | Landscape musical excerpt |
| `b4` | `250 × 353` | ISO B4 conductor / chamber score (`spatium = 1.55 mm`) |
| `folio` | `240 × 355` | Concert folio (`spatium = 1.55 mm`) |
| `WxH` | Custom mm | e.g., `210x148` |

---

## Quick Start

> **Windows note:** Use Git Bash (`C:\Program Files\Git\bin\bash.exe`) for `.sh` wrappers and `.\.venv\Scripts\python.exe` for PyTorch/CUDA scripts.

```bash
# 1. Run the synthetic data-gen pipeline (release build)
bash scripts/run-data-generator.sh

# 2. Run the converter pipeline (MusicXML test config)
bash scripts/run-converter.sh converter/pipeline-orchestrator/test-musicxml.toml

# 3. Evaluate UniOMR on the 45-piece (90-page) suite31_hw benchmark with FSA grammar + MTP-4
.\.venv\Scripts\python.exe tmp-train/mvd/eval_uni_suite31.py \
    --ckpt <path/to/checkpoint.pt> \
    --max-dim 1280 --max-len 3072 --use-grammar --use-mtp-spec --device cuda \
    --out D:/tmp/uni-omr-suite31-ood/eval_out.json

# 4. Run Rust unit tests across core crates
cargo test --manifest-path data-gen/score-render/Cargo.toml
cargo test --manifest-path data-gen/photo-degrade/Cargo.toml
cargo test --manifest-path converter/assembly-serialize/Cargo.toml
cargo test --manifest-path converter/eval-harness/Cargo.toml
```

---

## Key Documentation

- **[`docs/UNIOMR.md`](docs/UNIOMR.md)** — Complete `UniOMR` architecture, SFT + RLVR-Next (`train_grpo_rlvr.py`) stack, OMR-NorthStar v0.3 / `suite31_hw` benchmarks, and public datasets.
- **[`AGENTS.md`](AGENTS.md)** — Repository architecture, determinism/resume contracts, companion repo rules, and engineering conventions.
- **[`goal.md`](goal.md)** — Active session goals, accuracy gates, and standing rules.
- **[`todo.md`](todo.md)** — Master task checklist and ordered workstreams.
- **[`progress.md`](progress.md)** — Append-only log of measured on-disk experiment results.
- **[`.agents/skills/learn-from-suite31/SKILL.md`](.agents/skills/learn-from-suite31/SKILL.md)** — Post-eval forensic learning loop (parallel eyeball scouts + CPU ablations before every GPU run).
