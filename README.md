# Sheet Music Converter

**Phone photo / scan / PDF packet / handwritten sheet music in → MuseScore 4 (`.mscz`), MusicXML 3.1 & structured `ScoreConversionResponse` JSON out.**

An optical music recognition (OMR) and score-intelligence engine built in **PyTorch**, **Rust/WASM**, and **ONNX (WebGPU / WebNN / WASM / CoreML / QNN)** on a clean permissive upstream dependency & training-corpus stack (`MIT / BSD / Apache / CC0 / PDM-1.0 / CC-BY-4.0` — zero AGPL/GPL or `CC-BY-NC` upstream inputs). Outbound repository code and UniOMR model artifacts are **Proprietary — All Rights Reserved** ([`LICENSE`](LICENSE), [`MODEL_LICENSE.txt`](MODEL_LICENSE.txt), [`NOTICE`](NOTICE)).

- **Current Production (`UniOMR-v2` `pro200m`, `198.8M`):** Live WebUI default **`iter27_s2 6k` EMA** (`NS v0.3 = 59.88`, `24/24` Negative Controls PASS, `suite31_hw` Printed `0.9428 / 0.9410`, `HW11v` `0.5792 / 0.4937`, `117.82 MB` INT4 WebGPU in [`web/models/iter27_s2_6k/`](web/models/iter27_s2_6k/)). Latest SFT checkpoint **`iter29_s2 4k` EMA** sets all-time `suite31_hw` handwriting records (**`0.6425` clean / `0.5780` photo**) and NorthStar `HWM Q = 48.72`.
- **Active Flagship Target (Spec Final v14 — Unified Two-Gear `144M` On-Device OMR & Score-Intelligence Engine):** Rebalances capacity into a single **`~141M` deployed** (`v3_rebalanced_140m`) Two-Gear native-acuity model targeting **`<= 90 MB`** opset-19 W4A16 WebGPU (`<= 72.0 MiB` Safari single-buffer cap) and **`<= 155 MB`** opset-17 static INT8 NPU/CoreML/QNN (`T=4`, `kv_buf_len=4224`, deduplicated `.bin` weights), featuring:
  - **Gear 1 + Gear 2 Native-Acuity Buckets:** `14.5–16 px/sp` across sparse 1–6 staff sheets (`B1 1408×1024`, `B2 1664×1152`, `B3 1152×1664`) and dense 8–30 staff orchestral/choral pages (`Thumb 512×512 + B4p 896×2496 / B4l 704×3072`) with Mode-A vertical `<staff>` zipper and Mode-B `<sys>` stitching.
  - **11-Class `ProseLayoutHead` OCR-Need Flagging:** Emits normalized bounding boxes, `orientation_deg ∈ {0, 90, 270}`, semantic roles (`title`, `subtitle`, `composer`, `lyricist_arranger`, `part_label`, `section_header`, `tempo_prose`, `verbal_directive_comment`, `copyright_footer`, `lyric_block`, `page_number`), musical anchors, and staff-cleaned crop helpers (`ocr_regions[]`) while leaving external multilingual OCR downstream.
  - **Auto Multi-Part PDF Packet Splitting (`splitAndStitchPacketPages`):** Splits multi-part band/orchestra folders and `tacet_sheet` pages into separate `ScoreConversionDocument[]` outputs with `<prev_state>` cross-page header carryover.
  - **Literal Errata Preservation + Diagnostics:** Preserves genuine printed/copyist rhythmic errata verbatim inside isolated numbered measures (`actual_beats`) without shifting downstream bar numbers or injecting rests into sibling staves, flagging `"printed_meter_mismatch"` in `flagged_measures[]`.
- **Accuracy Goals:** `OMR-NorthStar v0.3 NS >= 80`, `24/24` Negative Controls (`0.0% NMHR`), `suite31_hw` `HW11v >= 0.85` (clean & photo) and Printed `>= 0.96`, `Prose/OCR Region Detection Recall >= 0.96`, and `CFR_max <= 5%`.

---

## Measured Scoreboard (`OMR-NorthStar v0.3` & `suite31_hw`)

Apples-to-apples **OMR-NorthStar v0.3** (`261` pages, `24/24` negative controls, `--no-strict-validate` on dev-v1 via [`omr-northstar`](https://github.com/gregoreesmaa/omr-northstar)) and **`suite31_hw`** Strict Musical Note F1 (`90` pages: 31 printed + 14 real historical HW, clean & photo, via `data-gen/score-corpus/suite31/suite31_hw_manifest.json`):

| Checkpoint / System | Role / Recipe | NorthStar v0.3 `NS` | `M_geom` / `Tier-W` | `HWM` (`CFR`) | `NC` Pass (`NMHR`) | `suite31_hw` Printed (`C/P`) | `suite31_hw` `HW11v` (`C/P`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iter27_s2 step_006000_ema.pt`** | **Live WebUI Default & `#1` v0.3 Champ** (Pure SFT + WSD) | **`59.88`** | **`71.19`** / `65.26` | `46.46` (**`15.0%`**) | **`24/24` (`0.0%`)** | `0.9428` / `0.9410` | `0.5792` / `0.4937` |
| **`iter29_s2 step_004000_ema.pt`** | **ATH `suite31_hw` HW & `HWM Q`** *(pre-`f40ffea` / `Resume-1`)* | `57.32` | `71.10` / — | **`48.72`** (`25.0%`) | **`24/24` (`0.0%`)** | `0.9413` / `0.9398` | **`0.6425` / `0.5780`** |
| **`EXP-L5c step_000400.pt`** | Previous `#1` RLVR Champ (`v23` Dr. GRPO on `iter26b 4k`) | `58.29` | `70.27` / `64.93` | `43.26` (**`15.0%`**) | **`24/24` (`0.0%`)** | `0.9431` / **`0.9422`** | `0.5233` / `0.4699` |
| **`EXP-L6b step_000400_ema.pt`** | `RLVR-Next` Pure-HW on `iter26b 4k` (`200_ema` `HW11v` `0.5581/0.5015`) | `57.75` | `70.81` / **`65.74`** | `44.23` (`20.0%`) | **`24/24` (`0.0%`)** | **`0.9436` / `0.9422`** | `0.5451` / `0.4933` |
| **`iter26b_s2 step_006000_ema.pt`** | Prior Pure-SFT Champ (`delta_hwm_photo = +1.14`) | `55.17` | `69.70` / `65.42` | `43.13` (`25.0%`) | **`24/24` (`0.0%`)** | `0.9431` / `0.9412` | `0.5459` / `0.4362` |
| **`EXP-L5b step_000200.pt`** | Earlier `24/24`-NC RLVR Champ (`v23` Dr. GRPO on `iter25_s2 6k`) | `55.06` | `69.91` / `65.10` | `41.99` (`25.0%`) | **`24/24` (`0.0%`)** | — | `0.5252` / `0.4658` |
| **`EXP-L3 step_000400.pt`** | Legacy `iter23_s2` RLVR WebUI Baseline | `55.77` | — / `57.71` | `42.27` (**`15.0%`**) | `22/24` *(NC-FAIL)* | **`0.9739` / `0.9477`** | `0.5212` / `0.4368` |

> **Note on `iter29_s2 4k`:** `NS = 57.32` was measured *before* `f40ffea` (`allow_percussion_tab=True` in inference grammar, which caused `percussion-02/03` & `jazz-slash-02` drops) and the `mscz-rs@ac51588` / `Resume-1` serialization fixes; re-evaluation is the first gate of Phase 1.

### External Competitor Baselines (Reference Packs)

On the frozen **OMR-NorthStar v0.1 public 125-page pack** (zero-shot out-of-the-box defaults; note v0.1 pilot `NS` is not directly comparable to v0.3 dev staging above):

| System | Version / License | NorthStar v0.1 `NS` | Clean Digital (`CDR`) | Archival Scans (`ALS`) | Phone Photos (`RWP`) | Handwritten (`HWM`) | `NC` Gate (`NMHR`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`homr`** | `0.7.1` *(AGPL-3.0)* | `14.67` | `60.76` | `35.65` | `69.21` | `8.56` (`92.9%` CFR) | `4/4` (`0.0%`) |
| **`Clarity-OMR`** | `GPL-3.0 / CC-BY-SA-4.0` | `8.73` | `49.26` | `19.50` | `38.19` | `5.70` (`100%` CFR) | `4/4` (`0.0%`) |
| **`Audiveris`** | `5.11.0` *(AGPL-3.0)* | `2.81` | `72.07` | `2.15` | `33.60` | `0.55` (`100%` CFR) | `4/4` (`0.0%`) |
| **`Qwen2.5-VL-7B-Instruct`** | `7B` *(Apache-2.0)* | `1.57` | `13.22` | `1.73` | `1.56` | `5.01` (`100%` CFR) | `4/4` (`0.0%`) |
| **`SMT++`** | `smt-fp-grandstaff` *(MIT)* | `1.26` | `11.73` | `4.02` | `5.32` | `0.43` (`100%` CFR) | `4/4` (`0.0%`) |
| **`oemer`** | `0.1.8` *(MIT)* | `0.79` | `10.68` | `1.26` | `1.96` | `0.52` (`100%` CFR) | `4/4` (`0.0%`) |

*(Vendor-reported printed-only `suite31` clean/photo Strict F1 references: `Sheetly` `0.974 / 0.973`, `Audiveris` `0.884 / 0.504`.)*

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

Four standalone companion engine repositories pair with the active training, browser runtime, data-gen, and Rust serialization/evaluation crates in this repo:

### Companion Repos

| Repository | Pinned Commit | Language | Role |
| :--- | :---: | :---: | :--- |
| **[`mscz-rs`](https://github.com/gregoreesmaa/mscz-rs)** | `ac51588` | Rust | MusicXML 3.1/4.0 ↔ MuseScore 4 (`.mscx` / `.mscz`) serializer, validator, and `bekern-full` compiler + WASM build |
| **[`hw-score-sim`](https://github.com/gregoreesmaa/hw-score-sim)** | `a66d471` | Python | Multi-style vector-stroke handwritten sheet-music simulator (polyphony, 24 staves, TAB/percussion, UTF-8, `bekern-full`) |
| **[`doc-photo-degrade`](https://github.com/gregoreesmaa/doc-photo-degrade)** | `d49019e` | Rust | Deterministic CPU/WGPU phone-photo degradation engine (`--profile-mix variance_v4`, optics, paper aging, bend, perspective) |
| **[`omr-northstar`](https://github.com/gregoreesmaa/omr-northstar)** | `02a944c` | Python | Multi-tier OMR-NorthStar v0.3 benchmark suite (`CDR`, `RWP`, `ALS`, `HWM`, `24/24` negative controls, `wFPP`, `NTSR`) |

### Active In-Repo Modules & Crates

| Path | What It Does |
| :--- | :--- |
| `tmp-train/mvd/` | Neural OMR stack: `uni_omr_v2.py` (`UniOMR-v2` `pro200m` & `v3_rebalanced_140m`), `uni_omr.py` (dataset/compat), `bekern_full.py` (`747`/`750` + `259`-byte vocab & FSA), `bekern_canon.py`, `grammar.py`, `bar_kv_rewind.py`, `staff_space_norm.py`, `train_uni_v2.py`, `train_grpo_rlvr.py`, `export_uni_v2_onnx.py`, `eval_uni_suite31.py`, `eval_uni_northstar_infer.py`, `eval_northstar_runner.py`, `audit_hw_variance.py` |
| `web/` | Offline-capable browser testbench (`app.js`, `worker.js`, `v2_runtime.js`, `model_store.js`, `decode_guards.js`, `confidence_overlay.js`, `score_combiner.js`, `serve_lan.py`, `wasm/mscz_wasm.wasm`, `models/iter27_s2_6k/`, transitioning to vendored `./vendor/{ort,pdfjs}` + `web/sw.js`) |
| `data-gen/score-render` | MusicXML/MEI/ABC/MSCX/MSCZ → clean PNG + ground-truth JSON (MuseScore batch / Verovio / LilyPond / stub; multi-font + European metric paper presets) |
| `data-gen/photo-degrade` | Thin Rust facade backed by `doc-photo-degrade` (`--format png\|jpeg`, CPU + WGPU `--gpu` backend, geometry-preserving) |
| `data-gen/dataset-pack` | Image↔notation pair validation by stem, deterministic train/val/test split, SHA-256 manifest |
| `data-gen/score-corpus` | Reference corpus (`OpenScore` Lieder renders, `suite31/`, `suite31_hw_manifest.json`, `gate20/`) |
| `converter/assembly-serialize` | `bekern` / note-list → MusicXML 3.1 (4.0 opt-in) + validators → `.mscx` / `.mscz` (backed by `mscz-rs`) |
| `converter/eval-harness` | Clean-room `strict-f1`, `strict-xml`, and `notation-f1` musical evaluators |

> **Retired Track-1 Classical Scaffolding:** `data-gen/hand-ink`, `data-gen/symbox-extract`, `data-gen/pipeline-orchestrator`, `converter/ingest-cleanup`, `converter/layout-staff`, `converter/symbol-detect`, and `converter/pipeline-orchestrator` remain in-tree only as legacy Track-1 deterministic/classical reference crates and are not part of the active `UniOMR` neural training or browser/NPU deployment path.

---

## Quick Start & Evaluation Commands

> **Windows note:** Use `.\.venv\Scripts\python.exe` for PyTorch/CUDA scripts (pass `--no-cudnn` on multi-scale full-page runs on Windows cuDNN 9.10) and Git Bash (`C:\Program Files\Git\bin\bash.exe`) for `.sh` wrappers.

```bash
# 1. Evaluate UniOMR on the 45-piece (90-page) suite31_hw benchmark (FSA grammar + MTP-4)
.\.venv\Scripts\python.exe tmp-train/mvd/eval_uni_suite31.py \
    --ckpt <path/to/checkpoint.pt> \
    --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json \
    --max-dim 1408 --max-len 4096 --use-grammar --use-mtp-spec --no-cudnn --device cuda \
    --out D:/tmp/uni-omr-suite31-ood/eval_out.json

# 2. Infer OMR-NorthStar v0.3 pages to MusicXML (via Rust assembly-serialize) and score with omr-northstar
.\.venv\Scripts\python.exe tmp-train/mvd/eval_uni_northstar_infer.py \
    --ckpt <path/to/checkpoint.pt> \
    --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json \
    --pred-dir D:/tmp/northstar-eval-runs-v0.3/<run_tag>/musicxml \
    --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --no-cudnn --device cuda

.\.venv\Scripts\python.exe tmp-train/mvd/eval_northstar_runner.py \
    --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json \
    --pred-dir D:/tmp/northstar-eval-runs-v0.3/<run_tag>/musicxml \
    --system-name <run_tag> --no-strict-validate \
    --out D:/tmp/northstar-eval-runs-v0.3/<run_tag>/report.json

# Or score any MusicXML directory directly via omr-northstar in PowerShell
# (optional: `pip install -e C:\Users\grego\projects\omr-northstar` to put `omr-northstar` on PATH):
$env:PYTHONPATH="C:\Users\grego\projects\omr-northstar"; .\.venv\Scripts\python.exe -m omr_northstar eval-dir \
    --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json \
    --pred-dir D:/tmp/northstar-eval-runs-v0.3/<run_tag>/musicxml \
    --out D:/tmp/northstar-eval-runs-v0.3/<run_tag>/report.json

# 3. Run Rust & Python unit tests
cargo test --manifest-path converter/assembly-serialize/Cargo.toml
cargo test --manifest-path converter/eval-harness/Cargo.toml
cargo test --manifest-path data-gen/score-render/Cargo.toml
cargo test --manifest-path data-gen/photo-degrade/Cargo.toml
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/
```

---

## Key Documentation

- **[`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md)** — Converged Final v14 specification for the Unified Two-Gear `144M` On-Device OMR & Score-Intelligence Engine (Phases 1–4, Safari/NPU contracts, 11-class OCR flagging, packet splitting, errata isolation).
- **[`docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md)** — Task-by-task implementation plan for Phases 1–4.
- **[`docs/UNIOMR.md`](docs/UNIOMR.md)** — Production `UniOMR-v2` (`198.8M`) and flagship `UniOMR-144M` Two-Gear architecture reference, ONNX/NPU quantization, and Windows/RTX 4080S training/eval guide.
- **[`docs/BEKERN_FULL_SPEC.md`](docs/BEKERN_FULL_SPEC.md)** — `bekern-full` 4-layer token specification (`747`/`750` music + `259` inline UTF-8 `ModeGate`, `<prev_state>`/`<partial_bar>`, literal errata isolation).
- **[`VARIANCE.md`](VARIANCE.md)** — Mandatory 10D Variance Hypercube (`v5`) training-data standard, commercial allowlist, and 2026-12-13 handoff alignment addendum.
- **[`RISKS.md`](RISKS.md)** — Legal, provenance, licensing, privacy, and product risk register.
- **[`goal.md`](goal.md)** · **[`todo.md`](todo.md)** · **[`progress.md`](progress.md)** · **[`AGENTS.md`](AGENTS.md)** — Active session gates, ordered workstreams, verified on-disk ledger, and engineering conventions.

---

## License & AI-Training Opt-Out

- **Source Code:** [Proprietary — All Rights Reserved](LICENSE) ([`NOTICE`](NOTICE)). No license is granted for commercial or non-commercial copying, execution, hosting, modification, redistribution, or AI/ML training without prior written permission from **Gregor Eesmaa** (subject only to minimum GitHub Terms of Service viewing/forking if publicly hosted on GitHub).
- **Model Weights (`UniOMR`):** [Proprietary — All Rights Reserved](MODEL_LICENSE.txt) — zero off-site copying, downloading, extraction, redistribution, re-hosting, fine-tuning, or distillation (commercial or non-commercial). Narrow revocable human interactive browser execution is permitted strictly on [`https://bigband.eesmaa.eu/omr/`](https://bigband.eesmaa.eu/omr/).
- **Converted Outputs (`.mscz` / MusicXML):** **100% unrestricted for musical & commercial sheet-music use** — own, edit, publish, and sell commercially with zero attribution required, subject only to third-party rights in input sheet music and the contractual AI/ML training, benchmarking, dataset-harvesting, and model-distillation prohibition in [`MODEL_LICENSE.txt`](MODEL_LICENSE.txt) §§2 & 5.
- **TDM & AI-Training Opt-Out:** Text/data mining, scraping, distillation, and AI/ML training rights are expressly reserved and opted out (subject to mandatory scientific-research exceptions; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`MODEL_LICENSE.txt`](MODEL_LICENSE.txt)). Licensing inquiries: [`https://bigband.eesmaa.eu`](https://bigband.eesmaa.eu).
