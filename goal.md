# Session Goal — System-Level Hybrid OMR Decoder to Beat Sheetly (Active)

Earn our way from `0.00` held-out strict-F1 to **decisively beating Sheetly** on both the 31-piece head-to-head benchmark (`suite31` clean + photo) and the frozen `gate20` benchmark:
- **Beat Sheetly (Gate 5 Target):** `suite31` photo & clean mean **`Strict-F1 > 0.975`** (vs. Sheetly's `0.974` clean / `0.973` photo) and mean **`OMR-NED < 0.08`** (more than 2× lower error than Sheetly's `0.185`), with `31/31` pages transcribed (`100%` usable rate).
- **Stretch / 10× Error-Reduction Target (Gate 6):** `Strict-F1 >= 0.995` (`< 0.5%` note error rate vs. Sheetly's `2.7%`), `OMR-NED < 0.02`, median **`<= 1–2` measure-atomic fixes/page** (zero pages `> 10`), 100% valid MusicXML 3.1 + `.mscz` end-to-end, and `< 2.0 s/page` published.

---

## Gates (Strictly in Order — No Skipping Rungs)

1. **Gate 1 — Frozen Benchmark, Bug-Free Pretrained Trunk & Crop-Parity Data Lock:**
   - Frozen ≥20-page held-out gate (`data-gen/score-corpus/gate20/`, `dev-12` open / `test-8` sealed single pre-registered run; `gate_manifest.json` SHA-256 `68a0b070277bda6b2e8fd89565fa8dc3952ac1fb29e25e5403c3d78bc4ed18eb`).
   - Permanent in-tree staging of the 31-piece Sheetly benchmark (`data-gen/score-corpus/suite31/`, copied from `%TEMP%\sheetly`, `%TEMP%\omrleg`, `%TEMP%\ours`, `%TEMP%\oursph` so a temp cleanup never deletes the benchmark).
   - Tight system-crop parity (`[y1 - 2.5*space, y2 + 2.5*space]`, `[x1 - 1.5*space, x2 + 1.5*space]`) enforced identically across `build_sys_data.py` and `build_gate20_sys_dev.py`, plus 1–4 staff coverage (including non-excluded `OpenScore-StringQuartets` `sq*` with alto clef `clef-C-3`).
   - Verified `timm` ConvNeXt-Tiny pretrained weight transfer including all 18 `LayerScale` (`gamma` → `layer_scale`) vectors (`178/178` tensors loaded, `0` skipped, `0.0` forward diff vs `timm`).

2. **Gate 2 — Passable System Grounding (Phase 1A Entry Gate):**
   - Held-out `gate20/sys-dev` degraded system median **`SER < 0.48` AND `strict-F1 > 0.22`** using `MvdNet` v2.1 (live `LayerScale` pretrained init, per-cell `LayerNorm` + spatial DC centering before 2D PE, differential trunk LR `--trunk-lr-mult 0.1`, `bar`-only `3×` loss weight, content-only token dropout `0.20`, `effective_batch >= 8`).
   - Must pass the **domain-separated grounding probe** (`clean_acc - white_blank_acc >= +0.15` and `degraded_acc - white_blank_acc >= +0.10` on `body` tokens, plus `real - swap_other_strip >= +0.10`).

3. **Gate 3 — Credible System-to-Page Decoder (Phase 1B Stepping Stone):**
   - Held-out `gate20/sys-dev` degraded system median **`SER < 0.15` AND `strict-F1 > 0.50`**.
   - Stitched full-page median `proxy-fixes/page <= 50`, 100% valid MusicXML + `.mscz`, and `secs/page` published on `gate20`.

4. **Gate 4 — Beat Audiveris & Commercial Classical Baselines (Phase 2 Hybrid Rectified + `HeatNet` + Measure Anchoring):**
   - Held-out `gate20` degraded system **`strict-F1 > 0.90`** (`proxy-fixes/page <= 15`) and `suite31` photo mean **`strict-F1 > 0.88`** (beating Audiveris `0.884` clean / `0.504` photo) via:
     (a) **Canonical Multi-Staff Slot Rectification (`T2.1`)**: dewarping curved/tilted 5-line staves onto fixed horizontal pixel rows (`staff_space = 10.0 px` across 4 fixed staff slots on `H=256`, with horizontal scale `target_sp / measured_sp` so 3–4 staff widths are never crushed and vertical pixel row $y$ maps deterministically to `(staff, pitch_step)`),
     (b) **Dual-Stream `HeatNet` Keypoint Conditioning (`T2.2`)**: fusing `HeatNet`'s `0.982` Note-F1 7-channel probability heatmaps + canonical 5-line staff reference map into the `MvdNet` stem, and
     (c) **Barline-Anchored Measure Decoding & `S > 4` Staff Windowing (`T2.3`)**: enforcing exact measure duration conservation per bar and decoding `5–7` staff systems via 4-staff vertical windows.

5. **Gate 5 — Beat Sheetly on Full Notation (Phase 3 Lossless `bekern+` at Scale):**
   - **31-piece benchmark (`suite31` clean & photo) mean `strict-F1 > 0.975` AND mean `OMR-NED < 0.08`** (beating Sheetly's `0.974 / 0.973` Strict-F1 and `0.185 / 0.185` OMR-NED) AND held-out `gate20` degraded **`strict-F1 > 0.975`**:
     (a) Extending `bekern` to lossless **`bekern+` (`T3.1`)**: fixing tick-quantum duration tolerance (`<= 0.002` beats) on non-dyadic `<divisions>`, mid-system clef/key/time changes, pickup bars, grace notes, slurs, articulations, dynamics, and repeats so `bekern+` round-trips all 31 Sheetly GT pieces at **`mean strict-F1 >= 0.995` and `OMR-NED < 0.02`** (up from the `0.8765` v1 `bekern` ceiling), and
     (b) Scaling training across `mscx-5000` (`~75,000` systems across 6 engraving fonts + on-the-fly GPU augmentations).

6. **Gate 6 — 10× Lower Error Rate Than Sheetly (Phase 4 Closed-Loop Verifier & Rust Packaging):**
   - Held-out `suite31` and `gate20` **`strict-F1 >= 0.995`** (`< 0.5%` note error rate vs. Sheetly's `2.7%`), **`OMR-NED < 0.02`** (vs. Sheetly's `0.185`), median **`<= 1–2` measure-atomic fixes/page** (zero pages `> 10`), and **`< 2.0 s/page`** via **Closed-Loop `HeatNet` Visual Measure Verification (`T4.1`)** + top-2 measure lattice export (`T4.2`) + end-to-end Rust orchestrator (`T4.3`).

---

## Standing Rules for This Goal

- **Bite-Sized, Sequential Execution:** Complete one task at a time in exact order in [`todo.md`](todo.md). Every task has an exact file list, exact code changes, a single verification command, and an objective pass criterion. Never mark `[x]` until the verification command exits `0`.
- **Version Control First:** Commit each verified task (`git add <named-files> && git commit -m "Complete TX.Y: ..."`) before starting the next task or launching a long training run. Never stage or delete unrelated untracked/cache files without explicit user confirmation.
- **Never Guess Synthetic Labels with a Detector:** Training system/measure supervision must come deterministically from the engraver/renderer (`big500-symbox`, `system-breaks`, reprojection), never from classical barline heuristics.
- **No Static Unrectified 1D Column Collapse:** Do NOT replace `MvdNet.proj` with a static `Conv2d(768, d, (32, 1))` on unrectified strips (all 5 expert subagents proved this destroys multi-staff polyphonic pitch selection). Preserve 2D vertical resolution `(H/8 = 32)` on unrectified strips, or apply vertical pooling only after Canonical Multi-Staff Slot Rectification (`T2.1`).
- **Metric & Domain Hygiene:** Always report `clean` and `degraded` accuracy/gaps **separately** (never pool `clean + degraded` 50/50 when evaluating a single-domain or mixed checkpoint). Use true standardized white paper (`train.WHITE`) and `swap_other_strip` baselines for grounding probes.
- **Licenses Stay Permissive (MIT/BSD/Apache):** No AGPL/GPL dependencies in the inference or training path.

---

## Current Position (2026-11-13 — 10× Track; Spikes S1–S9 Closed, S10 Running)

- **Completed & verified:** Phase 0 (`T0.1`–`T0.3`); Phase 1 `T1.1`–`T1.6c` (`43d9e11` / `cfb367b` / `1db8175`); Phase 2 `T2.0`–`T2.3` (`1538d4e` / `db8f763` / `28aba9b` / `09a53c`); `T3.1` (`03463b1`, oracle 31/31 F1 1.0); `T3.2` dataset + 79k-pair 100k run (`71909fb`). Open with recorded MISSes: `T1.6d` (Gate 2, SER 0.633), `T2.4` (Gate 4; v24 clean 0.71 / degraded 0.30), `T3.3` (Gate 5; ckpt-100000 photo 0.352 vs 0.975, degraded sys-F1 0.515, clean 0.794, fixes 144).
- **Spike verdicts:** S1–S9 all DROPPED with evidence (decoder/loss/rerank shaping can't fix recognition errors; continuations from a converged ckpt drift). S10 (scribble/hand-ink: 4,836 variants + 4,776 sidecars, 10k-step fine-tune `D:/tmp/t32s10` vs S8base control) RUNNING. Queue: S11 gaze → S12 RNN-T → S16 real-camera pairs → S13 bundled full-corpus retrain (4×8 stride + dense aux + coordinate supervision; the Gate 5 vehicle) → S17 measure verifier → S14 trunk swap → S15 priors (late) → S18 factored tuples (parked). Full specs in [`spikes.md`](spikes.md), state in [`todo.md`](todo.md).
- **Standing result:** 9 falsification spikes agree — the 2D visual-symbolic bottleneck (8×16 stride, sparse token CE) is the ceiling, not the decoder. VLMs and diffusion rejected for staff notation (agy 10× consult, recorded in [`progress.md`](progress.md)).
- **Next Immediate Action:** S10 gate verdict (eval `D:/tmp/t32s10/ckpt-10000.pt`, bar photo F1 +0.02 over control 0.327), then S16.
