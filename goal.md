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

## Current Position (2026-11-08 — 5-Expert Deliberation Complete, Roadmap Updated)

- **Completed:** Phase 0 (`T0.1`–`T0.3`) and Phase 1 `T1.1`–`T1.5` are verified and committed.
- **5-Expert Deliberation Breakthroughs (2026-11-08):**
  1. **Pretrained ConvNeXt `LayerScale` Bug Found (`T1.6a`):** `_timm_to_tv_pairs()` in `tmp-train/mvd/model.py` skipped `timm`'s 18 `stages.{s}.blocks.{i}.gamma` (`[C]`) vectors instead of reshaping `.view(-1, 1, 1)` into `torchvision`'s `{2*s+1}.{i}.layer_scale` (`[C, 1, 1]`), leaving all 18 pretrained ConvNeXt residual blocks multiplied by **`1e-6` (`99.9999%` dead)** at step 0 across every run (`sys-v2` through `sys-v2f-A`)!
  2. **Missing `LayerNorm` & Global DC Strip-ID Fingerprinting Found (`T1.6a`):** `self.encoder = trunk.features` dropped `ConvNeXt`'s final `LayerNorm2d(768)`, leaving `self.proj(feats)` unnormalized with a large global DC vector (`||pr_dc|| = 9.08`) that leaked straight through cross-attention values $V$ as a 256-float strip-ID hash (explaining why `width-rolled` got `0.682` and `global_mean_pool` got `0.693` on seen strips).
  3. **Gate Probe Domain-Pooling Bug Found (`T1.6b`):** `/tmp/probe_gate_acc.py` averaged `clean` and unseen `degraded` 50/50 when scoring clean-only `sys-v2f-A`. On unpooled held-out `clean` (`gate20/sys-dev`), `sys-v2f-A` actually **improved** from step 15k to 30k across every class (`body`: `0.619 → 0.674`, gap `+0.178` vs `ones_blank` / `+0.399` vs `WHITE`; `bar`: `0.893`, gap `+0.470`; `header`: `0.747 → 0.788`, gap `+0.044`).
  4. **Eval Crop Mismatch & `0%` Quartet Coverage Found (`T1.6b`–`T1.6c`):** `build_gate20_sys_dev.py` pinned top/bottom system crops to page edges `y=0` and `y=H_page` (`h=841..1169 px` vs `540 px`), crushing aspect-locked `H=256` widths to `38` columns; and `50%` of `sys-dev` (`13/26` strips) are 4-staff String Quartets (`sq*`, `clef-C-3`), which had `0` examples in `big500`.
  5. **`bekern` Oracle Ceiling on 31-Piece Sheetly Benchmark Measured (`0.8765` → Fixed in `T3.1`):** Running `bekern → bekern2musicxml → strict-xml` on the 31 Sheetly GT files revealed `0.8765` mean Strict-F1 due to non-dyadic `<divisions>` tick rounding (`0.250446` beats failing `1e-9` tolerance on 3 pieces) and mid-stream attribute/pickup/grace gaps—all explicitly scoped in `T3.1` so the representation ceiling exceeds `0.995` before Gate 5 training.
- **Next Immediate Action:** Start **`T1.6a`** in [`todo/phase-1-system-decoder.md`](todo/phase-1-system-decoder.md).
