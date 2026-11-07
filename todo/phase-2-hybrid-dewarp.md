# Phase 2: Canonical Staff Dewarping + `HeatNet` Keypoint Fusion + Measure Anchoring (`T2.1` – `T2.4`)

Back to master checklist: [../todo.md](../todo.md)

**PREREQUISITE GATE:** Do NOT start any task in this file until `T1.6` has passed **Gate 2 (`strict-F1 > 0.22`) and Gate 3 (`strict-F1 > 0.50`)** in `todo/phase-1-system-decoder.md`.

---

## `[ ]` Task T2.1 — Build Canonical Staff-Line Rectifier (`tmp-train/mvd/rectify.py`)

### Objective
Eliminate perspective warp, page curl, and staff-spacing variance by dewarping each system strip so its 5-line staves sit on **exact, fixed horizontal pixel rows** (`staff_space = 12.0 px`). Once rectified, vertical pixel coordinate $y$ maps deterministically to `staff_step`.

### Files to Read First
- `converter/layout-staff/src/main.rs`
- `tmp-train/row-retrain/` (`rownet_v2.onnx`, `rownet_v3.onnx`)

### Exact Implementation (`tmp-train/mvd/rectify.py`)
1. Create `rectify_system_strip(img: Image.Image, staves_lines: list[list[float]], target_sp: float = 12.0, top_pad_sp: float = 2.5) -> Image.Image`:
   - Given a system crop image (and either its reprojected ground-truth staff lines/curves or `rownet_v3` detected staff-line $y$-positions across horizontal slices), compute a vertical piece-wise linear (or thin-plate / `torch.nn.functional.grid_sample`) warp per column $x$:
   - Map staff $s$'s 5 lines `[y_{s,0}(x) .. y_{s,4}(x)]` to canonical rows `y_canon(s, k) = top_pad + s * (4 * target_sp + inter_staff_gap) + k * target_sp`, where `target_sp = 12.0` px and `inter_staff_gap = 5.0 * target_sp = 60.0` px.
   - Resample the horizontal axis by the median scale factor `target_sp / measured_sp` so aspect ratio is preserved without horizontal distortion.
2. Create `tmp-train/mvd/test_rectify.py`:
   - Generate a synthetic 5-line staff image with a sinusoidal vertical bend of `±8 px` and a `3°` tilt, plus known notehead dots on line 1 (`E4`) and space 1 (`F4`).
   - Run `rectify_system_strip` and assert that all 5 staff lines in the output image sit within `±0.5 px` of the canonical target rows across the entire width, and the `E4` and `F4` centers sit at `y_canon(0, 4)` and `y_canon(0, 3.5)` (`±0.5 px`).

### Verification Command
```powershell
.\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_rectify.py -v
```

### Pass Criteria
- `test_rectify.py` passes with 0 errors (`max row residual <= 0.5 px`).

---

## `[ ]` Task T2.2 — Fuse `HeatNet` 7-Channel Spatial Keypoints into `MvdNet` v2 (`tmp-train/mvd/model.py`)

### Objective
Condition the `MvdNet` v2 encoder directly on `HeatNet`'s **0.982 Note-F1** spatial probability maps (`Note`, `Rest`, `Beam`, `Hook`, `Accidental`, `NoteDot`, `Clef`) alongside the 3 RGB/grayscale image channels (`in_chans = 3 + 7 = 10`).

### Files to Read First
- `converter/symbol-detect/src/onnx_heat.rs` (see exact preprocessing and 7-class channel order of `tmp-train/det-data/heatnet.onnx`)
- `tmp-train/mvd/model.py`

### Exact Changes to Make
1. Create `tmp-train/mvd/heat_features.py`:
   - Loads `tmp-train/det-data/heatnet.onnx` via `onnxruntime` (or its PyTorch checkpoint in `tmp-train/det-data/`) and computes the `[B, 7, H, W]` spatial probability tensor (`sigmoid` of logits) for a batch of system strip images, cached to `<stem>.heat.pt` (fp16) on disk if desired for fast training.
2. In `tmp-train/mvd/model.py`:
   - Add parameter `extra_chans: int = 0` to `MvdNet.__init__`.
   - When `extra_chans > 0` (e.g. `extra_chans = 7`), replace the stem `Conv2d(3, 96, kernel_size=4, stride=4)` with `Conv2d(3 + extra_chans, 96, kernel_size=4, stride=4)`.
   - Copy the pretrained RGB `[:, :3, :, :]` weights from the 3-channel stem and zero-initialize `[:, 3:, :, :]` so starting behavior at step 0 is identical to the pretrained 3-channel model!
3. Add a unit test `test_hybrid_heat_channels_forward` in `tmp-train/mvd/test_model.py` verifying that a `[2, 10, 256, 512]` input tensor passes through `MvdNet(vocab=90, anisotropic=True, pretrained=True, extra_chans=7)` and produces identical initial logits when the 7 extra channels are zero.

### Verification Command
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tmp-train/mvd -p "test_*.py" -v
```

### Pass Criteria
- All unit tests pass, including zero-init parity between `extra_chans=0` and `extra_chans=7` with zeroed heatmap channels.

---

## `[ ]` Task T2.3 — Barline-Anchored Measure Decoding (`tmp-train/mvd/measure_decode.py`)

### Objective
Prevent a single rhythmic error in one measure from shifting `onset_in_bar` for subsequent measures, and enforce exact measure-duration conservation per bar.

### Files to Read First
- `tmp-train/mvd/grammar.py`
- `tmp-train/mvd/model.py`

### Exact Implementation (`tmp-train/mvd/measure_decode.py` + `grammar.py`)
1. In `tmp-train/mvd/grammar.py`:
   - Verify that when `PrefixState(strict=True)` is active:
     - Tracks the active time signature (`time-B-T` → expected measure duration in beats/quarters) and running voice cursor within the current measure.
     - Forbids emitting `bar` or `EOS` until every active voice opened in the current measure sums to the exact measure duration (or is a pickup/incomplete bar at measure 1 / end of system).
     - Forbids note/rest durations that would overshoot the remaining duration in the current measure.
2. Create `tmp-train/mvd/measure_decode.py`:
   - Provides `decode_system_with_measure_fallback(net, img_tensor, beam=3)`:
     - Runs `net.beam_search(img_tensor, beam=beam, strict=True, max_len=512)`.
     - Checks each emitted measure via `assembly-serialize bekern-decode`. If any measure fails duration conservation or grammar closure, re-decodes that measure span with relaxed/repair beam search so valid measure boundaries are always preserved.
3. Add unit tests in `tmp-train/mvd/test_grammar.py` verifying that `PrefixState(strict=True)` masks out duration tokens that overshoot a `4/4` bar and only permits `bar` when the measure sums to `4.0` quarter beats.

### Verification Command
```powershell
.\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_grammar.py -v
```

### Pass Criteria
- `test_grammar.py` passes 100%, including strict bar-duration conservation tests.

---

## `[ ]` Task T2.4 — Train Hybrid Rectified `MvdNet` v2 & Pass Gate 4 (`strict-F1 > 0.90` on Degraded)

### Objective
Train `MvdNet` v2 with canonical staff rectification (`T2.1`), 7-channel `HeatNet` keypoint fusion (`T2.2`), and barline-anchored strict grammar decoding (`T2.3`), and pass **Gate 4 (`strict-F1 > 0.90`, `proxy-fixes/page <= 15`)** on held-out degraded systems/pages.

### Exact Steps
1. Rectify `tmp-train/mvd-sysdata` and `data-gen/score-corpus/gate20/sys-dev` strips using `rectify.py` and precompute/attach 7-channel `HeatNet` maps.
2. Fine-tune from the best `T1.6` checkpoint (`--init-from`) with `extra_chans=7` for 20,000 steps into `tmp-train/mvd-runs/sys-hybrid-v2`.
3. Run `eval_sys_gate.py` on `gate20/sys-dev` and stitched full pages, plus the 31-piece benchmark (`EVAL-ORACLE-BASELINE.md`).

### Verification Command
```powershell
.\.venv\Scripts\python.exe tmp-train/mvd/eval_sys_gate.py --ckpt tmp-train/mvd-runs/sys-hybrid-v2/ckpt-20000.pt --hybrid --rectify --out data-gen/score-corpus/gate20/probe_report_hybrid_v2.json
.\.venv\Scripts\python.exe -c "import json; r=json.load(open('data-gen/score-corpus/gate20/probe_report_hybrid_v2.json')); print(r['summary']); assert r['summary']['degraded_sys_f1_median'] > 0.90 and r['summary']['degraded_page_proxy_fixes_median'] <= 15"
```

### Pass Criteria
- Held-out `gate20` degraded system median `strict-F1 > 0.90` AND stitched full-page median `proxy-fixes/page <= 15`.
- Update `progress.md` and commit to Git.
