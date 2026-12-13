# Practical On-Device Universal OMR & Score-Intelligence Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended, fanning out non-overlapping tasks across Model="flash" subagents) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a unified `~141M`-deployed-param (`144M` pre-strip) Two-Gear `UniOMR` engine, 11-class OCR-need flagger, automatic multi-part PDF packet splitter, literal printed-errata `.mscz`/MusicXML compiler, and `<= 90 MB` WebGPU INT4 / `<= 155 MB` static INT8 NPU edge bundles reaching `OMR-NorthStar v0.3 NS >= 80`, `24/24` NC (`0.0% NMHR`), `suite31_hw` Printed `>= 0.96` / `HW11v >= 0.85`, `Prose/OCR Recall >= 0.96`, and `Split F1 >= 0.98` with `0.00` December 2026 Colab CU spend.

**Architecture:** Phase 1–2 unblocks `iter29_s2` (`198.8M`, `1006` tokens) by fixing `mscz-rs`/eval-harness/JS grammar parity, intra-batch `MTP-4` `bar_kv_rewind`, Safari-safe `opset=19` W4A16 WebGPU + `opset=17` `TopK`/`Loop`-free `FLOAT16`-internal static NPU export, detached `<0.4M` 11-class `ProseLayoutHead`, `ocr_regions[]`, and `splitAndStitchPacketPages`. Phase 3–4 upgrades `bekern_canon` + gutter-partitioned Two-Mode band stitching, runs zero-CU `VARIANCE.md v5` Kaggle/CPU data waves, updates `v3_rebalanced_140m` (`750+259=1009` vocab, `stage_expand=(1.0, 1.25, 2.0, 2.0)`, `max_mem_tokens=4096`), and warm-starts from `iter29_s2` via structured-neuron + Orthogonal Procrustes projection into a Two-Gear SFT+KD run on Local RTX 4080 SUPER.

**Tech Stack:** Rust (`mscz-rs`, `assembly-serialize`, `eval-harness`, `wasm32-unknown-unknown`), Python 3.12 / PyTorch 2.14.1 CUDA 12.6 (`tmp-train/mvd/`), ONNX (`opset=19` W4A16 WebGPU, `opset=17` INT8 static NPU/CoreML/QNN, `ir_version=9`), Browser JS/WASM (`onnxruntime-web`, `pdf.js`, OPFS, Service Worker).

**Spec:** `docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`

---

## Global Constraints

- **Licenses & Provenance:** Strictly permissive (`MIT`, `BSD`, `Apache-2.0`); training corpora strictly commercial allowlist (`CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`) per `VARIANCE.md v5`. Zero AGPL/GPL or `CC-BY-NC` in weights or runtime.
- **Bundle Size Budgets:** Unified `144M` (`~141M` deployed params after `strip_aux_heads(strip_bd3=True)` strips `2.43M` `bd3_repair_head`): **`<= 90 MB` WebGPU INT4** (`~84.5 MB` opset-19 W4A16 OMR + `1.2 MB` `mscz_wasm.wasm`) and **`<= 155 MB` static INT8 NPU** (opset-17 via deduplicated `stem_weights.bin` + `enc_weights.bin` across `<300 KB` bucket `.onnx` skeletons). Phase 1–2 `198.8M` bridge: `~119.5 MB` WebGPU INT4 / `~202 MB` desktop INT8 NPU.
- **iOS Safari & Worker RAM Budgets:** Single WebGPU buffer **`<= 72.0 MiB`** (`stage_expand=(1.0, 1.25, 2.0, 2.0)` = `68.25 MiB` peak conv on `896×2496` `B4p`; split even/odd `_patch_merger_4d_onnx` = `51.19 MiB` FP32 RMSNorm; 4D `p2_subpatch_pack` = `12.80 MiB` FP16; `max_mem_tokens=4096` + `Q_pad=4352` unrolled `chunk_q=256` SDPA = `48.10 MiB`; decoder `T_chunk <= 128` = `48.00 MiB`). Peak worker RAM **`<= 260 MB` WebGPU / `<= 280 MB` NPU INT8** (deduplicated `60–64.5 MiB` `FLOAT16` YOCO KV IOs; OPFS `resp.body.getReader()` chunk-streaming with `0 MB` `ArrayBuffer` cold-miss spike + `fh.getFile()` `Blob` zero-copy `externalData`; `1`-active-encoder LRU cap; low-RAM host `Uint16Array` `Thumb_KV`/`Band_m_KV` copy strictly before `encoderSession.release()` and mobile INT8 inactive-band `cross_kv` buffering when `M >= 3`).
- **ONNX & Graph Contract:** `ir_version=9`, rank `<= 4` tensors only (zero 5D tensors anywhere), `dynamic_axes=None` on NPU, zero `MatMulNBits` on NPU, `shader-f16` + `isSymmetricInt4` gating when `quant_format == 'fp16_int4'`, **zero NPU `TopK` or `Loop` ops**, all NPU integer inputs and internal index tensors narrowed to **`INT32`** (`"int_dtype": "int32"`, `"kv_dtype": "float16"`).
- **Explicit OCR Boundary:** External multilingual prose OCR models/dictionaries are out of scope. `UniOMR` flags 100% of OCR needs via 11-class + `orientation_deg` `ProseLayoutHead` `ocr_regions[]` and staff-safe `extractCleanOcrCrop` (retaining `+0.25 MB` inline UTF-8 draft for standalone `.mscz` exports).
- **Literal Errata Preservation:** Genuine printed rhythmic errata preserved verbatim inside isolated numbered measures of exact `actual_beats` duration (no downstream bar shift, no clamping, no visible rests injected into sibling staves) and flagged as `"printed_meter_mismatch"` in `flagged_measures[]`, MusicXML `<other-direction print-object="no">printed_meter_mismatch</other-direction>`, and WebUI overlay.
- **Compute Calendar Rule:** **`0.00` Colab CU spend in December 2026** (preserve all `301.79 CU` until Jan 2027+). All December work uses Local RTX 4080 SUPER (`16 GB` WDDM, `--no-cudnn` + CUTLASS SDPA + `--grad-checkpoint`, `VRAM <= 13.8 GB` [`7.36–8.65 GiB`]) + free Kaggle (`30h/wk` `2×T4` FP16 + 30 CPU shards).
- **Shell & Git Discipline:** Windows PowerShell uses `;` (never `&&`/`||`), `.\.venv\Scripts\python.exe -u`, `C:\Program Files\Git\bin\bash.exe` for bash, and explicit file staging with attribution `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>` (never `git add -A`).

## Review Focus

1. **Underfilled printed rhythmic erratum (`3.5` beats in `4/4`) on Staff 0 paired with `bar-rest` on Staff 1 (`<schema:full>`), plus downstream strict onset scoring:** Must isolate `actual_beats = 3.5`, resize sibling `bar-rest` without masking the erratum, emit `0` `.mscz` `[2009]` / `xml-measure-sum` errors, flag `"printed_meter_mismatch"`, and avoid downstream bar onset phase shift (`Bar 2..N` onsets exact in `eval-harness`). *Pinned in Task 1 Step 1 & Task 2 Step 1.*
2. **Multi-movement single-instrument part book containing an internal `TACET` movement (`part_label` omitted or matching `active_doc.part_label`) and a `Movement II` heading inside a multi-part scanned band packet PDF:** Must attach internal `TACET` to `active_doc.interior_prose_pages` and keep `Movement II` unified inside `active_doc` while splitting subsequent changed `part_label`s / standalone `tacet_sheet`s (`active_doc = null`) and flushing trailing non-music pages to `back_matter_pages`. *Pinned in Task 5 Step 1.*
3. **Dense 24-staff cutaway orchestral score where Staff 0 starts Bar 1 with `bar-rest` while a lower Mode-A band carries a system-opening beat-0 `<tempo>`/`<reh>`:** Must preserve reduced-staff/expanded cutaway headers without mutating `active_clefs`, isolate `bar-rest` vs errata, emit `(sys_start_measure, 0.0)` `<tempo>`/`<reh>` in a standalone unanchored `<tempo> text </text_span>` block, and keep `decode.rs:2656` (`anchor == Some(0) && st_idx > 0`) from pulling legitimate Bar-2 Staff-0 `@0` marks back to Bar 1. *Pinned in Task 1 Step 1 & Task 6 Step 1.*
4. **`128 MiB` iOS Safari cold-miss OPFS load + `896×2496` `B4p` Gear-2 WebGPU inference:** Must stream weights via `resp.body.getReader()` with `0 MB` `ArrayBuffer` spike, compute `computeSafeWebGpuMaxDim` with `max_mem_tokens=4096` and `stage_expand=(1.0, 1.25, 2.0, 2.0)` (`68.25 MiB <= 72.0 MiB`), block `'fp16_int4'` fallback to `wasm` if `shader-f16` is absent, and copy `Thumb_KV`/`Band_m_KV` as `Uint16Array` before `encoderSession.release()`. *Pinned in Task 3 Step 1.*
5. **Static `T=4` `kv_buf_len=4224` NPU decode hitting a multi-byte UTF-8 `<sys_lyr>` span near ring tail `step_pos = 4218`:** Must reject `<open_tok>` entry when `op + 2 > 4220` or cap emission cleanly at a valid UTF-8 character boundary before `step_pos = 4220`, rewind `step_pos = op + 1`, clear `pendingDrafts` across rewinds/KV-restore prefill, and preserve `INT32` index narrowing without OOB `ScatterElements`/`Gather`. *Pinned in Task 3 Step 1.*

---

## Parallel Execution DAG & File Structure

```mermaid
flowchart LR
  T1["Task 1: mscz-rs + strict.rs<br/>(C:/Users/grego/projects/mscz-rs + converter/eval-harness)"] --> T2["Task 2: Grammar, <prev_state>, Rewind + iter29_s2 Eval<br/>(grammar.py, data.py, bar_kv_rewind, worker.js)"]
  T2 --> T3["Task 3: W4A16 WebGPU + Static NPU Export & Offline Web<br/>(export_uni_v2_onnx.py, v2_runtime.js, model_store.js, sw.js)"]
  T3 --> T10
  T4["Task 4: 11-Class ProseLayoutHead + ONNX<br/>(prose_layout_head.py, prose_layout_gt.py)"] --> T5["Task 5: ocr_regions[] + splitAndStitchPacketPages<br/>(ocr_regions.*, packet_splitter.*)"]
  T4 --> T8
  T1 --> T6["Task 6: @i-Safe bekern_canon + Two-Mode Band Stitcher<br/>(bekern_canon.py, band_tiler.py, web/band_tiler.js)"]
  T2 --> T5
  T2 --> T6
  T7["Task 7: VARIANCE.md v5 Aug + soft_mplm + Kaggle/CPU Waves<br/>(uni_omr.py, soft_mplm_weights.py, Kaggle 2xT4)"] --> T10
  T8["Task 8: UniOMR-144M Config, 1009 Vocab & Batched Router<br/>(uni_omr_v2.py, bekern_full.py, iter_recipe.py)"] --> T9["Task 9: Structured-Neuron + Procrustes Warm-Start & Gate 0c<br/>(project_iter29_to_v3_140m.py, pretrain_ijepa_rism_v2.py)"]
  T5 --> T10["Task 10: 4080S Perf Gate, Two-Gear 144M SFT+KD, Evals & Ship"]
  T6 --> T10
  T9 --> T10
```

**Day-1 Parallel Fan-Out & Collision-Free Ownership:** On Day 1, fan out strictly file-disjoint workstreams (`Task 1` `mscz-rs` + `strict.rs`; `Task 3` `export_uni_v2_onnx.py` + `web/{v2_runtime,model_store,sw,app,index,serve_lan}`; `Task 4` standalone `prose_layout_head.py` + `prose_layout_gt.py`; `Task 6` standalone `bekern_canon.py` + `band_tiler.{py,js}`; `Task 7` `soft_mplm_weights.py` + Kaggle `2×T4` harvests; `Task 8` `bekern_full.py` + `uni_omr_v2.py` + `iter_recipe.py`), and serialize integration edits on shared wiring files (`web/worker.js`, `uni_omr_v2.py`, `train_uni_v2.py`, `export_uni_v2_onnx.py`, `uni_omr.py`) along the DAG edges—or run subagents in `Workspace="share"` checkouts merged sequentially on the main thread.

- **Rust / WASM (`C:\Users\grego\projects\mscz-rs` + `converter/`):** `src/{wasm.rs, decode.rs, lib.rs, bekern.rs, musicxml_import.rs}`, `converter/eval-harness/src/strict.rs`, rebuilt `web/wasm/mscz_wasm.wasm` & `converter/assembly-serialize/target/release/assembly-serialize.exe`.
- **Python Grammar / Inference / Stitch (`tmp-train/mvd/`):** `grammar.py`, `bekern_full.py`, `data.py`, `bar_kv_rewind.py`, `decode_flags.py`, `bekern_canon.py`, `band_tiler.py`, `prose_layout_head.py`, `prose_layout_gt.py`, `ocr_regions.py`, `packet_splitter.py`.
- **Python Model / Export / Data / Training (`tmp-train/mvd/`):** `export_uni_v2_onnx.py` (retiring `export_text_decoder_onnx.py`), `uni_omr.py`, `soft_mplm_weights.py`, `uni_omr_v2.py`, `train_uni_v2.py`, `iter_recipe.py`, `project_iter29_to_v3_140m.py`, `pretrain_ijepa_rism_v2.py`, `test_exp_v3_01_rebalanced.py`.
- **Web Runtime & UI (`web/`):** `worker.js`, `v2_runtime.js`, `score_combiner.js`, `decode_guards.js`, `bar_kv_rewind.js`, `confidence_overlay.js`, `ocr_regions.js`, `packet_splitter.js`, `band_tiler.js`, `model_store.js`, `sw.js`, `app.js`, `index.html`, `serve_lan.py`, `vendor/{ort,pdfjs}/`.

---

### Task 1: Measure-Window Eval Harness & `mscz-rs` Compiler Parity (Resume-1, Cutaway, Errata Isolation, Multirest & Cross-Page `@i`)

**Files:**
- Modify: `converter/eval-harness/src/strict.rs:52-70`
- Modify: `C:\Users\grego\projects\mscz-rs\src\wasm.rs:100,215-218,301-365`
- Modify: `C:\Users\grego\projects\mscz-rs\src\bekern.rs`
- Modify: `C:\Users\grego\projects\mscz-rs\src\decode.rs:2046-2263,2656,2858-2965,3556,3801,4040-4085,4217,5048`
- Modify: `C:\Users\grego\projects\mscz-rs\src\lib.rs:533,988,1639-1672,2249,3245,4376-4475,4891,5811-5911,6102`
- Modify: `C:\Users\grego\projects\mscz-rs\src\musicxml_import.rs:108,342-485,4635-4675`
- Test: `C:\Users\grego\projects\mscz-rs\tests\bekern_full.rs`, `C:\Users\grego\projects\mscz-rs\tests\edge_cases.rs`, `converter/eval-harness/src/strict.rs`
- Artifact Rebuild: `web/wasm/mscz_wasm.wasm`, `converter/assembly-serialize/target/release/assembly-serialize.exe`

**Interfaces:**
- Produces: `Score::measure_windows(&self) -> Vec<(i64, i64)>`; `stitch_uni_bekern(raw: &str) -> String`; `stitch_pages_bekern(...) -> String`; `validate_musicxml(xml: &str) -> Vec<Issue>` (`has_errors`); `eval_harness::strict::flatten`.

- [ ] **Step 1: Write failing Rust tests in `mscz-rs` and `eval-harness` (Review Focus #1 & #3)**

Add to `C:\Users\grego\projects\mscz-rs\tests\edge_cases.rs` and `converter/eval-harness/src/strict.rs`:
```rust
#[test]
fn errata_underfill_with_sibling_bar_rest_isolates_measure_and_no_shift() {
    let bekern = "<schema:full> clef-G-2 time-4-4 <staff> clef-F-4 time-4-4 note-C4-half. note-D4-8th <staff> bar-rest bar note-C4-whole <staff> bar-rest bar";
    let input = mscz::decode::decode_bekern(bekern).unwrap();
    let (score, _) = mscz::parse_score(&input).unwrap();
    let wins = score.measure_windows();
    assert!(((wins[0].1 - wins[0].0) as f64 / score.divisions as f64 - 3.5).abs() < 1e-6);
    assert!(((wins[1].1 - wins[1].0) as f64 / score.divisions as f64 - 4.0).abs() < 1e-6);
    let mut xml_losses = mscz::LossTable::default();
    let xml = mscz::to_musicxml(&score, &mut xml_losses);
    assert!(xml.contains("printed_meter_mismatch"));
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&xml)));
    let mut mscx_losses = mscz::LossTable::default();
    assert!(!mscz::to_mscx(&score, &mut mscx_losses).contains("<Measure len=\"0/1\">"));
}

#[test]
fn cutaway_reduced_and_expanded_staves_and_tempo_at_bar2_staff0() {
    let p1 = "<schema:full> <score_meta> title Foo </score_meta> <part> <part_name> Fl </text_span> <staff-def> clef-G-2 time-4-4 <part> <part_name> Vc </text_span> <staff-def> clef-F-4 time-4-4 bar-rest <staff> note-C3-whole bar note-G4-whole <staff> note-C3-whole bar <tempo> Allegretto </text_span> @0";
    let p2 = "<schema:full> <score_meta> title Foo </score_meta> <part> <part_name> Fl </text_span> <staff-def> clef-G-2 note-A4-whole bar";
    let stitched = mscz::wasm::stitch_uni_bekern(&format!("{p1} <sys> {p2}"));
    assert!(stitched.starts_with("<schema:full> <score_meta>"));
    assert!(stitched.contains("<sys>"));
    let input = mscz::decode::decode_bekern(&stitched).unwrap();
    let (score, _) = mscz::parse_score(&input).unwrap();
    assert_eq!(score.measure_count(), 3);
    let mut losses = mscz::LossTable::default();
    assert!(mscz::to_musicxml(&score, &mut losses).contains("Allegretto")); // Bar-2 Staff-0 @0 must stay at Bar 2
}

#[test]
fn resume1_overflow_folding_and_multirest_17_tuplet_eof_flush() {
    let overflow = "<schema:full> clef-G-2 time-4-4 note-C4-whole bar note-D4-whole <staff> note-E4-whole bar";
    assert_eq!(mscz::decode::decode_bekern(overflow).unwrap().parts.len(), 1);
    let multirest = "<schema:full> clef-G-2 time-4-4 <multirest> multirest-4 bar note-C4-whole bar";
    let mr_in = mscz::decode::decode_bekern(multirest).unwrap();
    let (mr_score, _) = mscz::parse_score(&mr_in).unwrap();
    assert_eq!(mr_score.measure_count(), 5);
    let tup17 = "<schema:full> clef-G-2 time-4-4 tup-open 17 : 16 ".to_owned() + &"note-C4-16th ".repeat(17) + "tup-close";
    let t_in = mscz::decode::decode_bekern(&tup17).unwrap();
    let (s17, _) = mscz::parse_score(&t_in).unwrap();
    assert_eq!(s17.measure_count(), 1);
    assert!(s17.divisions <= 8_168_160);
}
```
In `converter/eval-harness/src/strict.rs`, assert that a MusicXML score whose Bar 1 has `actual_beats = 3.5` in `4/4` puts Bar 2's downbeat at `onset_bar == 0.0` (not `3.5 % 4.0 = 3.5`).

- [ ] **Step 2: Run Rust tests to verify they fail**

Run: `cargo test --manifest-path C:\Users\grego\projects\mscz-rs\Cargo.toml --test edge_cases --all-features; cargo test --manifest-path converter/eval-harness/Cargo.toml`
Expected: FAIL on un-isolated `bar-rest` (`4.0` beats masking `3.5`), `17`-tuplet divisions limit, `<score_meta>` `<sys>` hoist, and `onset_bar == 3.5` phase shift.

- [ ] **Step 3: Implement `eval-harness` `measure_windows()` onset lookup (`strict.rs:52-70`)**

Update `flatten` in `converter/eval-harness/src/strict.rs:52-70` to binary-search `score.measure_windows()` for `[m0, m1)` containing `onset_ticks` and compute `onset_bar = (onset_ticks - m0) as f64 / divisions as f64` instead of `onset % nominal_bar`.

- [ ] **Step 4: Implement `<sys>`/`<score_meta>`/cutaway/`@i` fixes in `wasm.rs`, `bekern.rs`, and `decode.rs`**

In `C:\Users\grego\projects\mscz-rs\src\`:
1. `wasm.rs:100,215-218` (`stitch_uni_bekern`): hoist leading `<schema:*>` and `<score_meta>...</score_meta>` before splitting on `<sys>`, inspect last non-Layer-3-text-span token before pushing `"bar"`, re-emit `"<sys>"` between systems `1..N`. In `bekern.rs::is_header_tok` + `decode.rs`, keep first `<score_meta>...</score_meta>` and skip duplicate System/Page `2..N` blocks.
2. `wasm.rs:301-365` & `decode.rs:2858-2965`: force `emit_full_run = true` when `sys_staves.len() > prev_active_clefs_len` before `active_clefs.resize(..., "clef-G-2")`; on reduced-staff `sys_staves.len() < active_clefs.len()` (including `K_cut == 1`), emit `K_cut` headers verbatim without mutating `active_clefs[0..K_cut]`; widen `decode.rs:2859` to `parsed_groups.len() >= 1 && (seen_part_tok || parsed_groups.len() >= 2)`; route slots via `align_cutaway_staves` (`<part_name>` / clef+key+transpose); preserve `<group>`, `<part>`, `<part_name>...</text_span>`, `<staff-def> [lines-N]`.
3. `decode.rs:4217` (`Resume-1`): fold `+1` clefless `<staff>` overflow onto `K - 1` voice `<= 4` when `K >= 1 && max_header_staves <= K` and `(seen_part_tok || first_over_m > 0) && !sys_break_measures.contains(&first_over_m)` (preserving `decode.rs:7528` and `measure_staff_counts.push(1)` at `2051`); disable `voice_wraps` (`3801`) strictly when `<schema:full>` is active (`beach-prayer` `7600-7630` stays green).
4. `bekern.rs::stitch_pages_bekern` & `decode.rs:2263,2656`: insert `"voice-1"` on cross-page `<partial_bar>` voice switches; run 3-part `@i` remap (`+(sum_{u<s'} c_u)` on `S_last` `s'>0`, `@(N_prev + sum_{u<=s'} a_u + k)` for hoisted `S_1`, `-K_partial` on remaining `S_1`); omit empty `S_1` + `<sys>`; treat leading `<partial_bar>` at `measure > 0` as `!pickup, mlen=actual_ticks`; tighten `decode.rs:2656` to `anchor == Some(0) && st_idx > 0` when `staff0_rested_at_sys_start`.

- [ ] **Step 5: Implement `actual_beats` isolation, `8_168_160` rational snap, `.mscx`/MusicXML parity & disambiguated W3C `<multirest>`**

In `C:\Users\grego\projects\mscz-rs\src\`:
1. `lib.rs:533,988,2249,4891` & `decode.rs:5048`: add `measure_rest: bool` and `forward: bool` to `ScoreNote`/`MscxItem`, emit `<rest measure="yes"/>` in `push_note_xml` when `n.measure_rest`; raise both `MAX_DIVISIONS` (`lib.rs:988`) and `MAX_AUTO_DIVISIONS` (`decode.rs:5048`) to `8_168_160`.
2. `decode.rs:2046,2111,3556,4040-4085`: exclude `bar-rest`-only staves from `actual` max-reduction under `<schema:full>` when a sibling staff has `0 < actual_non_barrest < barlen - 1e-6`, resizing `bar-rest` to `actual`; require `actual > 1e-6`; snap `round(actual * 8_168_160) / 8_168_160` identically across `bar`, `<sys>`, explicit new `EOF` flush (`4040-4085`), `Score::measure_windows()`, and `musicxml_import.rs`; advance `bar_start`/`measure_barlens`/`measure_count_bounded`/`measure_windows` by `mlen = round(actual * divisions)`.
3. `musicxml_import.rs:108,342-485,4635-4675`: populate `FullMeasureExt.actual_beats` + mid-stream `MeasureAttr.time`, filter `print-object="no"` spacing rests, advance `nominal_beats` by `barlen_beats` on `pickup` and `actual` on `!pickup` (`mstart_beats = cursor_beats.max(nominal_beats)`), and pre-expand `<multiple-rest>cnt` only when unbacked (next `@number` jumps by `>= cnt` or `0` pure-rest measures follow).
4. `lib.rs:1639-1672,3245,4376-4475,5811-5911,6102`: split `layout_part` trailing gaps (`!forward` visible rest to `nominal`, `forward` hidden pad to `m1`); MusicXML exact integer-tick `<forward>`, `if s.forward` on `vi == 0` (`3245`), `len >= 3` branch parity (`4376-4475`), `<other-direction print-object="no">printed_meter_mismatch</other-direction>` + `validate_musicxml` `<part ` reset & warning downgrade; `.mscx` `is_pickup`-only `<irregular>1</irregular>`, `mscx_snap_dyadic_128`, `item.dur_ticks` `1/128` `s.forward` (`5849,5895`), `vi >= 0` trailing pad (`6102`, `<visible>0</visible>`), and `is_measure_rest` across `[rest(nominal), forward]`.
5. `bekern.rs` + `decode.rs`: collapse W3C `<multirest> multirest-N <closing_barline>` without inline `bar-rest`; support `time-A-B time-C-D` alternating meter arrays (`Vec<&str>` `active_time`, `alt_meter_parity`).

- [ ] **Step 6: Run full Rust test suites & rebuild `assembly-serialize.exe` and `web/wasm/mscz_wasm.wasm`**

Run:
```powershell
cargo test --manifest-path C:\Users\grego\projects\mscz-rs\Cargo.toml --all-features
cargo test --manifest-path converter/eval-harness/Cargo.toml; cargo test --manifest-path converter/assembly-serialize/Cargo.toml
cargo build --manifest-path C:\Users\grego\projects\mscz-rs\Cargo.toml --target wasm32-unknown-unknown --release --features wasm
cargo build --release -p assembly-serialize --manifest-path converter/assembly-serialize/Cargo.toml
```
Update `web/wasm/mscz_wasm.wasm` (matching `web/wasm/mscz_wasm.js`). Expected: 100% PASS, 0 failures.

- [ ] **Step 7: Commit `mscz-rs` and `sheet-music-converter` changes**

```powershell
git -C C:\Users\grego\projects\mscz-rs add src/wasm.rs src/decode.rs src/lib.rs src/bekern.rs src/musicxml_import.rs tests/edge_cases.rs tests/bekern_full.rs
git -C C:\Users\grego\projects\mscz-rs commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "fix(mscz): errata isolation, cutaway headers, Resume-1, W3C multirest, alt meters, and @i parity"
git add converter/eval-harness/src/strict.rs web/wasm/mscz_wasm.wasm web/wasm/mscz_wasm.js
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "fix(eval,wasm): measure_windows onset lookup and sync rebuilt mscz_wasm"
```

---

### Task 2: Python/JS Grammar, `<prev_state>`, Decode Guards, Bar-KV Rewind & `iter29_s2` 4k Re-Evaluation

**Files:**
- Modify: `tmp-train/mvd/grammar.py:655-664,1172-1191,1273-1315`
- Modify: `tmp-train/mvd/bekern_full.py`
- Modify: `tmp-train/mvd/data.py:488-493,565,621,689,700-706`
- Modify: `tmp-train/mvd/bar_kv_rewind.py:304,340,443,495-523`
- Modify: `tmp-train/mvd/decode_flags.py:534,558-575`
- Modify: `tmp-train/mvd/eval_uni_suite31.py`, `tmp-train/mvd/eval_uni_northstar_infer.py`
- Create: `web/bar_kv_rewind.js`
- Modify: `web/worker.js:1009-1011,1153-1157,1275-1283,1612,1666,1673,1710,1847-2159,2200,2245`
- Modify: `web/score_combiner.js:159-165,272-297`
- Modify: `web/decode_guards.js`, `web/confidence_overlay.js`
- Test: `tmp-train/mvd/test_bar_kv_rewind.py`, `web/test_bekern_fsa.mjs`, `web/test_score_combiner.mjs`, `web/test_decode_guards.mjs`, `web/test_confidence_overlay.mjs`

**Interfaces:**
- Consumes: `mscz-rs` `decode` & `eval-harness` (Task 1).
- Produces: `BarAnchorMonitor.update(tok_id, tok_str, kv_len)`, `run_bar_kv_rewind(...) -> (tokens, flagged_measures)` (Python & `web/bar_kv_rewind.js`), `BekernFullSyntaxFsa` (atomic `"1".."24"`), `format_prev_state_prefix(...)`, `applyCrossPageHeaderCarryover(...)`, `aggregateMeasureConfidence(...)`.

- [ ] **Step 1: Write failing Python & Node JS unit tests (Review Focus #1 bar-rest + erratum)**

Add to `tmp-train/mvd/test_bar_kv_rewind.py` and `web/test_bekern_fsa.mjs` / `web/test_score_combiner.mjs`:
```python
def test_bar_anchor_leading_header_and_conflicting_staff_only_bar_rest_ban():
    mon = BarAnchorMonitor(vocab=BEKERN_FULL_VOCAB)
    for j, tok in enumerate(["<bos>", "<schema:full>", "<part_name>", "Fl", "</text_span>", "clef-G-2", "time-4-4"]):
        mon.update(tok_to_id[tok], tok, kv_len=j + 1)
    assert mon.in_leading_bar_header is True and mon.anchor.kv_len == 7 and mon.anchor.trigger_id == tok_to_id["time-4-4"]
    mon.update(tok_to_id["note-C4-whole"], "note-C4-whole", kv_len=8)
    assert mon.in_leading_bar_header is False  # non-header clears permanently until next <sys>
    # Staff 0 legitimately has bar-rest; Staff 1 underfills 3.5 beats -> ban bar-rest only on conflicting Staff 1, never Staff 0
    forb = _remaining_beat_forbidden_ids(ms_mode="rest", rem=0.01, base_beats=DUR_BEATS)
    assert tok_to_id["rest"] not in forb and tok_to_id["unpitched"] not in forb

def test_alt_meter_and_prev_state_staff_delimiter():
    # 2-token alternating time-3-4 time-2-4 preserves alt_meter_parity across <sys> and ignores post-bar L3 <dir>
    assert has_bar_content(["bar", "<dir>", "p", "</text_span>"]) is False
    prefix = format_prev_state_prefix(["clef-G-2", "<staff>", "clef-F-4"], corrupt_prob=1.0)
    assert "<staff>" in prefix and not prefix.startswith("<staff>") and not prefix.endswith("<staff>")
```
```js
// web/test_bekern_fsa.mjs & web/test_score_combiner.mjs
assert.deepStrictEqual(sanitizeBekernFullTokens(['<prev_state>', 'clef-G-2', '</prev_state>', 'tup-open', '12', ':', '11', 'note-C4-8th']),
  ['tup-open', '12', ':', '11', 'note-C4-8th']); // break after atomic "12"
assert.strictEqual(fsaAccepts(['<schema:full>', 'clef-G-2', 'time-4-4', 'tup-open', '0', 'note-C4-8th']), false);
assert.strictEqual(fsaAccepts(['<schema:full>', 'clef-G-2', 'time-4-4', 'tup-open', '3', '2', 'note-C4-8th', 'tup-close']), true); // can_legacy_n
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_bar_kv_rewind.py -v; node web/test_bekern_fsa.mjs; node web/test_score_combiner.mjs`
Expected: FAIL on missing `in_leading_bar_header`, `web/bar_kv_rewind.js`, atomic `"10".."24"` break, and dual-meter `<prev_state>` parity.

- [ ] **Step 3: Patch Python `grammar.py`, `data.py`, `decode_flags.py`, and `bar_kv_rewind.py`**

Implement:
- `grammar.py`: `_header_time_ok` (`655-664`) allows 2nd consecutive `time-*`, `_apply_tsig` (`1172-1191`) stores `alt_tsig_pair`, `BAR`/`BAR_RIGHT` (`1273-1315`) toggles `alt_parity`, `allow_percussion_tab=True`, lax ceiling `max(8.0, 2.5 * tsig)` (`max(32.0, 4.0 * tsig)` on `cue`).
- `data.py`: ignore post-barline L3 in `hasBarContent` (`493`), measure-local `<staff>` split (`565,621`), protect `"<staff>"` in `format_prev_state_prefix` (`689,700-706`), preserve `active_time` pair + `alt_meter_parity` (`488-491`).
- `decode_flags.py`: exempt `<multirest>`/`multirest-*`/`mrep-*`/`nh-slash`/`unpitched`/`<reh>`/`<tempo>`/`volta-*`/`bar-repeat-*` (`534,558-575`), guard `truncateDuplicateTrailingSystems` on `ca_xy_stats` + `expectedSysCount`, track document-global `measure`.
- `bar_kv_rewind.py`: `in_leading_bar_header` `BarAnchor` updates (`<schema:*>`, `clef-*`, `key*`, `time-*`, 2nd `<transpose>`, `</text_span>` closing `<part_name>`, `<staff-def> [lines-N]`, `<group> [sym]`, `<part>`, `<sys>`), intra-batch `MTP-4` trigger (no `Visual-KL`), conflicting-staff-only `"bar-rest"` ban, `_remaining_beat_forbidden_ids` (`495-523`) rest/unpitched guard, Rollout #2 smallest margin `t*`, accept iff `meter_err == 0 && staff_err == 0 && max_reg_jump < 24 && lp_drop <= 1.8` (`<= 1.0` `bar-rest`→pitched), flag `"printed_meter_mismatch"` iff `failed_errs["meter_err"] > 1e-3`, KV-restore prefill.
- `eval_uni_suite31.py` & `eval_uni_northstar_infer.py`: wire `--gated-no-dewarp` CLI flag and default `--no-cudnn` on Windows.

- [ ] **Step 4: Patch JS parity (`worker.js`, `score_combiner.js`, `decode_guards.js`, `confidence_overlay.js`) & create `web/bar_kv_rewind.js`**

Mirror all Task 2 Python rules into JS: `BF_FLAG_TUP_DIGIT`/`UINT_POS_SET`, `BekernFullSyntaxFsa`, `sanitizeBekernFullTokens`, `prefillPrevStateKv` `leadingScoreMeta` strip, `applyCrossPageHeaderCarryover` per-staff block mapping + `alt_meter_parity`, `score_combiner.js` unbacked `<multiple-rest>` (`origMeasures` snapshot + per-slot active meter durations) + `max_part(max_voice_end_including_rest_and_forward)` lockstep, `decode_guards.js`, `confidence_overlay.js` (skip `<schema:*>`, `<score_meta>...</score_meta>`, `<open_tok>...</text_span>`), `web/bar_kv_rewind.js` (clearing `pendingDrafts` on rewind/KV-restore), plus Layer-4 `system_strip_fallback`, 1-retry `gated_no_dewarp` + Gear-2 escalation, and `Blank-ILMS`.

- [ ] **Step 5: Run Python + Node tests, then re-evaluate `iter29_s2 4k` (+ soup & `exp-v3-03`) on Local RTX 4080S (`0.00` Dec CU)**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_bar_kv_rewind.py -v
node web/test_bekern_fsa.mjs; node web/test_score_combiner.mjs; node web/test_decode_guards.mjs; node web/test_confidence_overlay.mjs
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py --ckpt D:\tmp\iter29-milestones\step_004000_ema.pt --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json --no-cudnn --bar-kv-rewind --gated-no-dewarp
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt D:\tmp\iter29-milestones\step_004000_ema.pt --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json --pred-dir D:\tmp\northstar-eval-runs-v0.3\iter29_s2_4k_reval\preds --bar-kv-rewind
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json --pred-dir D:\tmp\northstar-eval-runs-v0.3\iter29_s2_4k_reval\preds --system-name iter29_s2_4k_reval --no-strict-validate --out D:\tmp\northstar-eval-runs-v0.3\iter29_s2_4k_reval\report.json
```
Verify `NS v0.3 >= 62.5`, `24/24` NC (`0.0% NMHR`), `HW11v >= 0.64 / 0.58`, and `0` overfull-bar shifts; record measured results in `progress.md`.

- [ ] **Step 6: Commit Task 2 changes**

```powershell
git add tmp-train/mvd/grammar.py tmp-train/mvd/bekern_full.py tmp-train/mvd/data.py tmp-train/mvd/bar_kv_rewind.py tmp-train/mvd/decode_flags.py tmp-train/mvd/eval_uni_suite31.py tmp-train/mvd/eval_uni_northstar_infer.py tmp-train/mvd/test_bar_kv_rewind.py web/bar_kv_rewind.js web/worker.js web/score_combiner.js web/decode_guards.js web/confidence_overlay.js web/test_bekern_fsa.mjs web/test_score_combiner.mjs web/test_decode_guards.mjs web/test_confidence_overlay.mjs progress.md
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(decode,rewind): Python/JS grammar parity, <prev_state>, bar_kv_rewind, and iter29_s2 eval"
```

---

### Task 3: Fused 1006/1009-Token Safari-Safe W4A16 WebGPU & Opset-17 Static INT8 NPU Export + Offline Web Runtime

**Files:**
- Modify: `tmp-train/mvd/export_uni_v2_onnx.py:124-137,260-292,366,441,1014,1789,1813-1816,1957-2091,2290-2322,3024,3121-3321`
- Remove: `tmp-train/mvd/export_text_decoder_onnx.py` (retire legacy L3 text decoder & `hydrateLayer3TextSpans`)
- Modify: `web/v2_runtime.js:69-92,1080,1108-1123`
- Modify: `web/worker.js:2984-3022,3081-3154,3289-3427`
- Modify: `web/model_store.js`, `web/models/manifest.json`, `web/app.js`, `web/index.html`, `web/serve_lan.py`
- Create: `web/sw.js`, `web/vendor/{ort,pdfjs}/` (vendored runtime assets)
- Test: `tmp-train/mvd/test_export_uni_v2_onnx.py`, `tmp-train/mvd/test_export_fp16_repair.py`, `web/test_v2_runtime.mjs`, `web/test_model_store.mjs`, `web/test_serve_lan.py`

**Interfaces:**
- Consumes: `bar_kv_rewind.js`, `decode_guards.js`, `mscz_wasm.wasm` (Tasks 1–2).
- Produces: `export_v2_bundle(ckpt_path, out_dir, targets=('webgpu', 'npu'), ...) -> Path` (`manifest.json` `schema_version: 3`); `runV2DynamicDecodeLoop(...)` & `runV2NpuStaticDecodeLoop(...)` (`web/v2_runtime.js`); `fetchModelExternalDataHandle(...)` (`web/model_store.js`).

- [ ] **Step 1: Write failing ONNX export & JS runtime tests (Review Focus #4 & #5)**

Add to `tmp-train/mvd/test_export_uni_v2_onnx.py` and `web/test_v2_runtime.mjs` / `web/test_model_store.mjs`:
```python
def test_opset19_webgpu_and_opset17_npu_graph_contracts(tmp_path):
    manifest = export_v2_bundle(TINY_CKPT, tmp_path, targets=("webgpu", "npu"), opset_webgpu=19, opset_npu=17)
    assert manifest["schema_version"] == 3 and manifest["model"]["stage_expand"] == [1.0, 1.25, 2.0, 2.0]
    assert manifest["targets"]["npu"]["int_dtype"] == "int32" and manifest["targets"]["npu"]["kv_dtype"] == "float16"
    assert set(manifest["targets"]["npu"]["external_data"]) == {"stem_weights.bin", "enc_weights.bin"}
    for onnx_file in (tmp_path / "npu").glob("*.onnx"):
        m = onnx.load(onnx_file, load_external_data=False)
        assert m.ir_version == 9
        ops = {n.op_type for n in m.graph.node}
        assert not (ops & {"TopK", "Loop", "MatMulNBits"})
        assert all(len(vi.type.tensor_type.shape.dim) <= 4 for vi in m.graph.value_info)
    w_m = onnx.load(tmp_path / "webgpu" / "decoder.onnx", load_external_data=False)
    assert w_m.ir_version == 9
    assert all(float(np.min(onnx.numpy_helper.to_array(init))) >= 6.11e-5
               for init in w_m.graph.initializer if init.name.endswith("_scale") and init.data_type == onnx.TensorProto.FLOAT16)
```
```js
// web/test_v2_runtime.mjs (Review Focus #4 & #5)
const safe = computeSafeWebGpuMaxDim({ maxBufferSize: 128 * 1024 * 1024, manifest: v3Manifest });
assert.ok(safe.allowsB4p && safe.peakConvBytes <= 72 * 1024 * 1024);
assert.throws(() => assertQuantSupported({ quant_format: 'fp16_int4', hasShaderF16: false }), /shader-f16/);

const npuTrace = await runV2NpuStaticDecodeLoop({ kvMaxLen: 4224, staticDecT: 4, startPos: 4214, utf8SpanBytes: [0xC3, 0xA9, 0xC3, 0xA9, 0xC3, 0xA9] });
assert.ok(npuTrace.maxScatterIdx < 4224 && npuTrace.rewoundTo === 4215 && npuTrace.pendingDraftsAfterRewind === 0);
assert.strictEqual(npuTrace.rejectedAtTail4219, true); // op + 2 > 4220 rejected
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_export_uni_v2_onnx.py tmp-train/mvd/test_export_fp16_repair.py -v; node web/test_v2_runtime.mjs; node web/test_model_store.mjs`
Expected: FAIL on missing `schema_version: 3`, `ir_version=9`, `TopK`-free NPU skeletons, and `kvMaxLen - staticDecT` ring-tail guard.

- [ ] **Step 3: Implement GPU `head_temp` calibration + Safari-safe opset-19 W4A16 & opset-17 static NPU exporter (`export_uni_v2_onnx.py`)**

Implement:
- Add `--calibrate-head-temp` and `--strip-bd3` CLI flags to `export_uni_v2_onnx.py` `argparse`, plus 40-step CUDA BF16 `head_temp` calibration (defaulting missing encoder `_SelfAttention.head_temp` to `1.0`).
- Split even/odd `_patch_merger_4d_onnx`, 4D `p2_subpatch_pack`, 4D GQA `_cross_attn_layer_onnx:260-292` (w/ `bias.shape[2] == t_len` guard at `366` + 4D `probs1` slice), FP32 `ca_xy_stats` (`node_block_list`/`keep_fp32_nodes`, full-`K_thumb` masking on `coord_moments_fg`), `Q_pad=4352` Python-unrolled `chunk_q=256` SDPA removing `static_hw is None` / `use_chunked_sdpa=False` suppression at `441, 3024`, `_sys_count_head_onnx:124-137` `masked_neg_mem.amax`/zero-masked `mean`, `ir_version=9` on all `onnx.helper.make_model` calls.
- WebGPU opset-19: `MatMulNBitsQuantizer(block_size=64, is_symmetric=True, nodes_to_exclude=(fused_lm_head, router, coord_mlp, prose_layout_head))` + `_compress_weights_int8_dequant` (`FLOAT16` `Conv` + `x_scale >= 6.11e-5`).
- NPU opset-17: `_quantize_npu_int8_dequant` before `_convert_fp16_mixed` with `"DequantizeLinear"` in `op_block_list`/`_FP16_KEEP_FP32_OPS` and excluded from `anchor` in `_repair_fp16_types:2322` (`DequantizeLinear-17(FLOAT) -> Cast(FLOAT16)`); `"GroupNormalization"`/`"InstanceNormalization"`/`"ScatterElements"` removed from FP32 lists and `"ScatterElements"` added to `_FP16_PASSTHROUGH_OPS:2091`; `FLOAT16` IO retype + `Cast` strip; `INT32` index narrowing (`kv_buf_len=4224`); deduplicated `stem_weights.bin` + `enc_weights.bin`; `manifest.json` `schema_version: 3` (`model`, `int_dtype`, `kv_dtype`, `targets.npu`). Delete `tmp-train/mvd/export_text_decoder_onnx.py`.

- [ ] **Step 4: Implement `web/v2_runtime.js`, `web/worker.js`, `web/model_store.js`, `web/sw.js`, `web/serve_lan.py`, `web/app.js`, `web/index.html` & vendor assets**

Implement:
- `web/v2_runtime.js`: `NPU` host `p10_masked` `argpartition` + 4-row softmax (`k_actual <= min(max(1, N_content - 1), K_bucket - 4)`, `N_content == 1` fallback), `selectV2Target` `'cpu'`/`'auto'` `wasm` fallback onto `targets.npu`, decoupled `self_kv_banks`/`cross_kv_banks`, `Int32Array` `token_ids` + `Uint16Array` raw FP16 bits copy, outer `1108` + inner L3 `step_pos <= kvMaxLen - staticDecT` + `<open_tok>` `op + 2 <= kvMaxLen - staticDecT` UTF-8 boundary cap & `pendingDrafts` clear.
- `web/worker.js`: `computeSafeWebGpuMaxDim` (`max_mem_tokens=4096` + 4-stage check), `shader-f16` + `isSymmetricInt4` guard, `createOrtSession` `externalData`, `handleInit` eager `decoderSession` + lazy LRU `stem_router`/`global_encoder` (`3289-3310, 3409-3427`), `state.useMtp` enabled for `static_ring_buffer` when `static_dec_t === 4` (`3300, 3426`), `warmupWebGpuSessions` + `decOutLoc` (`0..nSelfBanks-1` + `ca_xy_stats: 'cpu'`), low-RAM mobile host `Uint16Array` `Thumb_KV`/`Band_m_KV` copy before `encoderSession.release()` & mobile INT8 inactive-band `cross_kv` packing (`M >= 3`), retire `hydrateLayer3TextSpans` / dead `!state.isV2`.
- `web/model_store.js`, `web/sw.js`, `web/serve_lan.py`, `web/app.js`, `web/index.html`, `web/vendor/{ort,pdfjs}/`: chunk-streamed `fetchModelExternalDataHandle` (`DEFAULT_MAX_CACHE_API_ENTRIES=64`, paired `.bin` eviction), local `./vendor/...`, `cMapUrl`/`standardFontDataUrl`, `web/sw.js` (`/models/` excluded, `COOP`/`COEP`/`CORP` preserved), `.bin`/`.bcmap`/`.pfb` MIME support, `webnn` option & badge.

- [ ] **Step 5: Export `iter29_s2 4k` W4A16 WebGPU & static NPU bundles, verify `<= 0.5 pp` drift & all tests, promote to WebUI default**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_export_uni_v2_onnx.py tmp-train/mvd/test_export_fp16_repair.py web/test_serve_lan.py -v
node web/test_v2_runtime.mjs; node web/test_model_store.mjs
.\.venv\Scripts\python.exe -u tmp-train/mvd/export_uni_v2_onnx.py --ckpt D:\tmp\iter29-milestones\step_004000_ema.pt --targets webgpu,npu --calibrate-head-temp --out-dir web\models\iter29_s2_v3
```
Verify ONNX vs PyTorch parity (`<= 0.5 pp` drift on `suite31_hw` subset), single buffer `<= 72.0 MiB`, worker RAM `<= 260 MB` / `<= 280 MB`; update `web/models/manifest.json` and `web/app.js` (`DEFAULT_MODEL_KEY` / `MODEL_DIRS`) defaults.

- [ ] **Step 6: Commit Task 3 changes**

```powershell
git rm tmp-train/mvd/export_text_decoder_onnx.py
git add tmp-train/mvd/export_uni_v2_onnx.py tmp-train/mvd/test_export_uni_v2_onnx.py web/v2_runtime.js web/worker.js web/model_store.js web/sw.js web/app.js web/models/manifest.json web/index.html web/serve_lan.py web/vendor web/test_v2_runtime.mjs web/test_model_store.mjs web/test_serve_lan.py
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(export,web): Safari-safe W4A16 WebGPU + TopK/Loop-free INT8 NPU export and offline runtime"
```

---

### Task 4: Detached 11-Class Oriented `ProseLayoutHead` (`<0.4M` Params) & ONNX Lowering

**Files:**
- Create: `tmp-train/mvd/prose_layout_head.py`, `tmp-train/mvd/prose_layout_gt.py`, `tmp-train/mvd/test_prose_layout_head.py`
- Modify: `tmp-train/mvd/uni_omr_v2.py`, `tmp-train/mvd/train_uni_v2.py`, `tmp-train/mvd/export_uni_v2_onnx.py`

**Interfaces:**
- Consumes: `UniOMRv2` `/8` feature map `p3` + `content_hw_px: Tensor[B, 2]`.
- Produces: `PROSE_CLASSES: tuple[str, ...]` (`11` classes), `ORIENTATION_CLASSES = (0, 90, 270)`, `ProseLayoutHead(in_channels).forward(p3, content_hw_px) -> dict` (`<0.4M` params, normalized `(x0, y0, x1, y1)` over `(w_content_px, h_content_px)`).

- [ ] **Step 1: Write failing unit tests for `ProseLayoutHead` param cap, `/8` masking, and `11`-class GT schema**

```python
def test_prose_layout_head_contract_and_content_mask():
    head = ProseLayoutHead(in_channels=320)
    assert sum(p.numel() for p in head.parameters()) < 400_000
    assert PROSE_CLASSES == (
        "title", "subtitle", "composer", "lyricist_arranger", "part_label",
        "section_header", "tempo_prose", "verbal_directive_comment",
        "copyright_footer", "lyric_block", "page_number",
    )
    p3 = torch.randn(1, 320, 176, 128)  # padded 1408x1024 / 8
    out = head(p3, content_hw_px=torch.tensor([[800, 640]]))  # /8 -> (100, 80)
    assert (out["heatmap"][:, :, 100:, :] == -1e4).all()
    assert (out["heatmap"][:, :, :, 80:] == -1e4).all()
    assert out["boxes_norm"].shape[-1] == 4 and out["orient_logits"].shape[-1] == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_prose_layout_head.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'prose_layout_head'`.

- [ ] **Step 3: Implement `prose_layout_gt.py`, `prose_layout_head.py`, and wire into `uni_omr_v2.py` + `train_uni_v2.py` + `export_uni_v2_onnx.py`**

Implement:
- `prose_layout_gt.py`: emit exact `11` classes + `orientation_deg ∈ {0, 90, 270}` GT boxes from synthetic SVG/MuseScore/handwritten manifests, normalized by `(w_content_px, h_content_px)`.
- `prose_layout_head.py`: lightweight anchor-free CenterNet-style conv head (`<0.4M` params) attached strictly to `p3.detach()`, masking `/8` cells outside `(ceil(h_content_px/8), ceil(w_content_px/8))` and normalizing boxes strictly by `(w_content_px, h_content_px)` (never padded `(W_b, H_b)`).
- Wire into `UniOMRv2Net` (`strip_aux_heads()` preserves `prose_layout_head` for inference export and drops only when `strip_mtp=True`), `train_uni_v2.py` (add `--train-prose-head-only` CLI flag), and `export_uni_v2_onnx.py` (`npu_stem_router_*.onnx` `prose_layout_out` + WebGPU encoder).

- [ ] **Step 4: Train detached `<1h` `ProseLayoutHead` on `iter29_s2` (Local 4080S, `0.00` Dec CU) and verify gates**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_prose_layout_head.py -v
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py --init-from D:\tmp\iter29-milestones\step_004000_ema.pt --train-prose-head-only --no-cudnn --steps 2500 --bekern-full --fullpage-manifest <prose_gt_manifest>
```
Verify: `Prose/OCR Region Detection Recall >= 0.96` (`IoU >= 0.5` including `90°`/`270°` labels & short directives), `< 2%` page-number-as-composer confusion, `<0.5 MB` ONNX size overhead, `0.00 pp` music F1 regression.

- [ ] **Step 5: Commit Task 4**

```powershell
git add tmp-train/mvd/prose_layout_head.py tmp-train/mvd/prose_layout_gt.py tmp-train/mvd/test_prose_layout_head.py tmp-train/mvd/uni_omr_v2.py tmp-train/mvd/train_uni_v2.py tmp-train/mvd/export_uni_v2_onnx.py
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(layout): add detached 11-class oriented ProseLayoutHead (<0.4M) and ONNX export"
```

---

### Task 5: `ocr_regions[]` Emitter, Staff-Safe Crop Helper & Resilient Multi-Part Packet Splitter (`splitAndStitchPacketPages`)

**Files:**
- Create: `tmp-train/mvd/ocr_regions.py`, `tmp-train/mvd/packet_splitter.py`, `tmp-train/mvd/test_ocr_regions.py`, `tmp-train/mvd/test_packet_splitter.py`
- Create: `web/ocr_regions.js`, `web/packet_splitter.js`, `web/test_ocr_regions.mjs`, `web/test_packet_splitter.mjs`
- Modify: `web/worker.js`, `web/app.js`

**Interfaces:**
- Consumes: `ProseLayoutHead` outputs + `p3` features (Task 4), `ca_xy_stats` + `flagged_measures` (Tasks 2–3), `staff_space_norm` (`sp_px`, `conf`).
- Produces: Python `emit_ocr_regions(bands, tokens, ca_xy_stats, content_hw_px) -> list[dict]`, `extract_clean_ocr_crop(image, region, sp_px) -> CleanedCrop`, `split_and_stitch_packet_pages(pages, encoder_fn, decoder_fn) -> dict`; JS `emitOcrRegions(bands, tokens, caXyStats, contentHwPx) -> OcrRegion[]`, `extractCleanOcrCrop(image, region, spPx) -> ImageData`, `splitAndStitchPacketPages(pages, encoderFn, decoderFn) -> ScoreConversionResponse` (`ScoreConversionDocument[]`).

- [ ] **Step 1: Write failing tests for `ocr_regions[]`, `extractCleanOcrCrop`, and `splitAndStitchPacketPages` (Review Focus #2)**

Add to `tmp-train/mvd/test_ocr_regions.py`, `tmp-train/mvd/test_packet_splitter.py`, and `web/test_packet_splitter.mjs`:
```python
def test_ocr_regions_seam_union_before_nms_and_staff_safe_crop():
    # Two Gear-2 band boxes straddling seam with x_IoU >= 0.6 union before class-aware NMS
    b1 = {"cls": "lyric_block", "orientation_deg": 0, "bbox": [0.1, 0.45, 0.8, 0.51], "conf": 0.88}
    b2 = {"cls": "lyric_block", "orientation_deg": 0, "bbox": [0.12, 0.49, 0.79, 0.56], "conf": 0.85}
    regions = emit_ocr_regions([b1, b2], tokens=[], ca_xy_stats=None)
    assert len(regions) == 1 and regions[0]["bbox"] == [0.1, 0.45, 0.8, 0.56]
    # Vertical-run <= max(2, round(0.32 * sp_px)) strips staff lines while keeping 't' crossbars & '-'
    cleaned = extract_clean_ocr_crop(mock_90deg_part_label_over_staff(sp_px=15.0), orientation_deg=90, sp_px=15.0, comb_conf=0.8)
    assert cleaned.upright_deg == 0 and cleaned.crossbar_pixels_preserved == cleaned.expected_crossbar_pixels

def test_packet_splitter_multi_movement_internal_tacet_and_standalone_tacet():
    # Flute 1 (Mvt I) -> internal TACET (matching part_label) -> Flute 1 (Mvt III w/ Movement header, same part_label + title ROI cos >= 0.70)
    # -> Clarinet 1 standalone tacet_sheet -> Clarinet 2 cover + music -> trailing EOF ads
    resp = split_and_stitch_packet_pages(packet_pages)
    docs = resp["documents"]
    assert len(docs) == 3  # [Flute 1 unified, Clarinet 1 tacet_sheet, Clarinet 2]
    assert docs[0]["interior_prose_pages"] == [1] and docs[0]["page_range"] == [0, 2]
    assert docs[1]["split_reason"] == "tacet_part" and docs[1]["is_music_score"] is False
    assert docs[2]["cover_pages"] == [4] and docs[2]["back_matter_pages"] == [6]
    assert docs[2]["work_group_id"] == docs[0]["work_group_id"] and docs[2]["split_reason"] == "new_part"
```
Also assert in `web/test_packet_splitter.mjs` that when `<prev_state>` is speculatively suppressed on `Page p` (`title` or changed `part_label`) yet post-decode declines to split, only `Page p`'s decoder re-runs (`encoderCalls === 1`, `decoderCalls === 2`).

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_ocr_regions.py tmp-train/mvd/test_packet_splitter.py -v; node web/test_ocr_regions.mjs; node web/test_packet_splitter.mjs`
Expected: FAIL with module-not-found errors.

- [ ] **Step 3: Implement `ocr_regions.py` + `web/ocr_regions.js` (`emitOcrRegions` & `extractCleanOcrCrop`)**

Implement:
- `y_range_norm` band-to-page `[0, 1]^4` mapping, Gear-2 band-seam union (`x_IoU >= 0.6`) before class-aware NMS (`IoU >= 0.45`), Layer-3 deduplication (`IoU >= 0.35` / containment `>= 0.60`), `(system_index, resolved_note.staff_index, verse)` `lyric_block` partitioning via `@nidx` `ca_xy_stats` `E_x` with `musical_anchor.syllables`, `(part_id, measure, beat_num, beat_den)` + `norm_bbox` for `<tempo>`/`<dir>`/`<reh>`/`<part_name>`, and upright-rotating `extractCleanOcrCrop` gated on comb `conf >= 0.25` AND vertical ink run-length `<= max(2, round(0.32 * sp_px))`.

- [ ] **Step 4: Implement `packet_splitter.py` + `web/packet_splitter.js` (`splitAndStitchPacketPages`) & wire `ScoreConversionResponse` in `worker.js` / `app.js`**

Implement all rules verbatim from Spec §5.3.2 & §5.3.3:
- Digital `"TACET"` vs scanned (`part_label conf >= 0.70` + centered `verbal_directive_comment conf >= 0.65`, `y_center ∈ [0.25, 0.75]`, `0` staves, next non-blank/EOF differs) `tacet_sheet`, internal vs standalone `active_doc = null` reset;
- 4-branch `pending_non_music_pages` flush (`cover_pages`, `interior_prose_pages`, `(active_doc ?? documents.at(-1)).back_matter_pages`);
- `q_prev = last_music_page(active_doc)` open-bar / `tie-start` lock w/ `bar-light-heavy` + `title` + changed `part_label` override;
- Encoder-only + `q_prev` `<prev_state>` suppression w/ decoder-only re-run on split rejection;
- Confirmed Split (`Rule A` / `Rule B` / `active_doc == null` / `pending_cover_signal`), anti-false-split guard, L2-normalized `/8` `p3` `4×16` (`±1`-cell shift) ROI + Sobel/luma cosine `>= 0.70` `new_part` vs `new_work` + `part_label` 25%-trailing-`2×` + `<part_name>` edit distance, and post-stitch `flagged_measures[]`.

- [ ] **Step 5: Run Python + JS tests & verify `Split F1 >= 0.98` on synthetic + scanned multi-part packet fixtures**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_ocr_regions.py tmp-train/mvd/test_packet_splitter.py -v; node web/test_ocr_regions.mjs; node web/test_packet_splitter.mjs`
Expected: 100% PASS, `Split F1 >= 0.98`.

- [ ] **Step 6: Commit Task 5**

```powershell
git add tmp-train/mvd/ocr_regions.py tmp-train/mvd/packet_splitter.py tmp-train/mvd/test_ocr_regions.py tmp-train/mvd/test_packet_splitter.py web/ocr_regions.js web/packet_splitter.js web/test_ocr_regions.mjs web/test_packet_splitter.mjs web/worker.js web/app.js
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(ocr-regions,splitter): emit 11-class ocr_regions[], staff-safe crops, and packet splitter"
```

---

### Task 6: `@i`-Safe `<schema:full>` `bekern_canon` & Gutter-Partitioned Two-Mode Band Stitcher (Python + JS)

**Files:**
- Modify: `tmp-train/mvd/bekern_canon.py:155-165,294-380,423-478,530-535`
- Modify: `tmp-train/mvd/band_tiler.py`, `tmp-train/mvd/eval_uni_suite31.py`, `tmp-train/mvd/eval_uni_northstar_infer.py`
- Create: `tmp-train/mvd/test_bekern_canon.py`, `web/band_tiler.js`, `web/test_band_tiler.mjs`
- Modify: `web/worker.js`
- Test: `tmp-train/mvd/test_bekern_canon.py`, `tmp-train/mvd/test_band_tiler.py`

**Interfaces:**
- Consumes: `staff_space_norm.py`, `ca_xy_stats` + `decode.rs` cutaway/tempo parity (Task 1), `bar_kv_rewind` (Task 2).
- Produces: `canonicalize_bekern_full(...) -> str` (`bekern_canon.py`); `plan_two_mode_bands(image_meta, staff_centers, sp_px) -> BandPlan`; `slice_gt_for_band(...)`; `stitch_mode_a_bands(...)` & `stitch_mode_b_bands(...)` (Python & `web/band_tiler.js`).

- [ ] **Step 1: Write failing tests for `@i`-safe `bekern_canon` and 24-staff Mode-A + 2×12-staff Mode-B round-trips (Review Focus #3)**

Add to `tmp-train/mvd/test_bekern_canon.py` and `tmp-train/mvd/test_band_tiler.py` / `web/test_band_tiler.mjs`:
```python
def test_bekern_canon_unpitched_perm_cumulative_i_and_multitoken_attrs():
    src = "<schema:full> <part> <part_name> Perc </text_span> <staff-def> lines-5 clef-perc time-3-4 time-2-4 <transpose> -1 -2 [grace] unpitched 8th C 4 note-D4-4th <chord> unpitched 8th E 4 <multirest> multirest-2 bar <sys_lyr> hi </text_span> @1"
    canon = canonicalize_bekern_full(src)
    assert "time-3-4 time-2-4" in canon and "<part_name>" in canon and "<transpose> -1 -2" in canon
    assert "@0" in canon  # remapped across cumulative system notehead offset, preserving k >= total_sys_notes

def test_mode_a_24_staff_tempo_beat0_layer3_prune_and_mode_b_strophic():
    # 24-staff system tiled into 3 Mode-A bands: lower Band 2 has Measure-1 beat-0 <tempo> Largo </text_span> @0
    # Overlap staff has extra hallucinated note on discarded copy -> L3 span on discarded staff pruned before @i_global dedup
    stitched_a = stitch_mode_a_bands(bands_24_staves)
    assert stitched_a.count("Largo") == 1 and "<tempo> Largo </text_span>" in stitched_a  # standalone unanchored block
    assert count_staves(stitched_a) == 24
    # 2x12-staff Mode-B with identical strophic ostinato bars in overlap window [band_1.y0, band_0.y1]
    stitched_b = stitch_mode_b_bands(bands_strophic_2x12)
    assert count_systems(stitched_b) == 2  # 0 strophic deletions
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_bekern_canon.py tmp-train/mvd/test_band_tiler.py -v; node web/test_band_tiler.mjs`
Expected: FAIL on missing Mode-A DP zipper, Layer-3 overlap pruning, and `bekern_canon` `<transpose>`/`unpitched` `@i` composition.

- [ ] **Step 3: Upgrade `tmp-train/mvd/bekern_canon.py` per Spec §5.4.1**

Implement all `bekern_canon.py` fixes: `_canonicalize_leading_headers` (`<group>`/`<part>`/`<part_name>`/`<staff-def>`/`<transpose>` without cross-`clef-*` sort or `<part_name>` pre-strip), `_is_measure_attr_token:155-165` (`15ma-open`/`15mb-open`/`15-stop`/`pedal-*`/`<inst-change>`/`<pickup>`/`mrep-*`/`D.C.`/`D.S.`/`Segno`/`Coda`/`Fine`), atomic multi-token `<transpose> dia chr` & `<multirest> multirest-N` in `peel_trailing_attrs:344-348` & `_canonicalize_mid_headers_and_dups:294-320`, alternating `time-3-4 time-2-4`, root/grace `[grace] unpitched` & `<chord> unpitched` sorting + `@perm_voice`/`@perm_chord` composition + system-wide cumulative `@i` offsets in `_canonicalize_single_system:530-535`, and empty-tail `rest whole` → `bar-rest`.

- [ ] **Step 4: Implement gutter partitioning, vertical GT slicer, Page-2+ `<prev_state>` band slice, Mode-A DP zipper, and Mode-B stitcher in `band_tiler.py` + `web/band_tiler.js` + `web/worker.js`, and wire `--two-gear` in eval runners**

Implement verbatim per Spec §5.1.3 (`gap > 2.5 * sp_px` absent left-edge barline/bracket ink split w/ `1.65×` fallback, `height(S_r) > H_b4` Mode-A vs Mode-B, `time-*` + `<part> <staff-def>` vertical GT slicing, Page-2+ per-band `<prev_state>` slice, `Band_m`-scoped `SysCountHead`, Mode-A monotonic DP + overlap Layer-3 prune + `1 -> 2` beat-cursor split + tie-split `@i` + Measure-1 beat-0 x-zone standalone `<tempo>`/`<reh>` + `(tag, text, resolved_measure_idx, round(onset_beat * 16))` + `(verse, @i_global)`, Mode-B `k ∈ [max(0, k_geom - 1), k_geom + 1]`). Wire `--two-gear` CLI flag into `eval_uni_suite31.py` and `eval_uni_northstar_infer.py` (`plan_two_mode_bands` + Mode-A/Mode-B stitchers).

- [ ] **Step 5: Run Python + JS tests & round-trip through `mscz::decode_bekern`**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_bekern_canon.py tmp-train/mvd/test_band_tiler.py -v; node web/test_band_tiler.mjs`
Expected: 100% PASS, 100% part/bar/`@i` conservation.

- [ ] **Step 6: Commit Task 6**

```powershell
git add tmp-train/mvd/bekern_canon.py tmp-train/mvd/band_tiler.py tmp-train/mvd/eval_uni_suite31.py tmp-train/mvd/eval_uni_northstar_infer.py tmp-train/mvd/test_bekern_canon.py tmp-train/mvd/test_band_tiler.py web/band_tiler.js web/test_band_tiler.mjs web/worker.js
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(canon,band): @i-safe bekern_canon and gutter-partitioned Two-Mode band stitcher"
```

---

### Task 7: `VARIANCE.md v5` Camera Compliance, Leak-Free `soft_mplm_weights` & Zero-CU Kaggle/CPU Data Waves

**Files:**
- Modify: `tmp-train/mvd/uni_omr.py:4880-4881,5468-5508,5535,5556`
- Modify: `tmp-train/mvd/soft_mplm_weights.py:196-220`
- Modify: `tmp-train/mvd/train_uni_v2.py`
- Create: `tmp-train/mvd/test_audit_hw_variance_v5.py`, `tmp-train/mvd/test_soft_mplm_weights.py`
- Test: `tmp-train/mvd/test_audit_hw_variance_v5.py`, `tmp-train/mvd/test_soft_mplm_weights.py`

**Interfaces:**
- Consumes: `bekern_canon.py` & `band_tiler.py` vertical GT slicer (Task 6), `prose_layout_gt.py` (Task 4).
- Produces: `VARIANCE.md v5`-compliant `EXP-D21..D30` + `V5Wave-Choir-Unicode` manifests passing `audit_hw_variance.py` strict 10D `EXIT 0`; leak-free `compute_soft_mplm_weights(...)`.

- [ ] **Step 1: Write failing tests for `VARIANCE.md v5` JPEG `q` distribution (`95/3/2` vs `[72, 92]`) and `soft_mplm_weights` `c_idxs == []` inheritance**

```python
def test_variance_v5_jpeg_distribution_and_zero_archival_bleed():
    qs = [sample_jpeg_quality(aug_severity=0.7, rng=np.random.default_rng(i)) for i in range(2000)]
    assert sum(q < 70 for q in qs) / len(qs) <= 0.06
    assert sum(q < 65 for q in qs) / len(qs) <= 0.03
    qs0 = [sample_jpeg_quality(aug_severity=0.0, rng=np.random.default_rng(i)) for i in range(200)]
    assert all(72 <= q <= 92 for q in qs0)

def test_soft_mplm_trailer_inherits_preceding_measure_weight_without_l3_veto():
    # Post-barline c_idxs == [] (e.g. '</text_span> <sys> <eos>') inherits preceding measure weight when prefix_ok=True
    w = compute_soft_mplm_weights(seq_tokens, measure_scores=[0.85], prefix_ok=True, layer3_mask=l3_mask)
    assert w[-1] == pytest.approx(0.85)  # not collapsed to 0.0 or vetoed by Layer-3 span
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_audit_hw_variance_v5.py tmp-train/mvd/test_soft_mplm_weights.py -v`
Expected: FAIL on JPEG `q` tail distribution and `c_idxs == []` weight inheritance.

- [ ] **Step 3: Patch `uni_omr.py`, `soft_mplm_weights.py`, and `train_uni_v2.py`**

Apply exact patches from Spec §5.6.2 & §5.6.3 (`uni_omr.py:4880-4881,5468-5508,5535,5556` `95/3/2` JPEG `q` when `aug_severity is None or aug_severity > 0` vs `[72, 92]` when `0.0`, `do_archival=0, verso_bleed_p=0.0, pencil_lift_p=0.0`, `UniStripDataset` `hw_archival_prob=0.0`; `soft_mplm_weights.py:196-220` Layer-3 veto exclusion, `c_idxs == []` trailer inheritance, post-denom CE + `mtp_heads` multiplication, `page_valid` gating on `BD3`/`SysY`/`SysCount`/`ModeGate`/`text_aux`).

- [ ] **Step 4: Dispatch zero-CU Kaggle `2×T4` FP16 harvests & CPU waves, then run strict 10D `audit_hw_variance.py`**

Execute (`0.00` Colab CU):
- Kaggle `2×T4`: `hw-gold` `3,776p` `--tf-refine` + `EXP-D21` `23,436p`.
- CPU: `Wave 11b/12` interior GOLD slicing, CPDL `v >= 3` → `V5Wave-Choir-Unicode`, `EXP-D23` big-band/`TACET` render, and `EXP-D25..D30` Two-Gear band + `ProseLayoutHead` GT manifest assembly.
Run: `.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py <assembled_v5_manifest> --strict --v5-10d`
Expected: `EXIT 0` (`Matrix C` `0.55..0.68`, `q<70 <= 6%`, `q<65 <= 3%`, `choral_v3plus >= 150p`, `real_hw >= 15%`).

- [ ] **Step 5: Commit Task 7**

```powershell
git add tmp-train/mvd/uni_omr.py tmp-train/mvd/soft_mplm_weights.py tmp-train/mvd/train_uni_v2.py tmp-train/mvd/test_audit_hw_variance_v5.py tmp-train/mvd/test_soft_mplm_weights.py
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(data): VARIANCE v5 95/3/2 JPEG compliance, leak-free soft_mplm_weights, and zero-CU waves"
```

---

### Task 8: `UniOMR-144M` (`v3_rebalanced_140m`) Two-Gear Architecture, `1009` Fused Vocab & Batched Router Parity

**Files:**
- Modify: `tmp-train/mvd/bekern_full.py:390-458,1303-1331,1709-1741`
- Modify: `tmp-train/mvd/uni_omr_v2.py:914-924,1728-1731,1824,2055-2165,3245,5027-5031,5199-5203,6758-6783`
- Modify: `tmp-train/mvd/train_uni_v2.py:273-276,2854-2944,3385-3412,3931-4142,7082-7108`
- Modify: `tmp-train/mvd/iter_recipe.py:555-556`
- Modify: `tmp-train/mvd/pretrain_ijepa_rism_v2.py:1509`
- Modify: `tmp-train/mvd/uni_omr.py:6466-6468`
- Modify: `tmp-train/mvd/test_exp_v3_01_rebalanced.py`
- Modify: `web/worker.js:1596-1598` (`BF_BOUNDARY_STOP_SET`)

**Interfaces:**
- Consumes: `ProseLayoutHead` (Task 4), `soft_mplm_weights` (Task 7), `data.py` `<prev_state>` (Task 2).
- Produces: `UniOMRv2Config.v3_rebalanced_140m()` (`~144M` / `~141M` stripped); `COMPAT_FULL_VOCAB_SIZES = {746, 747, 750}`; `LAYER_PROMPT_ONLY = -2`; `PARTIAL_BAR_ID = 749`; `strip_aux_heads(strip_bd3=True, strip_mtp=False)`.

- [ ] **Step 1: Write failing tests in `test_exp_v3_01_rebalanced.py`**

```python
def test_v3_rebalanced_140m_config_vocab_and_batched_router_parity():
    cfg = UniOMRv2Config.v3_rebalanced_140m()
    assert cfg.backbone_channels == (64, 192, 320, 512)
    assert cfg.stage_expand == (1.0, 1.25, 2.0, 2.0) and all(isinstance(x, float) for x in cfg.stage_expand)
    assert cfg.max_mem_tokens == 4096 and cfg.yoco_cross_banks == (0, 1, 3, 4, 6, 7) and cfg.deepstack_bank_map == (0, 0, 1, -1, -1, -1)
    net = UniOMRv2Net(cfg)
    assert (net.encoder.scale_id_emb.weight == 0).all() and (net.encoder.scale_id_coord_emb.weight == 0).all()
    assert bekern_full.VOCAB_SIZE == 750 and bekern_full.PARTIAL_BAR_ID == 749
    assert bekern_full._classify_token_layer("<prev_state>") == bekern_full.LAYER_PROMPT_ONLY == -2
    # B=2 batched router (one half-padded canvas + one full canvas) matches unpadded single-sample output
    out_b2 = net.encoder.router(img_b2, content_hw_px=torch.tensor([[704, 512], [1408, 1024]]))
    out_b1 = net.encoder.router(img_b2[:1, :, :704, :512], content_hw_px=torch.tensor([[704, 512]]))
    assert torch.allclose(out_b2["routed_tokens"][0, :out_b2["enc_valid_len"][0]], out_b1["routed_tokens"][0], atol=1e-4)
    net.strip_aux_heads(strip_bd3=True, strip_mtp=False)
    assert not hasattr(net, "bd3_repair_head") and hasattr(net.encoder, "prose_layout_head")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_exp_v3_01_rebalanced.py -v`
Expected: FAIL on config dimensions, `747..749` vocab tokens, and `B > 1` padding parity.

- [ ] **Step 3: Implement `bekern_full.py`, `worker.js` `BF_BOUNDARY_STOP_SET`, and `uni_omr_v2.py` `v3_rebalanced_140m` core**

Apply all changes per Spec §5.2.2:
- `bekern_full.py`: append `747..749`, `COMPAT_FULL_VOCAB_SIZES = {746, 747, 750}`, `LAYER_PROMPT_ONLY = -2` suppressed in `build_layer_ce_masks`, `PARTIAL_BAR_ID = 749` admission + `step()`/`can_emit_eos()`, exclude `747..748` (`BF_FLAG_SPECIAL`). Add `'<partial_bar>'` to `BF_BOUNDARY_STOP_SET` in `web/worker.js:1596-1598`.
- `uni_omr_v2.py`: update `v3_rebalanced_140m()`, wire `deepstack_fusions[ds_idx]` at `5027-5031, 5199-5203`, add zero-init `scale_id_emb(2, 768)` / `scale_id_coord_emb(2, 128)`, pre-`cumsum` `bright_f` zeroing & `B > 1` `N_content[b]` padding/mask parity in `InkTokenRouterV2` (`1824, 2055-2165`), `y_page` affine mapping in RoPE/`pos2d_proj`/`FourierCoordMLP`, 4D `p2_subpatch_pack` (`1728-1731` + remove from `_assert_no_unsupported_iter15_flags`), `bd3` `.reshape` (`3245`), `strip_aux_heads(strip_bd3=True, strip_mtp=False)`.

- [ ] **Step 4: Implement `train_uni_v2.py`, `iter_recipe.py`, `pretrain_ijepa_rism_v2.py`, and `uni_omr.py` training-loop parity**

Apply:
- Explicit `--max-mem-tokens 4096` (`train_uni_v2.py:273-276`, `iter_recipe.py:555-556`), `tuple(float(x) ...)` `"stage_expand"` coercion + `("yoco_cross_banks", "deepstack_bank_map")` in `train_uni_v2.py`, `pretrain_ijepa_rism_v2.py`, `export_uni_v2_onnx.py`; `is_bekern_full_vocab_size` at `pretrain_ijepa_rism_v2.py:1509`.
- Per-row `close_prev_state_idx[b]` masking/gather across `CE`, `MTP`, `BD3`, `CASS` (`3385-3412` + `SCHEMA_TOKEN_IDS`), `text_gate_loss` (`6758-6783`), `SysCount`, `SysY` (`2854-2944, 7082-7108` cropping `content_hw_px`), `build_sys_staff_bar_targets`, Gear-1 `teacher_v1` KD (`3931-4023`), and `pseudo_struct_rkl` (`4043-4142`); remove `uni_omr.py:6466-6468` pre-slice and sample `(open_positions[k], spans_b[k])` in `pack_l3_text_spans_cpu` (`L_text <= 1536`).

- [ ] **Step 5: Run `test_exp_v3_01_rebalanced.py` & `test_bekern_fsa.mjs`**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_exp_v3_01_rebalanced.py -v; node web/test_bekern_fsa.mjs`
Expected: 100% PASS.

- [ ] **Step 6: Commit Task 8**

```powershell
git add tmp-train/mvd/bekern_full.py tmp-train/mvd/uni_omr_v2.py tmp-train/mvd/train_uni_v2.py tmp-train/mvd/iter_recipe.py tmp-train/mvd/pretrain_ijepa_rism_v2.py tmp-train/mvd/uni_omr.py tmp-train/mvd/test_exp_v3_01_rebalanced.py web/worker.js
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(model): UniOMR-144M Two-Gear config, 1009 fused vocab, and per-row prefix/router parity"
```

---

### Task 9: Surgical Structured-Neuron & Orthogonal Procrustes Warm-Start Projector (`project_iter29_to_v3_140m.py`) + `Gate 0c` SSL Check

**Files:**
- Create: `tmp-train/mvd/project_iter29_to_v3_140m.py`, `tmp-train/mvd/test_project_iter29_to_v3_140m.py`
- Modify: `tmp-train/mvd/pretrain_ijepa_rism_v2.py` (auto `--no-cudnn` on Windows `multi_scale=True`, `return_pyramid=True, p2=p2`)

**Interfaces:**
- Consumes: `D:\tmp\iter29-milestones\step_004000_ema.pt` + `UniOMRv2Config.v3_rebalanced_140m()` (Task 8) + `ProseLayoutHead` weights (Task 4).
- Produces: `project_checkpoint(src_ckpt, prose_head_ckpt, out_ckpt) -> dict[str, float]` (Step-0 `cos_sim` telemetry); Step-0 `144M` `--pseudo-rkl-ref-ckpt` checkpoint.

- [ ] **Step 1: Write failing test asserting Step-0 `cos_sim >= 0.81` and exact structured-neuron / Procrustes invariants**

```python
def test_project_iter29_to_v3_140m_preserves_step0_subspaces():
    metrics = project_checkpoint(SRC_MOCK_199M, PROSE_HEAD_MOCK, OUT_MOCK_144M)
    assert metrics["pw_stage1_cos"] >= 0.85
    assert metrics["ca_procrustes_cos"] >= 0.85
    assert metrics["swiglu_topk_cos"] >= 0.81
    sd = torch.load(OUT_MOCK_144M, map_location="cpu")["model"]
    assert sd["decoder.layers.1.cross_attn.v_res_alpha"].item() == pytest.approx(-20.0)
    assert sd["encoder.register_tokens"].shape == (1, 8, 768)
    assert (sd["encoder.scale_id_emb.weight"] == 0).all()
```

- [ ] **Step 2: Run test to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_project_iter29_to_v3_140m.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `project_iter29_to_v3_140m.py` & `pretrain_ijepa_rism_v2.py` Windows `--no-cudnn` SSL fix**

Implement the exact projection contract from Spec §5.2.2:
1. 1-to-1 copy of 8 encoder global layers, router, `FourierCoordMLP`, embeddings (`747..749` initialized cleanly), `lm_head`s, `ModeGate`, `MTP-4`, plus `ProseLayoutHead` weights; `register_tokens` `[0:4]` + jittered `[4:8]`; zero-init `scale_id_emb` & `scale_id_coord_emb`.
2. Per-`GroupNorm(16)` Stage-2/3/4 expansion (`* sqrt(C_old/C_new)` `gn` rescale, `4×` `PixelUnshuffle` offsets in `p2_to_p3/p4`, `backbone.proj` `g*32:g*32+28`, zero-init `p2_proj`); Stage-1/2 `topk(||pw2[:, j]||_2 * ||pw1[j]||_2, k)` selection.
3. Pair-aligned `[0,1,2,3,8,9,10,11] -> [0..7]` decoder layers; cross-KV broadcast `0->(0,1), 3->(3,), 7->(4,6,7)`; per-pair Orthogonal Procrustes (`U @ Vh = svd(W_{2h} @ W_{2h+1}.T)` for `R_{k1}, R_{k2} ∈ O(32), R_{ks1}, R_{ks2} ∈ O(8), R_v ∈ O(64)` on `(1 - g_b) W_{V,b} + g_b W_{V,0}`) rotating head `2h+1` `K/V` and consumer `Q_{2h+1}`/`O_{:, 2h+1}` into head `2h`'s basis; `S[1].cross_attn.v_res_alpha = -20.0`; `DiffCrossAttn` `lambda_q1/k1` shift compensation + `(1 - lambda_init)` `o_proj` rescale; `SwiGLU` `topk(||w2[:, j]||_2 * sqrt(||w1[j]||_2 * ||w3[j]||_2), 1536)` + ridge/norm `w2` rescale.
4. Patch `pretrain_ijepa_rism_v2.py` (`--no-cudnn` auto on Windows `multi_scale=True`, `return_pyramid=True, p2=p2`, `verso_bleed=0.0`, `--disable-random-gram --vicreg-var-weight 1.0 --vicreg-cov-weight 0.04`).

- [ ] **Step 4: Run projection, verify Step-0 `cos_sim`, and execute `Gate 0c` (`2k`-step SFT lift check on 4080S, `0.00` Dec CU)**

Run:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/project_iter29_to_v3_140m.py --src D:\tmp\iter29-milestones\step_004000_ema.pt --out D:\tmp\v3_140m_step0.pt
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_project_iter29_to_v3_140m.py -v
```
Run `Gate 0c` (`pretrain_ijepa_rism_v2.py --init-from D:\tmp\v3_140m_step0.pt` + `2k`-step SFT compare on Local 4080S); promote SSL weights into `Step 0` iff `Gate 0c` yields net positive `suite31_hw` lift, else train directly from `D:\tmp\v3_140m_step0.pt` (recording outcome in `progress.md`).

- [ ] **Step 5: Commit Task 9**

```powershell
git add tmp-train/mvd/project_iter29_to_v3_140m.py tmp-train/mvd/test_project_iter29_to_v3_140m.py tmp-train/mvd/pretrain_ijepa_rism_v2.py progress.md
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "feat(warmstart): structured-neuron + Procrustes iter29->144M projector and Gate 0c SSL check"
```

---

### Task 10: 20-Step RTX 4080S Perf Gate, Two-Gear `144M` SFT+KD Flagship Run, Forensic Evals & `<= 90 MB` / `<= 155 MB` Edge Promotion

**Files:**
- Modify: `tmp-train/mvd/train_uni_v2.py` (`--perf-gate` telemetry), `tmp-train/mvd/iter_recipe.py` (`<= 2.24 MP` Two-Gear cap replacing `1280px` clamp, `del teacher_v1` at step `6,000`)
- Modify: `web/models/manifest.json`, `web/app.js`, `progress.md`, `todo.md`

**Interfaces:**
- Consumes: `D:\tmp\v3_140m_step0.pt` (Task 9), `VARIANCE.md v5` Two-Gear + `ProseLayoutHead` manifests (Tasks 4, 6, 7), `export_uni_v2_onnx.py` (Task 3), `eval_uni_northstar_infer.py`, `eval_northstar_runner.py` & `eval_uni_suite31.py` (Tasks 1–2, 5–6).
- Produces: Promoted `UniOMR-144M` checkpoint + `<= 90 MB` WebGPU INT4 (`~84.5 MB`) and `<= 155 MB` static INT8 NPU edge bundles deployed as `web/` default.

- [ ] **Step 1: Pass mandatory 20-step RTX 4080S perf & numerical parity gate (`optimize-training-perf`)**

Activate `.agents/skills/optimize-training-perf/SKILL.md`, add `--perf-gate` telemetry (logging step time, data-wait %, and peak VRAM over the 20 steps) to `train_uni_v2.py`, and run 20 steps with `--no-cudnn` + CUTLASS SDPA + `--grad-checkpoint` + `--max-mem-tokens 4096` + `<= 2.24 MP` Two-Gear cap + `--mixstyle-prob 0.0` + Gear-1 `iter29_s2` BF16 KD + Step-0 `144M` `--pseudo-rkl-ref-ckpt`:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py --preset v3_rebalanced_140m --bekern-full --fullpage-manifest <assembled_v5_manifest> --init-from D:\tmp\v3_140m_step0.pt --teacher-ckpt D:\tmp\iter29-milestones\step_004000_ema.pt --pseudo-rkl-ref-ckpt D:\tmp\v3_140m_step0.pt --no-cudnn --grad-checkpoint --max-mem-tokens 4096 --mixstyle-prob 0.0 --steps 20 --perf-gate
```
Expected: `GPU util >= 85%`, `data-wait <= 15%`, Windows peak `VRAM <= 13.8 GB` (`~8.65 GiB` measured target), zero NaN/grad-norm spikes.

- [ ] **Step 2: Launch `12k–18k`-step Two-Gear Pure SFT + WSD flagship run (`0.00` Dec Colab CU) & build late-WSD checkpoint soup**

Run full `12k–18k`-step Two-Gear SFT+KD on Local RTX 4080S (`del teacher_v1` at step `6,000`, `soft_mplm_weights`, `VARIANCE.md v5` manifest, `ProseLayoutHead` joint refresh), then average top late-WSD EMA checkpoints (`ov-15` souping) on CPU.

- [ ] **Step 3: Execute mandatory `learn-from-suite31` + `learn-from-northstar` + `ocr_regions` / `packet_splitter` forensic evaluations**

Run:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py --ckpt <souped_144m.pt> --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json --no-cudnn --bar-kv-rewind --two-gear
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py --ckpt <souped_144m.pt> --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json --pred-dir D:\tmp\northstar-eval-runs-v0.3\uni_omr_144m\preds --bar-kv-rewind --two-gear
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json --pred-dir D:\tmp\northstar-eval-runs-v0.3\uni_omr_144m\preds --system-name uni_omr_144m --no-strict-validate --out D:\tmp\northstar-eval-runs-v0.3\uni_omr_144m\report.json
```
Verify **all** final gates pass:
- `OMR-NorthStar v0.3`: **`NS >= 75–80+`**, **`24/24` NC (`0.0% NMHR`)**, **`CFR_max <= 5%`**
- `suite31_hw` (`90p`): **Printed `>= 0.96`**, **Handwritten `HW11v >= 0.85`**
- `Prose/OCR`: **`Recall >= 0.96`** (`IoU >= 0.5`), **`< 2%` page-number-as-composer confusion**
- Multi-part packet splitting: **`Split F1 >= 0.98`**, **`0%` multi-page part-count drift**
- `0` overfull-bar shifts or sibling visible rest injections.

- [ ] **Step 4: Export `<= 90 MB` WebGPU INT4 & `<= 155 MB` static INT8 NPU bundles, verify Safari/RAM/drift gates, and promote to WebUI default**

Run:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/export_uni_v2_onnx.py --ckpt <souped_144m.pt> --targets webgpu,npu --calibrate-head-temp --strip-bd3 --out-dir web\models\uni_omr_v3_144m
```
Verify: WebGPU INT4 bundle `<= 90 MB`, static NPU INT8 bundle `<= 155 MB`, peak single buffer `<= 72.0 MiB`, peak worker RAM `<= 260 MB` WebGPU / `<= 280 MB` NPU, `<= 0.5 pp` quantization drift, and update `web/models/manifest.json` and `web/app.js` (`DEFAULT_MODEL_KEY` / `MODEL_DIRS`) defaults + `progress.md` + `todo.md`.

- [ ] **Step 5: Commit Task 10 & push**

```powershell
git add tmp-train/mvd/train_uni_v2.py tmp-train/mvd/iter_recipe.py web/app.js web/models/manifest.json progress.md todo.md
git commit --author="Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>" -m "ship(uniomr-144m): promote Two-Gear 144M flagship (<=90MB WebGPU / <=155MB NPU) to WebUI default"
```
