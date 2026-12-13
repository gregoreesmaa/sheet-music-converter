# `bekern-full` Specification & Rollout Architecture

**Status:** **LIVE in production across `iter27–iter29` (`747`-token music vocab + `259`-token inline `ModeGate` UTF-8 byte mode = `1006` fused vocab in `tmp-train/mvd/bekern_full.py` + `mscz-rs@ac51588`, incl. `U+26A0`/`U+FFFD` Layer-3 strip); Phase 4 non-shifting append `747 → 750` (`1009` fused vocab) specified below.**  
**Target Models:** Current `UniOMR-v2` `pro200m` (`198.8M`, `1006` fused) → **Phase 4 Unified Two-Gear `UniOMR-144M`** (`v3_rebalanced_140m`, `~141M` deployed, `<= 90 MB` opset-19 W4A16 WebGPU / `<= 155 MB` opset-17 static INT8 NPU)  
**Downstream Serializer:** [`mscz-rs@ac51588`](https://github.com/gregoreesmaa/mscz-rs) (`bekern-full` → MusicXML 3.1 / MuseScore 4 `.mscz` + `web/wasm/mscz_wasm.wasm`)  
**Vocab-Safety Foundation:** [`tmp-train/mvd/uni_omr_v2.py`](../tmp-train/mvd/uni_omr_v2.py) · [`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](superpowers/specs/2026-12-13-practical-edge-omr-library-design.md)

> [!NOTE]
> **`BEKERN_V3_RFC.md` Superseded:** [`docs/BEKERN_V3_RFC.md`](BEKERN_V3_RFC.md) (`bekern-v3` token-ID reset) is superseded by the converged Final v14 specification: `UniOMR-144M` preserves `bekern-full` IDs `0..746` intact via a **non-shifting `747 → 750` append** paired with inline `ModeGate` UTF-8 spans (`+259` = `1009` fused vocab), `ProseLayoutHead` OCR-region flagging, and `BarAnchorMonitor` literal errata isolation.

---

## 1. Executive Summary & Design Goals

`bekern-full` extends UniOMR's single-stage full-page `bekern + <sys>` sequence format into a **4-layer, lossless, multi-instrument music notation representation** covering orchestral/chamber layouts, microtones, guitar tablature, percussion, overlapping expressive spanners, and vocal/choral/lead-sheet text — while strictly enforcing:

1. **Zero regression on handwritten manuscripts (`HWM = 48.72` on `iter29_s2 4k` vs. legacy `>= 24.83` floor)** and legacy `v1`/`v2a` benchmarks.
2. **Strict unified edge bundle budgets on `UniOMR-144M`:** **`<= 90 MB`** opset-19 W4A16 WebGPU (`~84.5 MB` OMR + `1.2 MB` `mscz_wasm.wasm`, `<= 72.0 MiB` Safari single buffer) and **`<= 155 MB`** opset-17 static INT8 NPU/CoreML/QNN (`strip_aux_heads(strip_bd3=True)` removes the `2.43M`-param `bd3_repair_head` from deployed inference exports).
3. **Zero vocab-expansion corruption (`747 → 750` non-shifting append):** `pad_id`, `bos_id`, `eos_id`, `sys_id`, `music_vocab_end` are persisted in `UniOMRv2Config`, and new Phase 4 tokens append strictly at `747..749` without shifting `265..746`.

### Hardened Mitigations Summary

| # | Failure Mode | Concrete Hardened Mitigation in `bekern-full` |
| :-: | :--- | :--- |
| **1** | **Unannotated-layer false-negative poisoning** (`HWM` regression when real HW lacks expressive/text GT) | Explicit `<schema:v1>` / `<schema:v2a>` / `<schema:full>` prefix + **unannotated-layer CE loss masking** (`layer_mask`). |
| **2** | **Hidden vocab-expansion offsets** (`v-4, v-3, v-2`) & prompt leakage | Explicit `pad_id`/`bos_id`/`eos_id`/`sys_id`/`music_vocab_end` in `UniOMRv2Config`; `747..749` non-shifting append with `LAYER_PROMPT_ONLY = -2` label-smoothing suppression on `747..748`. |
| **3** | **Inline lyric interleaving breaking rhythmic FSA & note alignment** | Lyrics relocated to end-of-system `<sys_lyr v=N>` blocks with explicit note-index anchors (`@i`) + `lyr-beg/mid/end/ext`. |
| **4** | **Text vocabulary bloat blowing edge memory budgets** | Physically separate **`ModeGate` dual head**: inline UTF-8 byte-level (`259` tokens, `+0.25–0.34 MB`) in fused transient-KV decoding. |
| **5** | **Hallucinated text / lyrics on noisy or handwritten scans** | **Confidence-gated text emission (`p >= 0.75`)** on `ModeGate` entry and spans + `U+26A0`/`U+FFFD` NFC normalization strip. |
| **6** | **MTP-4 speculative draft corruption across music↔text head switch** | **`MTP-4` explicitly disabled on mode-switch tokens** (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`, `<part_name>`, and span exits). |
| **7** | **BD3-LM block diffusion corrupting schema headers, `<prev_state>`, or text** | **`BD3-LM` masked strictly to `is_music_body`** (and omitted cleanly from deployed weights via `strip_aux_heads(strip_bd3=True)`). |
| **8** | **Overlapping slur / hairpin collision across polyphonic voices** | Lossless numbered spanners **`slur-1..4`** and **`hairpin-1..3`** with explicit open/close IDs. |
| **9** | **Alternating dual meters & multirest ambiguity** | 2-token alternating dual meters `time-A-B time-C-D` (`alt_meter_parity`) and disambiguated W3C `<multirest> multirest-N <closing_barline>` without inline `bar-rest`. |
| **10** | **Printed rhythmic errata shifting bar numbers or corrupting sibling staves** | Isolated numbered `actual_beats` measures (`MAX_DIVISIONS = MAX_AUTO_DIVISIONS = 8_168_160`) + `"printed_meter_mismatch"` flag. |

---

## 2. Schema Prefix, Unannotated-Layer Masking & Phase 4 `747 → 750` Append

Every target sequence begins with `<bos>` (optionally followed by a Phase 4 `<prev_state>...</prev_state>` carryover block) and a **schema prefix token** declaring ground-truth supervised layers:

| Schema Token | Layer Bitmask (`L0 L1 L2 L3`) | Meaning & Corpus Usage |
| :--- | :---: | :--- |
| `<schema:v1>` | `0 1 0 0` | Core legacy `bekern` notes/rhythms/clefs/keys/bars (real historical HW manuscripts without expressive/text GT). |
| `<schema:v2a>` | `0 1 1 0` | Core notation + Layer 2 expressive marks (augmented printed & clean synthetic corpora). |
| `<schema:full>` | `1 1 1 1` | Full 4-layer supervision (multi-part layout, extended Layer 1, lossless Layer 2, and Layer 3 text/lyrics/harmony). |

### Phase 4 Non-Shifting Append (`747 → 750` Music + `259` Byte = `1009` Fused Vocab)

`COMPAT_FULL_VOCAB_SIZES = {746, 747, 750}` appends three tokens at `747..749` without shifting IDs `265..746`:

| ID | Token | Layer Classification | Grammar & Training Contract |
| :-: | :--- | :--- | :--- |
| `747` | `<prev_state>` | **`LAYER_PROMPT_ONLY = -2`** | Input-only cross-page carryover delimiter; suppressed in `build_layer_ce_masks` (`active_vocab = False`, `logit_suppress_mask = True`, `target_mask = False`) so zero `0.05` label-smoothing mass leaks onto `747..748`. Excluded (`BF_FLAG_SPECIAL`) from `BekernFullGrammarState` & `BekernFullSyntaxFsa`. |
| `748` | `</prev_state>` | **`LAYER_PROMPT_ONLY = -2`** | Terminates the `<prev_state>` carryover prefix; decoder enters generation at step `0` after prefilling `[<bos>, <prev_state>, ...staff tail state...]`. |
| `749` | `<partial_bar>` | **`TOKEN_LAYER_ID = 0`** | Admitted at measure/system boundaries in `BekernFullGrammarState._allowed_normal_music`, handled cleanly in `step()` / `can_emit_eos()`, and included in `BF_BOUNDARY_STOP_SET` (`web/worker.js`). Triggers 3-part cross-page `@i` merge in `mscz-rs:stitch_pages_bekern`. |

- **Canonical `<prev_state>` Layout (`75%` carryover / `25%+` prefix-free):** `[<bos>, <prev_state>, ...per-staff tail state delimited strictly by <staff> (never <sys>)..., </prev_state>, <schema:full>, ...]`. In `format_prev_state_prefix`, `"<staff>"` is protected from `corrupt_prob` perturbation. All training losses/masks (`CE`, `MTP`, `BD3`, `tok_dropout`, `CASS`, `text_gate_loss`, `SysCountHead`, `SysYHead`, `teacher_v1` KD, `pseudo_struct_rkl`) apply **per-row** `close_prev_state_idx[b]` boundaries; at inference, `prefillPrevStateKv` advances `past_kvs`/`step_pos` only.
- **Non-Vocab `<score_meta>...</score_meta>` Wrapper:** Injected strictly post-decode by `web/worker.js` (never a neural vocab token). `prefillPrevStateKv`, `bekern_canon.py`, `bekern.rs`, `decode.rs`, `wasm.rs`, and `aggregateMeasureConfidence` strip/hoist leading `<score_meta>...</score_meta>` before `<sys>` splitting or neural `tokenToId` lookup.

---

## 3. Four-Layer Token Specification

### Layer 0 — Score Structure, Multi-Part, Cutaway & Navigation

| Category | Tokens / Syntax | Semantics |
| :--- | :--- | :--- |
| **Parts & Staves** | `<part>`, `<staff-def>`, `<group>`, `<part_name>` | Declares part boundaries, staff lines/clefs/sizing, brace/bracket/barline staff groups, and part names; preserved verbatim across reduced-staff cutaway systems via `align_cutaway_staves`. |
| **Transposition** | `<transpose> <dia> <chr>` | 3-token diatonic + chromatic transposition metadata (including mid-bar `<transpose>` switches). |
| **Measure Structure & Dual Meters** | `<pickup>`, `<multirest> multirest-N <closing_barline>`, `mrep-1/2/4`, `time-A-B time-C-D`, `<partial_bar>` | • **Disambiguated W3C Multirest:** Collapsed `<multirest> multirest-N <closing_barline>` emits **without** inline `bar-rest` so `decode.rs` unambiguously expands all `N` `<measure>` elements (`to_musicxml`), distinguishing legacy uncollapsed (`has inline bar-rest`) streams.<br>• **Alternating Dual Meters:** 2-token `time-A-B time-C-D` alternates `(m_offset % 2 == 0) ? A/B : C/D` with `alt_meter_parity` propagation across `<sys>` / `<prev_state>`. |
| **Instrument Switch & Navigation** | `<inst-change>`, `D.C.`, `D.S.`, `Segno`, `Coda`, `Fine` | Mid-score instrument change (`<other-direction>`) and jump/landmark markers. |

### Layer 1 — Core Notation, Microtones, Beams, Percussion, Tab & Cross-Staff

| Category | Tokens | Semantics |
| :--- | :--- | :--- |
| **Bounded Arbitrary Tuplets** | `tup-open A : N` (or legacy `tup-open A N`), `tup-close` | Bounded `1..24` atomic ratio tokens (`A, N ∈ "1".."24"`, never leading `"0"`) supporting nested/irrational tuplets. |
| **Microtones & Accidentals** | `q#`, `qb`, `3q#`, `3qb`, `a0`, `acc-caut`, `acc-paren` | Quarter-tone inflection, explicit natural, cautionary, and parenthesized courtesy accidentals. |
| **Chords, Stems & Beams** | `<chord>`, `stem-up`, `stem-down`, `beam-*` | Explicit chord-stacking delimiter, stem direction, and beam topology (`beam-start`, `beam-cont`, `beam-end`, `beam-hook-l`, `beam-hook-r`). |
| **Percussion & Noteheads** | `unpitched`, `nh-*` | Unpitched staff positions (`[grace] unpitched` & `<chord> unpitched` sorted identically in `bekern_canon.py` & `bekern.rs`) + noteheads (`nh-x`, `nh-diamond`, `nh-slash`, `nh-triangle`, `nh-circle-x`, `nh-square`). |
| **Guitar / Fretted Tab** | `str`, `fret`, `bend`, `hopo` | String index, fret number, pitch bend, and hammer-on / pull-off indicators (`allow_percussion_tab=True` in inference FSA). |
| **Grace & Cross-Staff** | `grace-slash`, `xstaff-1..16` | Explicit slashed/unslashed grace notes and canonical numeric cross-staff routing (`xstaff-N`). |

### Layer 2 — Lossless Expressive & Articulation Split

| Category | Tokens | Semantics |
| :--- | :--- | :--- |
| **Articulations & Ornaments** | `marcato`, `mordent`, `turn`, `tremolo` | Exact ornament/articulation identity. |
| **Octave & Pedal Spanners** | `15ma` (`15mb`), `pedal-sost`, `pedal-uc` | Two-octave shifts (`15ma`/`15mb`) alongside `8va`/`8vb`; sostenuto (`pedal-sost`) and una corda (`pedal-uc`). |
| **Arpeggios & Glissandi** | `arp-up`, `arp-down`, `arp-non`, `trill-line`, `gliss` | Directional/non-arpeggio roll marks, wavy trill extensions, and glissando lines. |
| **Numbered Overlapping Spanners** | `slur-1..4`, `hairpin-1..3` | Explicit spanner channel IDs so concurrent cross-voice slurs and wedges never collide. |
| **Phrasing & Technique** | `breath`, `caesura`, `fing-1..5`, `harmonics` | Breath marks, caesuras, fingerings, and harmonics. |

### Layer 3 — End-of-System Text, Lyrics, Harmony & Fused `ModeGate`

All natural-language / alphanumeric score text is isolated from the rhythmic stream and decoded inside a **fused transient-KV `ModeGate` dual head** (`logitsStride = 1006` / `1009`, `musicVocabSize = 747` / `750`, `259` UTF-8 byte tokens `[musicVocabSize .. musicVocabSize + 258]`):

- **Anchored End-of-System Blocks:** `<sys_lyr v=N>` (`@i` + `lyr-beg/mid/end/ext`), `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`, and `<part_name>`. `100%` Unicode NFC-normalized with corrupt `U+26A0` / `U+FFFD` stripped.
- **Confidence Gating (`p >= 0.75`) & `MTP-4` Guard:** Entering or continuing a Layer-3 span requires `ModeGate` probability `p >= 0.75`. `MTP-4` speculative drafting stops immediately on `MODE_SWITCH_TOKEN_IDS`; at the `kvMaxLen - staticDecT` ring tail (`4220` for `kv_buf_len = 4224, staticDecT = 4`), `Utf8ByteFsm` caps emission at a clean UTF-8 boundary and rewinds `step_pos = op + 1` before force-feeding `</text_span>`.
- **Customer OCR Boundary:** Inline UTF-8 spans make standalone `.mscz` testbench exports self-contained (`+0.25 MB`); full multilingual prose OCR is handled downstream using `UniOMR`'s 11-class `ProseLayoutHead` `ocr_regions[]` bounding boxes, `orientation_deg`, and musical anchors.

---

## 4. Literal Errata Isolation (`actual_beats` & `"printed_meter_mismatch"`)

When a physical or handwritten score contains a genuine rhythmic erratum (e.g., `3.5` or `4.5` beats in a `4/4` measure), `BarAnchorMonitor` (`MTP-4` bar-local KV rewind) and `mscz-rs@ac51588` preserve the literal printed notes rather than silently hallucinating repairs or shifting downstream measures:

1. **Exact Rational Tick Grid (`MAX_DIVISIONS = MAX_AUTO_DIVISIONS = 8_168_160`):** `decode.rs`, `Score::measure_windows()`, and `musicxml_import.rs` snap `actual` to `round(actual * 8_168_160) / 8_168_160` (`actual > 1e-6`), flushing un-barred trailing measures at `EOF` and excluding `bar-rest`-only sibling staves from masking `<schema:full>` underfilled measures.
2. **No Sibling Rest Injection & Zero Bar-Number Shift:** For `!pickup && |actual - barlen| > 1e-6`, `measure_barlens[m]` and `measure_windows` advance by exact `mlen = round(actual * divisions)`. **MusicXML 3.1** emits exact integer-tick `<forward><duration>{dur_ticks}</duration></forward>` alongside `<other-direction print-object="no">printed_meter_mismatch</other-direction>` (downgrading `xml-measure-sum` to `warning` only on flagged measures). **MuseScore `.mscx`** uses `mscx_snap_dyadic_128` (`D | 128`) with hidden trailing pads (`<visible>0</visible>`) across all non-empty voices `vi >= 0` (`0` `[2009]` incomplete-measure errors).
3. **Structured Diagnostics:** `flagged_measures[]` surfaces `{page_index, system_index, part_id, measure, actual_beats, expected_beats, confidence, flags: ["printed_meter_mismatch"], norm_bbox}` in `ScoreConversionResponse` JSON and WebUI overlays.
