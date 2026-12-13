> [!IMPORTANT]
> **[STATUS: SUPERSEDED BY 2026-12-13 PM HANDOFF]** — Retained solely as an immutable historical record. Do **not** execute tasks or use thresholds from this file. For the active project charter, architecture specification, and task-by-task plan, start from [`../goal.md`](../goal.md), [`superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](superpowers/specs/2026-12-13-practical-edge-omr-library-design.md), and [`superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md).

# RFC: `bekern-v3` Grammar & Vocabulary Migration (DEFERRED)

- **Status:** `DEFERRED` — scheduled strictly for a future fresh backbone/decoder reset (note: `EXP-Z0` closed with Arm A winning and Arm C `SigLIP2-SO400M-NaFlex` permanently discarded).
- **Pre-Reset Freeze Rule:** Do **NOT** modify `bekern_full.py` vocabulary IDs `0..746` or break backward compatibility with `iter19..25+` checkpoints before a fresh backbone/decoder reset. Zero-retrain backward-compatible wins (`<print new-system="yes"/>` on `<sys>` breaks and parser-side `<empty>` decoding) have already shipped in `mscz-rs` (`2f07c32`).

---

## 1. Motivation & Root Causes in `bekern-full` (v2)

While `bekern-full` (747-token vocab, Layers 0–3) unlocked full-page multi-staff OMR + lyrics/dynamics, four structural bottlenecks remain baked into the token grammar and cannot be cleanly fixed without a fresh decoder embedding/head reset:

1. **Positional `<staff>` Desynchronization:** `bekern-full` separates staves within a measure using positional `<staff>` delimiters. Dropping or duplicating a single `<staff>` token shifts every subsequent staff in that measure, forcing complex cutaway/DP repair heuristics in `mscz-rs/src/decode.rs`.
2. **Fragile Page-Global Layer-3 `@i` Anchors:** Layer-3 text/lyrics/tempo/chord-symbol spans attach via global event indices (`@0`, `@1`, …). Any single inserted/deleted note earlier on the page shifts every subsequent `@i`, causing cascading misalignment in `S_expr` and `S_expr_text`.
3. **Fragmented Text Character Encoding:** Layer-3 text currently relies on character-level or ad-hoc text token sequences separate from the music vocabulary, inflating sequence length (`max_len` pressure on vocal/lieder/choral pages) and causing OOV drops on non-Latin / accented scripts.
4. **Tick-Quantized Tuplet & Irreducibly Fractional Durations:** Nested/irrational tuplets (e.g. `7:4`, `11:8`, `13:8`) currently rely on `tup-open`/`tup-close` wrappers plus LCM `<divisions>` expansion, which can accumulate rounding drift across barlines.

---

## 2. Proposed `bekern-v3` Specification

### 2.1 Explicit Absolute Staff Tags (`<staff-1>` .. `<staff-16>`)
- Replace positional `<staff>` delimiters with explicit 1-based staff tags `<staff-1>` through `<staff-16>`.
- Cutaway/ossia/resting staves are naturally skipped without shifting staff indices; `decode.rs` maps `<staff-k>` directly to `PartInput[k-1]` in O(1) without heuristic DP realignment.

### 2.2 Measure-Local / Inline Layer-3 Anchors (Replacing `@i`)
- Eliminate page-global `@i` note indices entirely.
- Emit Layer-3 tokens (`<lyr>`, `<tempo>`, `<dir>`, `<harm>`, `<reh>`) **inline** at the exact cursor position (immediately following the note/chord they attach to, or at measure beat 0 for measure-scoped tempo/rehearsal marks).
- Localizes any note insertion/deletion error strictly to its own beat/measure — zero page-wide cascade.

### 2.3 Unified Music + Subword (BPE / Byte-Fallback) Vocabulary
- Partition the token ID space cleanly:
  - `0..1023`: Reserved structural + musical grammar tokens (`<pad>`, `<bos>`, `<eos>`, `<empty>`, `<schema:v3>`, `<staff-1..16>`, pitches, rationals, clefs, keys, meters, expressive marks).
  - `1024..4095`: 3,072-token multilingual BPE subword vocabulary with UTF-8 byte fallback (covering Latin, Cyrillic, Greek, CJK, RTL, and musical Italian/German/French directives with **0% OOV** and ~3× shorter Layer-3 token sequences).

### 2.4 Exact Rational Durations
- Represent written durations and tuplet scaling as exact reduced rationals (`dur-1/4`, `dur-3/8`, `tuplet-p/q`, or explicit `r:num/den` fallback) with exact rational arithmetic (`num/den` `u64` fractions) in `mscz-rs` prior to MusicXML `<divisions>` emission.
- Guarantees zero tick-quantization drift across arbitrary nested tuplets and multi-bar ties.

---

## 3. Migration & Verification Gate (Paired with Future Fresh Backbone/Decoder Reset)

1. **Dual-Schema Support in `mscz-rs`:** Retain 100% backward compatibility for `<schema:v1>`, `<schema:v2a>`, and `<schema:full>` alongside the new `<schema:v3>` encoder/decoder; verify 100% round-trip parity (`Note F1 == 1.0`, `S_struct == 1.0`, `S_expr == 1.0`) on the full `mscz-rs` parity suite + `ds0001`/`ds0037`/`ds0409`.
2. **Corpus Re-Tokenization:** Re-encode all verified commercial-clean manifests with `<schema:v3>` and pass `audit_hw_variance.py --strict` (0 OOV, 0 Vault-60 leakage).
3. **Training Trigger:** Launch `bekern-v3` **only** when initializing a fresh decoder/backbone reset. Promote only if `NorthStar-Vault-60` (`eval_vault60_blind.py`, both guarded and `--raw-decode`) strictly beats the `bekern-full` champion.
