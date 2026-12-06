# Experiment: `2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe` (`EXP-V3-09`)

**Title:** From-Scratch Representation — `bekern-v3` Self-Synchronizing Grammar + Measure-Local BPE Layer-3  
**Experiment ID:** `2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe` (`EXP-V3-09`)  
**Status:** `PLANNED (QUEUED)`  
**DAG Dependencies:** `depends_on: []` *(CPU prep — `bekern-v3` encoder/decoder PR in `mscz-rs` + `bekern_full.py` + `iter26` re-tokenization — can start immediately; matched 4k A100 proxy queues for Colab A100 once PR & parity tests pass)*  
**Baseline Commit SHAs:**
- `sheet-music-converter`: `5607901` (`master`)
- `mscz-rs`: `82643c0` (`main`)

---

## Summary & Hypothesis

**Single Variable Tested:** Upgrade the target token representation from `bekern-full` (`v2`, 747-token vocab `0..746` + separate 259-byte UTF-8 text codec, positional `<staff>` delimiters, and fragile system-end `@0..@255` note-index anchors) to **`bekern-v3`** (`<schema:v3>`, per `docs/BEKERN_V3_RFC.md`), introducing three coupled grammar upgrades tested strictly in a from-scratch decoder reset:

1. **Explicit Indexed Staff Tags (`<staff-1>`..`<staff-16>`):** Replaces positional `<staff>` delimiters so a single dropped or duplicated staff delimiter can no longer shift every subsequent staff in 4–24-staff scores (eliminating cascading multi-staff desynchronization and reducing `CFR_T5`).
2. **Measure-Local Inline Layer-3 Text Spans:** Replaces page-/system-end `@i` note-index anchors with inline Layer-3 spans (`<lyr>`, `<tempo>`, `<dir>`, `<harm>`, `<reh>`, `<fb>`) emitted at the exact local beat/note cursor — directly targeting the catastrophic lyric alignment collapse in `bekern-full` (`lyr F1 = 0.013`, `4,792` predicted lyrics vs `49` hits).
3. **Subword/BPE (or UTF-8-Automaton-Masked) Layer-3 Text + Expressive Additions:** Replaces raw byte-level Layer-3 text with a unified multilingual BPE + UTF-8 byte-fallback vocabulary (`1024..4095`, ~3× shorter Layer-3 token sequences, zero diacritic stripping / 0% OOV), alongside explicit `pedal-open`/`pedal-close` and `volta-3+` tokens.

**Why It Should Help:** In `bekern-full`, a single note insertion/deletion early in a system shifts every downstream `@i` anchor, destroying lyric/text alignment (`S_expr_text ~ 0.32`, `lyr F1 = 0.013`), while byte-level text inflates sequence length toward `max_len` on vocal/lieder/choral scores and positional `<staff>` breaks multi-staff orchestral pages. Making the grammar self-synchronizing at the staff and measure-local beat level while compressing Layer-3 text via BPE should simultaneously cut mean sequence length by `>= 15%`, jump `S_expr_text` by `>= +0.15` (`lyr F1 >= 0.25`), reduce `CFR_T5` by `>= 5 pp`, and lift end-to-end MusicXML `NorthStar v0.3` by `>= +2.5`.

**Matched Baseline:** From-scratch 4,000-step Colab A100 control arm trained on the exact same `iter26` images (`43,722` strict `VARIANCE.md v4` rows), identical architecture, optimizer, and hyperparameters, using `bekern-full` (`v2`, `<schema:full>`) targets. Both arms decode through `mscz-rs` (`assembly-serialize bekern2musicxml`) to MusicXML for strictly apples-to-apples **OMR-NorthStar v0.3 (`261p`, `24/24` NC)** and **`suite31_hw` (`90p`)** evaluation.

---

## Quick Links

- **Execution Plan & Commands:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Grammar RFC:** [`docs/BEKERN_V3_RFC.md`](../../docs/BEKERN_V3_RFC.md)
- **Current `v2` Reference:** [`tmp-train/mvd/bekern_full.py`](../../tmp-train/mvd/bekern_full.py), `C:\Users\grego\projects\mscz-rs\src\bekern.rs`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe.json`
  - Treatment checkpoints (`bekern-v3`): `checkpoints/exp_v3_09_bekern_v3_self_sync_bpe/`
  - Control checkpoints (`bekern-full` 4k from-scratch): `checkpoints/exp_v3_09_control_bekern_full/`
  - Re-encoded `bekern-v3` manifest: `datasets/iter26_delta_shards/uni_fullpage_iter26_bekern_v3_colab.jsonl`
  - Evals: `evals/exp_v3_09_northstar_v03.json`, `evals/exp_v3_09_suite31_hw.json`
