# Experiment Outcome: `2026-12-05T18-00-ns-v4-wave14a-consensus-t4` (`Wave 14a`)

- **Verdict:** **PROMOTE (with Eyeball QA Note)** — First full Dual-Teacher Consensus `real_hw_pseudo` run on Kaggle 2× T4 FP16 (`429.92 min` / `7.17h`, `~8.5h / 30.0h` weekly quota remaining). Decoded **`1,446`** common unseen `20c_21c` pages in parallel across GPU 0 (`checkpoints/iter25_s2/milestones/step_004000_ema.pt`, SFT EMA) and GPU 1 (`checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000200.pt`, RLVR `24/24` NC PASS), then filtered locally with Rust-backed `tmp-train/mvd/pseudo_consensus_filter.py` (`5f5ba4d`, `layer_mask=14`), yielding **`69` (`4.77%`) ultra-high-precision `100% 20c_21c` multi-staff consensus pages** (`0` missing images/bekerns, **`0` offending `validate_bekern_full_gt_rows`**).

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Teachers (2× T4 FP16 parallel) | GPU 0: `iter25_s2 step_004000_ema.pt` (SFT EMA) × GPU 1: `EXP-L5b step_000200.pt` (RLVR) |
| Input pool | `1,500` unseen `20c_21c` pages from `D:\tmp\wave14_consensus_input_5000.jsonl` (`gregoreesmaa/omr-ns-v4-wave14a-consensus-input`) |
| Runtime / GPU burn | `429.92 min` (`7.17h`), `~8.5h / 30.0h` weekly Kaggle T4 quota remaining |
| Decoded common pairs | `1,446` (`pred_teacher_a: 1,446`, `pred_teacher_b: 1,447`) |
| 5-Gate Consensus Yield (`5f5ba4d`) | **`69 / 1,446` (`4.77%`)** (`gate2_low_note_f1: 979`, `gate2_low_tok_lcs: 733`, `gate3_low_r_meter: 717/711`, `gate3_rep_loop: 574/555`, `gate3_stave_mismatch: 306`, `gate3_phantom_staff: 136/56`, `gate1_rust_fail: 71/55`) |
| Schema & Integrity | `layer_mask=14` (`69/69`), `era="20c_21c"` (`69/69`), `0` missing images/bekerns, **`validate_bekern_full_gt_rows`: `0` offending** |
| Tier mix (`69`, `100%` multi-staff) | `T5_vocal_ensemble: 33 (47.8%)`, `T2_piano_grand: 27 (39.1%)`, `T6_orchestral_chamber: 9 (13.0%)` |

## Visual Eyeball QA (`D:\tmp\real-hw-pseudolabels-v4-wave14a\wave14a_eyeball_contact_sheet.jpg`)

- **Layout Quality:** **`9/9 PASS`** (`0` covers, `0` blanks, `0` double-spreads).
- **Source Mix Note:** **`3/9` genuine 20c–21c handwritten manuscripts** (green-ink + blue-pen notes, 3-staff brown-ink MS, 4-staff pencil+blue-pen orchestral MS) + **`6/9` vintage 20c engraved archival prints** from upstream `wave14_consensus_input_5000.jsonl`. Recommend tagging or splitting prints vs pure HW before mixing into pure `real_hw` quotas (all 69 are ultra-clean `layer_mask=14` dual-teacher consensus archival scores).

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/real_hw_pseudo_v4_wave14a_consensus_t4/` (`pred_teacher_a.jsonl`, `pred_teacher_b.jsonl`)
- **Local Consensus Manifest (ready for Agent 3):** `D:\tmp\real-hw-pseudolabels-v4-wave14a\manifest_wave14a_consensus_local.jsonl` (`69` rows, `0` missing images/bekerns, `layer_mask=14`, `0` offending `validate_bekern_full_gt_rows`)
- **Local Summary:** `D:\tmp\real-hw-pseudolabels-v4-wave14a\wave14a_local_consensus_summary.json`
