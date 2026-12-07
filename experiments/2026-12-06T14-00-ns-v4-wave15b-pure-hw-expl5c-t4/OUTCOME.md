# Wave 15b Outcome — ALL-TIME RECORD Pure-HW `19c–21c` Landscape-Prioritized Pseudo-Label Harvest (`594` Pruned, `100%` Rust-Compiled, `65.0%` Landscape, `78.5%` Multi-Staff, `9/9` Genuine HW Eyeball PASS)

- **Experiment ID:** `2026-12-06T14-00-ns-v4-wave15b-pure-hw-expl5c-t4`
- **Kaggle Kernel:** `gregoreesmaa/omr-ns-v4-wave15b-pure-hw-expl5c-t4` (2× T4 FP16-only, `3.96h` / `237.62 min`)
- **Launcher Commit:** `d518b04` (`MIN_MTP_ACC = 0.0` fix for RLVR MTP-head drift; kept `MIN_MEAN_LOGPROB = -0.09` + all 15 strict anti-loop/layout/phantom-staff/printed-visual gates!)
- **Teacher:** `checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000200.pt` (`NS v0.3 = 57.11`, `24/24 NC PASS`, `CDR 80.34`, `CFR_HWM 20.0%`)
- **Input Pool:** `kaggle:gregoreesmaa/omr-ns-v4-wave15-pure-hw-input` (`4,000` strictly HW-tagged `19c–21c` pages, landscape-prioritized, strictly disjoint from Waves `10/11b/13/14a` and `Global EvalBlocklist`)
- **Status:** **`COMPLETED` & `PROMOTED`** (ALL-TIME RECORD pure-HW harvest — beats Wave 13's `480` by **`+114` pages / `+23.8%`**!)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/real_hw_pseudo_v4_wave15b_pure_hw_expl5c_t4/` (`33` files, `10/10` chunks)
- **Final Local Pruned Manifest:** `D:\tmp\real-hw-pseudolabels-v4-wave15b\manifest_wave15b_pruned.jsonl` (`594` rows, `0` missing images, `0` missing bekerns, **`layer_mask=14`** stamped on `594/594` for Layer-3 safety per `5f5ba4d`)

## Verification & Quality Gates

| Stage / Gate | Measured Result | Verdict |
|---|---|---|
| Raw Decode Yield (`10/10` chunks) | **`670 / 1,821` (`36.79%`)** (vs `0.11%` in v1 before `MIN_MTP_ACC=0.0` fix; beats Wave 13's `29.41%` by `+7.38 pp`!) | **ALL-TIME RECORD** |
| Local Path Rewrite (`image` + `bekerns`) | `670` rows, `0` missing images, `0 / 3,104` missing bekerns | **PASS** |
| `prune_bad_real_hw.py` Visual/Topology Gate | **`594 / 670` (`88.66%`)** kept (`76` rejected: `40` mono-labeled-multi, `30` grouping, `4` staves-mismatch, `3` blank, `1` unsplit spread) | **PASS** |
| Rust `assembly-serialize bekern-decode` Gate | **`594 / 594` (`100.00%`)** strict compile PASS | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows** (`594/594` PASS) | **PASS** |
| Layer-3 Safety (`5f5ba4d`) | **`layer_mask = 14`** on `594 / 594` (`100.0%`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` (`100%`) museum-grade genuine HW, `0/9` prints** (`D:\tmp\real-hw-pseudolabels-v4-wave15b\wave15b_contact_sheet.jpg`) | **PASS** |

## Composition Breakdown (`N = 594`)
- **Orientation:** **`386 / 594` (`65.0%`) LANDSCAPE** (directly attacking our #1 drag on `HWM` & `HW11_valid`!), `208` (`35.0%`) portrait.
- **Staff Complexity:** **`466 / 594` (`78.5%`) multi-staff (`>= 2` staves)**, **`275 / 594` (`46.3%`) `3–6` staves** (`1: 128`, `2: 191`, `3: 145`, `4: 78`, `5: 33`, `6: 19`).
- **Era (`VARIANCE.md` `19c–21c`):** **`100.0%` `19c–21c`** (`19c: 442 [74.4%]`, `20c_21c: 152 [25.6%]`, `<=18c: 0`, `unknown: 0`).
- **Archives (8 museum-grade European collections):** BLB Karlsruhe (`200`), SLUB Dresden (`172`), BSB Munich (`145`), ULB Darmstadt (`55`), ÖNB Vienna (`11`), e-manuscripta.ch (`6`), SBB Berlin (`3`), MDC Catalonia (`2`).

## Key Finding Confirmed
- **RLVR Teacher Harvesting (`MIN_MTP_ACC = 0.0`):** Because GRPO/RLVR updates only the main LM head, MTP speculative acceptance drifts below `0.93`. Setting `MIN_MTP_ACC = 0.0` while keeping `MIN_MEAN_LOGPROB = -0.09` + all 15 strict structural/anti-loop/printed-visual gates unlocked a **`334×` yield jump** (`0.11%` → `36.79%`) with **`100.00%` Rust compile pass rate (`594/594`)** and **`9/9` genuine HW eyeball purity**!
