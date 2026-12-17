# Experiment Plan: `iter36` — `UniOMR-144M` `32k` SFT + `600`-step Auto-RLVR (`7.61×` Real-HW GOLD, `760`-Vocab, Gear-2 Co-Train, Anti-Hallucination & `iter36` Catalog)

- **Slug:** `2026-12-17T07-45-iter36-uniomr-144m-32k-v7-4336gold-4080s`
- **Git Commit:** `master 6ebe4f6`
- **Hardware:** Local RTX 4080 SUPER (`16 GB` WDDM, `$0 / 0.00 CU` — strictly `EU_LOCAL_ONLY` in Estonia for Tier-2 Art. 4 datasets; `301.79` Colab CU untouched for Jan 2027 H100 bursts)
- **Warm-Start Checkpoint:** `D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt` (`NS = 64.02`, `Tier-W = 68.55 ATH`, `CDR = 82.74 ATH`, `RWP = 81.64 / 6.33% CFR ATH`, `ALS CFR = 0.00%`, `24/24 NC PASS`, `750 -> 760` surgical Phase-5 vocab expansion; `iter35_16k_ema` also preserved on HF Private Hub as our clean Tier-1 base checkpoint)
- **Output Directory:** `D:\tmp\uniomr-144m-iter36`
- **Manifest (`72,989` verified rows, `0` eval leaks):** `D:\tmp\uni_fullpage_v3_140m_v7_iter36_final.jsonl`
  - **`real_hw_gold`:** `570 -> 4,336` (**`7.61×`**): `845` Tier-1 Clean (`570` base + `239` `ScoreStroke` `MIT` + `21` `OSSQ-OMR` 4-staff SQ autographs + `15` newly aligned 19c/20c GOLD) + `3,491` Tier-2 `EU_LOCAL_ONLY` (`1,488` `MusiCorpus v1.0` + `1,874` `Meertens MTC` 20c HW + `129` `MUSCIMA++ v2.0` 21c HW) + `612` `PRAIG/SMB` EU-PD `pre_engraved` (minus `8` CCARH ARR rows).
- **Symbolic JIT Catalog (`54,652` unique commercial-clean works):** `D:\tmp\symbolic_score_catalog_iter36.jsonl` (`5,901` `8+`-stave orchestral, `6,338` percussion, `4,581` pedal, `965` TAB, `797` multirest, `615` slash, `199` cutaway, `thesession <= 3.0%`).
- **Deficits JSON:** `D:\tmp\iter35_16k_northstar_deficits.json` (pinned LilyPond worker + `1k`-step hot-reload).

## Key `iter36` Upgrades Over `iter35`
1. **7.61× Real-HW GOLD Expansion (`570 -> 4,336`):** Directly unblocks the `HWM` plateau (`48.77` at `iter35_16k`).
2. **Phase-5 `760`-Vocab (`750 -> 760`):** `pedal-start/stop/change`, `<staff-hidden>`, `clef-G-2-15ma`, `clef-F-4-8va`, `<slash-start/stop>`, `tuning-guitar-std/lute-ren`.
3. **Lyrics-Free OMR (`Always-OCR`) + Unobservable `<transpose>` Stripping:** Enforced unconditionally from step 0.
4. **Two-Gear `scale_id=1` Co-Training (`--gear2-cotrain-prob 0.25`)**: Enables Gear-2 band decoding on dense `8+`-stave pages without distribution shift.
5. **Anti-Hallucination Stack:** Corrupted-prefix self-correction (`--prefix-corrupt-prob 0.20`), Token-Level Unlikelihood Loss (`--unlikelihood-weight 0.15`), Anchor 2D Visual Grounding & Coverage Loss (`--visual-grounding-loss-weight 0.05`), `<part_name>` dropout (`--part-name-drop-prob 0.15`), and hardened RLVR verifier (`--auto-post-sft-rlvr` 600 steps, `lr=1.5e-5`, `temp=0.85`, Adaptive `kl_beta`/`temp`, Dense PRM).
6. **Differentiable & Online HPO:** `--learnable-task-weights` (`[-0.5, 1.5]`), `--learnable-router-blend`, `--lr-coupled-ema`, `--reg-cooldown-decay`, `OnlineHPO` (`buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob`), `VisualGroupDRO` checkpoint persistence.

## Milestone Evaluation Cadence & Success Criteria (`OMR-NorthStar v0.3` ONLY)
- **Checkpoints & NorthStar v0.3 evals every `4k` steps** (`4k`, `8k`, `12k`, `16k`, `20k`, `24k`, `28k`, `32k` + `600`-step auto-RLVR), running the mandatory 6-scout `learn-from-northstar` forensic loop + `post_ckpt_hpo.py` at each milestone.
- **Target at `4k`:** `HWM >= 56.0`, `NS >= 68.0`, `24/24` NC PASS.
- **Target at `12k–16k`:** `HWM >= 65.0`, `NS >= 74.0`, `CDR >= 87.0`, `RWP >= 86.0`, `24/24` NC PASS.
- **Target at `32k + RLVR`:** `HWM >= 72.0+`, `NS >= 78.0+`, `CFR_max <= 5.0%`, `24/24` NC PASS.
