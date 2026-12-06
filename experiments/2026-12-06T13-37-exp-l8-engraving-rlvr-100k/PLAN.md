# PLAN — `EXP-L8-Engraving-RLVR-100k` (Custom-Engraving Unlabeled RLVR Scale-Up)

- **Experiment ID:** `2026-12-06T13-37-exp-l8-engraving-rlvr-100k`
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: ["EXP-L6b"]`
  - Eligible to launch as soon as `EXP-L6b` (and its paired `EXP-L5c` comparison on `iter26b_s2 4k` EMA) completes and declares the winning RLVR recipe (`RLVR-Next` vs. `v23` baseline hyperparameters) + base checkpoint.
- **Git Commit at Plan Creation:** `5f5ba4d` (`master`)
- **Governance & Standards:** `VARIANCE.md` v5 (`10D` Hypercube + §6.1 commercial allowlist & `Global EvalBlocklist`), `.agents/skills/running-an-experiment/SKILL.md`, `.agents/skills/optimize-training-perf/SKILL.md`, `.agents/skills/cloud-colab/SKILL.md`, `.agents/skills/cloud-huggingface/SKILL.md`.

---

## 1. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (40 GB / 80 GB, BF16 native)** — `H100 -> A100` ONLY (`0` L4 fallback; `T4` forbidden due to BF16/VRAM constraints).
- **Rationale:**
  - `RLVR-Next` (`G=4` rollouts × `MVSC` 4-view encoding + `DensePRM` + `ppo_epochs=2` over `max_mem_tokens=6144`, `max_len=1536`) requires `>= 28–36 GB` peak VRAM with `--grad-checkpoint --bf16`, exceeding our local RTX 4080 SUPER 16 GB WDDM ceiling (`13.8 GB`).
  - Empirical `EXP-L6-Unified` timing on Colab A100: `400` steps completes in **`~2.5–3.2 h`** (`~28–38` Colab CU), well inside a single session with automatic HF checkpointing and resume.
  - **400-Step Hard Cap (Empirically Locked across 4/4 RLVR runs: `EXP-L1`, `EXP-L2b`, `EXP-L3`, `EXP-L5/L5b`, `EXP-L6-Unified`):** All prior RLVR runs peaked at step `200–400` and regressed or drifted beyond `400`. We lock `--max-steps 400`, evaluating both `step_000200_ema.pt` and `step_000400_ema.pt` (plus RAW sanity check) on `NorthStar v0.3` (`261p`) + `suite31_hw` (`90p`).
- **Pre-Launch 20-Step Perf Gate (MANDATORY — `.agents/skills/optimize-training-perf/SKILL.md`):**
  - Before committing to the full 400-step run, run a 20-step perf + parity check on the target Colab A100 confirming:
    - `GPU util >= 85%`, `data-wait <= 15%` (streaming sharded `.tar` / local `/content` SSD cache, zero per-step HF network stalls).
    - Peak VRAM `<= 36 GB` (on A100-40GB) with zero OOM/allocator thrash, finite `pg_loss` / `kl_loss` / `grad_norm`, `nonfinite_grad_skips == 0`, and `MVSC` Rust `assembly-serialize` compile gate active (`compile_ok > 0`).
    - Record measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM in this `PLAN.md` immediately upon launch.

---

## 2. Identifiers for Follow-Up Queries

*(Populate live Colab session ID and commit SHA on launch; keep zero secrets in git.)*

- **Colab CLI (`.\.venv\Scripts\colab.exe`):**
  - Session name: `exp-l8-engraving-slot1` *(or hot-swapped warm A100 session)*
  - Remote workdir: `/content/exp_l8_engraving_rlvr_100k/`
  - Remote log path: `/content/exp_l8_engraving_rlvr_100k/train.log`
  - Status check command:
    ```powershell
    .\.venv\Scripts\colab.exe exec --session exp-l8-engraving-slot1 "tail -n 40 /content/exp_l8_engraving_rlvr_100k/train.log; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"
    ```
- **Local Staging & Eval Dirs (`D:\tmp\` — zero bytes on `C:`):**
  - Staging spec & builder: `D:\tmp\colab-exp-l8-engraving\`
  - Local milestone mirror: `D:\tmp\exp-l8-engraving-milestones\`
  - NorthStar v0.3 eval output: `D:\tmp\northstar-eval-runs-v0.3\exp_l8_engraving_{200,400}_ema\`
  - `suite31_hw` eval output: `D:\tmp\uni-omr-suite31-ood\exp_l8_engraving_{200,400}_ema\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`, dataset repo):**
  - Run ledger: `runs/2026-12-06T13-37-exp-l8-engraving-rlvr-100k.json`
  - Balanced unlabeled engraving shards: `datasets/rlvr/rlvr_engraving_100k/`
  - Rolling & milestone checkpoints: `checkpoints/exp_l8_engraving_rlvr_100k/` (`latest.pt`, `latest_ema.pt`, `step_000200.pt`, `step_000200_ema.pt`, `step_000400.pt`, `step_000400_ema.pt`)
  - Eval JSONs:
    - `evals/2026-12-06T13-37-exp-l8-engraving-rlvr-100k_northstar_v03.json`
    - `evals/2026-12-06T13-37-exp-l8-engraving-rlvr-100k_suite31_hw.json`

---

## 3. Required Training & Eval Data (Sourcing, House-Balancing & Hygiene)

### 3.1 Verified On-Disk Seed Pool (`44,496` Pruned `pre_engraved` Archival Plates)

Already pruned for music-only content (zero covers, blank pages, blank staves, unsplit double spreads, or non-commercial licenses) on `D:\tmp\`:

- **Exact Local Manifest Path:** `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl` (`85,417,705` bytes, **`44,496` verified rows**, `domain="pre_engraved"`), derived from the 250k music-only prune (`D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl`, `210,222 / 250,314` kept).
- **Measured Source/Fleet Breakdown (on disk 2026-12-06):**
  - `polona_pl`: `26,265` · `internet_archive`: `5,347` · `mzk_czech_hw`: `4,820` · `wikimedia_commons`: `4,191` · `alvin_se`: `2,212` · `ub_frankfurt`: `955` · `wienbibliothek`: `309` · `mdc_catalonia`: `139` · `blb_karlsruhe`: `131` · `rism_sbb`: `44` · `rism_onb`: `34` · `ulb_darmstadt`: `22` (plus minor fleets).
- **Measured Era Breakdown:** `20c_21c`: `28,527` (`64.1%`) · `19c`: `12,643` (`28.4%`) · `<=18c`: `3,031` (`6.8%`) · `unknown`: `295` (`0.66%` — well below `VARIANCE.md` `<= 5%` cap).
- **Measured License Breakdown:** `PDM-1.0`: `41,884` · `CC0-1.0`: `2,253` · `CC-BY-4.0`: `1` · **`unk`: `358` (MUST be filtered out or verified against commercial PD allowlist prior to packing — ZERO unknown-license rows allowed per `VARIANCE.md §6.1`!)**.

### 3.2 Scale-Up to `<= 100k` Custom-Engraved Plates & House-Balancing Strategy

1. **Seed + Commercial-Clean Expansion (`44,138` allowlisted seed → up to `100,000` custom engravings):**
   - Harvest additional verified commercial-clean PD (`PDM-1.0` / `CC0-1.0` / `CC-BY-4.0`, composer death `<= 1950` or pre-1928 US PD / EU PD) plates from Internet Archive / IMSLP PD mirrors, Wikimedia Commons, Polona, SLUB, BSB, ÖNB, SBB, LoC Performing Arts, and Mutopia/DeepScoresV2-permissive pools targeting engraving houses that MuseScore/Verovio/LilyPond cannot replicate:
     - **Target Engraving Houses / Styles:** Breitkopf & Härtel, Edition Peters, Durand & Cie, G. Ricordi, B. Schott's Söhne, Boosey & Hawkes, G. Schirmer, Universal Edition (PD pre-1928), Novello, Polona (Gebethner & Wolff / PWM-PD), Russian/Belaieff/Jurgenson plates, Dover/historic vocal-piano & orchestral pocket scores, and vintage jazz/lead-sheet/hymnal engravers.
   - **House-Balancing Cap (CRITICAL — Anti-Polona Monopoly):**
     - Raw `megacorp_archival_prints_music_only.jsonl` is `59.0%` `polona_pl` (`26,265 / 44,496`).
     - Cap **every single engraving house / source style to `~3,000–6,000` pages** (and `<= 10%` of the packed unlabeled corpus), with per-work cap `<= 25` pages and per-composer cap `<= 15%` (`VARIANCE.md §5.1`).
     - Stratify across staff-count tiers (`T1_solo` through `T6_large_band_orch`), orientations (portrait + landscape), and eras (`<=18c`, `19c`, `early_20c_1900_1959`).
   - **Staging & Sharding:** Pack the house-balanced pool into `~2.5–3.0 GiB` `.tar` shards (`datasets/rlvr/rlvr_engraving_100k/rlvr_engraving_100k_shard_00..NN.tar`, `10,000` pages/shard, JPEG `q ∈ [78, 92]`, `max_width <= 2480`) with SHA-256 checksums logged in `runs/2026-12-06T13-37-exp-l8-engraving-rlvr-100k.json`. (If the 100k expansion harvest is still streaming when `EXP-L6b` finishes, Phase 1 launches immediately on a house-balanced `20k–40k` shard subset drawn from the verified `44,138` seed pool so GPU slots never sit idle.)

### 3.3 Labeled Anchor Curriculum + Hard Negative Controls (`>= 5%`)

To prevent handwritten forgetting (`HWM` regression) or blank-page hallucination (`NMHR > 0%`) during engraving-heavy RLVR, the unlabeled engraving stream (`--unlabeled-frac 0.35`, or tuned `0.30–0.40` per `EXP-L6b` findings) is paired with:
- **Labeled Anchor Curriculum (`65%` of prompts, `--hw-curriculum`):**
  - `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` (real-HW GOLD + `hw_sim` + printed + hard `neg_control`).
  - `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` (`bekern-full` expressive `hw_sim`).
  - **Hard `neg_control` floor (`>= 5%` of total prompts, `10%` inside `--hw-curriculum`):** Includes blank staves, archival prose/title/cover pages, lined/grid notebooks, chord-diagram-only sheets, and unreadable glare/blur pages (`bekerns=[]`, `layer_mask=15`, `50/50` clean/photo; `DensePRM` and `expr-preserve` strictly bypassed `= 0.0` on NC).

### 3.4 Mandatory Hygiene & Zero-Leakage Gates (`[P0]`)

- **License Allowlist (`VARIANCE.md §6.1`):** Strictly `PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`. Hard-exclude `358` `unk`-license rows, BnF Gallica (`debussy-omr`), `cvc-muscima`, `openewld` (unless death `<= 1950`), `DoReMi`, and any `©`/`All Rights Reserved` 20c works.
- **Zero Eval Overlap (`Global EvalBlocklist` + Perceptual Dedup):** Filter every candidate page against `NorthStar v0.3` (`261p`, incl. `ALS`/`CDR`/`RWP`/`HWM`), `suite31_hw` (`45p`), `Vault-60`, `gate20`, and `mozart-k458` via normalized `(composer, title)` blocklist AND perceptual `dHash`/`pHash` Hamming distance `<= 6`. Assert `eval_overlap == 0`.
- **Visual Music-Only QA:** Run `prune_megacorp_music_only.py` + `12/12` random visual eyeball contact sheet (`rlvr_engraving_100k_eyeball.jpg`) before uploading shards to HF.

### 3.5 Base Checkpoint (`--init-from`)

- Inherited directly from the winning `EXP-L5c` / `EXP-L6b` outcome on `iter26b_s2 4k` EMA (`checkpoints/iter26b_s2/milestones/step_004000_ema.pt`, or the winning `EXP-L6b` checkpoint if warm-chaining proves superior in `EXP-L6b/OUTCOME.md`, anchored to frozen `--ref-ckpt` SFT/EMA reference).

---

## 4. Exact Launch Command & Hyperparameters

Inherits the verified `RLVR-Next` stack from `tmp-train/mvd/train_grpo_rlvr.py` at commit `5f5ba4d` (incorporating `DAPO`, `DensePRM` with fixed `BekernFullGrammarState`, `MVSC` 4-view self-consistency + Rust `assembly-serialize` compile gate, real `_EXPR_L23_TOKENS` `expr-preserve`, `c606d77` structural guards [`within_sys_staff_ok`, `tie_consistency_ok`, `chord_no_dup_pitch_ok`], and `412002f` `<pickup>` meter exemption + `<=25%` spam guard). If `EXP-L6b` vs. `EXP-L5c` identifies a strictly better hyperparameter delta (e.g., `kl_beta` or `unlabeled_frac`), update the exact flag below and commit before launch.

```bash
python3 -u tmp-train/mvd/train_grpo_rlvr.py \
  --init-from /content/exp_l8_engraving_rlvr_100k/init.pt \
  --manifest /content/exp_l8_engraving_rlvr_100k/labeled_curriculum_with_nc.jsonl \
  --unlabeled-hw-manifest /content/exp_l8_engraving_rlvr_100k/rlvr_engraving_100k_balanced.jsonl \
  --out-dir /content/exp_l8_engraving_rlvr_100k/ckpts \
  --preset iter15_pro200m \
  --bekern-full \
  --aniso-patch-merger \
  --max-mem-tokens 6144 \
  --max-len 1536 \
  --verifier-version v23 \
  --enable-v23-struct-rewards \
  --dr-grpo \
  --zero-var-skip \
  --zero-var-retries 1 \
  --ppo-epochs 2 \
  --loss-norm token \
  --kl-token-mean \
  --clip-low 0.20 \
  --clip-high 0.28 \
  --stratified-temps 0.6,0.8,1.0,1.2 \
  --dense-prm \
  --dense-prm-alpha 0.35 \
  --unlabeled-multiview \
  --unlabeled-compile-gate \
  --expr-preserve-weight 0.25 \
  --hw-curriculum \
  --photo-aug-prob 0.50 \
  --unlabeled-frac 0.35 \
  --group-size 4 \
  --temperature 0.85 \
  --top-p 0.95 \
  --kl-beta 0.05 \
  --lr 4e-6 \
  --warmup-steps 20 \
  --min-lr-ratio 0.10 \
  --ema-decay 0.995 \
  --grad-accum 2 \
  --batch-size 1 \
  --max-width 1024 \
  --max-height 1536 \
  --bf16 \
  --grad-checkpoint \
  --max-steps 400 \
  --save-every 200 \
  --save-every-minutes 5.0 \
  --log-every 10 \
  --seed 42
```

*Note on `neg_control` floor:* `--hw-curriculum` samples `10%` NC on labeled steps (`65% × 10% = 6.5%` effective NC prompts overall, strictly satisfying the **`>= 5%` hard `neg_control`** requirement).

---

## 5. 5-Minute Checkpointing & Ephemeral-VM HF Auto-Resume Plan (MANDATORY)

1. **Atomic Local Rolling Checkpoints (`--save-every-minutes 5.0`):**
   - `train_grpo_rlvr.py` writes `latest.pt` + `latest_ema.pt` atomically (`*.tmp` → `os.replace`) every `5.0` minutes, plus milestone snapshots `step_000200{,_ema}.pt` and `step_000400{,_ema}.pt`.
2. **Background HF Private Hub Sync Daemon (`checkpoints/exp_l8_engraving_rlvr_100k/`):**
   - The Colab wrapper script runs a background sync thread pushing `latest.pt`, `latest_ema.pt`, `train.log`, and `runs/2026-12-06T13-37-exp-l8-engraving-rlvr-100k.json` to `gregoreesmaa/sheet-music-converter-omr` every `10` minutes, plus an immediate push on `step_000200`, `step_000400`, and `SIGTERM`/exit trap.
3. **Zero-Intervention Auto-Resume on Preemption:**
   - On startup, the Colab launcher checks HF `checkpoints/exp_l8_engraving_rlvr_100k/latest.pt`. If present and `step < 400`, it downloads `latest.pt` (and `latest_ema.pt`) and appends:
     ```bash
     --resume-from /content/exp_l8_engraving_rlvr_100k/ckpts/latest.pt \
     --ref-ckpt /content/exp_l8_engraving_rlvr_100k/init.pt
     ```
     preserving exact frozen-reference KL anchoring (`ref_ckpt = init.pt`), optimizer momentum, EMA weights, and step counter.
4. **Mandatory Early Health Check-In (Minute 3–5):**
   - Inspect live logs & `nvidia-smi` at minute 3–5 to verify BF16 active, `GPU util >= 85%`, finite `pg`/`kl`/`grad`, `zvar < 0.35`, `compile_ok` active, and first 5-minute rolling checkpoint written.

---

## 6. Evaluation Protocol & Hard Decision Tree

### 6.1 Strict Benchmark Protocol (Apples-to-Apples)

Evaluate BOTH `step_000200_ema.pt` and `step_000400_ema.pt` (plus RAW check at peak step) locally on RTX 4080 SUPER using our locked v0.3 protocol (`--max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn`):
1. **OMR-NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1):** Assert `rust_pages == non_nc_pages` (`0` Python fallback), `0` missing NC files, and record `NS`, `delta_engraver`, `Tier-W`, `M_geom`, `ALS` (+CFR), `CDR` (+CFR), `RWP` (+CFR), `HWM` (+CFR), `S_expr_music`, `S_expr_text`, `dropped_system`, `med_wFPP`, `NUPR`, and `NC PASS (24/24, 0.0% NMHR)`.
2. **`suite31_hw` (`90p`: 31 printed + 14 real HW, clean & photo):** Record `PR clean/photo`, `HW11_valid clean/photo`, `HW14 clean/photo`, `All42_valid clean/photo`, and `DecOK%`.

### 6.2 Hard Decision Tree (`PROMOTE` / `ITERATE` / `DISCARD`)

Let `BASE` denote the inherited pre-`EXP-L8` baseline checkpoint (`iter26b_s2 4k` EMA: `NS = 54.17`, `delta_engraver = 32.02`, `ALS = 89.65`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16 / 30.0% CFR`; or the winning `EXP-L6b` checkpoint if chained):

- **`PROMOTE` (All 4 Hard Gates MUST Pass):**
  1. **`delta_engraver` Breakthrough:** `NorthStar v0.3` **`delta_engraver` drops by `>= 5.0` pts** relative to `32.02` (**`delta_engraver <= 27.02`**).
  2. **Engraved / Printed Stratum Gains:** Net improvement on **`ALS` / `CDR` / `RWP`** (at least 2 of 3 improve with `>= +1.0` Q or `>= -2.0 pp` CFR, and no printed stratum drops `> 0.5` Q) AND overall `NS v0.3 > BASE.NS`.
  3. **Zero Negative-Control Regression:** Strict **`24/24 NC PASS` (`0.0% NMHR`)** and `0/0` truncations / `no_eos`.
  4. **Zero `HWM` Regression:** **`HWM >= BASE.HWM - 0.5`** AND **`CFR_HWM <= BASE.CFR_HWM`** (and `suite31_hw` `HW11v_clean/photo` within `<= 0.5 pp` of `BASE`).
  - *Action on `PROMOTE`:* Promote winning checkpoint to WebUI default (if it beats the live champion `NS` / `Tier-W`), stage the house-balanced engraving corpus as a permanent RLVR shard for `iter27` Joint SFT+RLVR, and run `.agents/skills/learn-from-northstar/SKILL.md` + `learn-from-suite31` forensics.

- **`ITERATE` (Partial Signal — Automatically Queue Follow-Up in DAG):**
  - `delta_engraver` improves by `2.0–4.9` pts (`27.03..30.02`) OR `ALS`/`CDR`/`RWP` improve cleanly (`>= +1.0` Q) **but** one secondary gate misses (e.g., `HWM` dips `0.5–1.5` pts due to `--unlabeled-frac 0.35` crowding out HW prompts, or `1/24` NC slips due to archival title-page bleed).
  - *Action on `ITERATE`:* Run 6-scout `learn-from-northstar` forensics on the worst engraving-delta & HWM pages, then immediately queue `EXP-L8b` (`depends_on: ["EXP-L8-Engraving-RLVR-100k"]`) adjusting `--unlabeled-frac` (e.g. `0.25` engraving + `0.15` pure-HW dual-stream), tightening hard archival-cover `neg_control`, or rebalancing underrepresented engraving houses.

- **`DISCARD` (Hard Kill — Stop & Log Cleanly):**
  - `delta_engraver` improves `< 2.0` pts (`> 30.02`) AND `ALS`/`CDR`/`RWP` fail to improve over `BASE`; **OR** `HWM` regresses `> 2.0` pts / `CFR_HWM` worsens `>= +5.0 pp`; **OR** `NC PASS < 23/24` (`NMHR > 4.2%`); **OR** `S_expr_text` collapses `> 0.05` despite `--expr-preserve-weight 0.25`.
  - *Action on `DISCARD`:* Close `OUTCOME.md` as `DISCARD`, stop/delete ephemeral Colab VM immediately, and redirect engraving generalization into supervised `pre_engraved` GOLD/pseudo-label distillation (`Wave 12+`) rather than pure unlabeled engraving RLVR.
