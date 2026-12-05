# UniOMR — Unified Full-Page Optical Music Recognition

**Code:** [`tmp-train/mvd/uni_omr.py`](../tmp-train/mvd/uni_omr.py) · **RLVR-Next:** [`tmp-train/mvd/train_grpo_rlvr.py`](../tmp-train/mvd/train_grpo_rlvr.py) · **Evaluator:** [`tmp-train/mvd/eval_uni_suite31.py`](../tmp-train/mvd/eval_uni_suite31.py) · **FSA Grammar:** [`tmp-train/mvd/grammar.py`](../tmp-train/mvd/grammar.py)

`UniOMR` is a single-stage, dynamic-resolution encoder–decoder OMR model that reads single-system strips and full pages natively — **with zero Stage-1 staff detector or system cropper** — and outputs `bekern` tokens separated by `<sys>`. Its compact core runs directly in the browser via **WebGPU** (current WebUI default `EXP-L3 step_000400.pt`: **`1.28 s` encode / `75.6 tok/s` decode**, `0` OOM).

---

## 1. Architecture (`43.5M` Core)

```text
Input RGB (B, 3, H, W)  [arbitrary aspect ratio, e.g. 256×1024 strip or 1280×960 full page]
   │
   ▼
DynamicConvBackbone (stride '4x8' anisotropic, GroupNorm + SiLU, stages 64→128→256→512 → d=384)
   │  └─ Early-layer MixStyle2d (p=0.3 on stages 1–2; 0 extra params, 0% inference cost)
   ▼
InkTokenRouter (local 31×31 high-pass ink prior + 2-layer conv saliency head, BCE supervised)
   │  ├─ Dynamic top-k selection in row-major order (min_keep=0.12 .. max_keep=0.25 in Iter 6)
   │  └─ Pools discarded background into n_bg_summary=4 learned summary tokens
   ▼
SparseTransformerEncoder (4 layers, d_model=384, n_heads=6, SwiGLU, RMSNorm)
   │  ├─ RoPE2D on native (y, x) coordinates
   │  └─ Normalized [0, 1] 2D sinusoidal pos2d (projected via zero-init pos2d_proj, added pre & post)
   │  └─ [Training-only] UVFlowHead (u, v, valid) dewarping aux head (0% inference cost)
   ▼
UniTransformerDecoder (6 layers, d_model=384, n_heads=6, RoPE1D + cross-attn, SwiGLU, RMSNorm)
   │  ├─ Shared lm_head over bekern vocab + <sys> (182 tokens)
   │  └─ MTP-4 heads (3 lightweight residual MTPHead projections for offsets +2, +3, +4)
   ▼
bekern + <sys> sequence  ──▶  assembly-serialize  ──▶  MusicXML 3.1 / MuseScore 4 (.mscz)
```

| Footprint | Precision | Size |
| :--- | :---: | :---: |
| Core inference weights (`backbone + router + encoder + decoder + MTP-4`) | FP32 | `~174 MB` |
| Quantized (browser / desktop) | **INT8** | **`43.5 MB`** |
| Quantized (old-device browser WASM/WebGPU) | **INT4** | **`21.7 MB`** |

---

## 2. Training & Decoding Stack

### 2.1 SFT & Decoding Core
- **CASS (Curriculum/Confidence-Aware Scheduled Sampling) + Token Dropout (`tok_dropout=0.15`):** Combats teacher-forcing exposure bias on long multi-system sequences while forcing visual grounding over language-model hallucination.
- **SWAD / Checkpoint Souping & Policy EMA:** Averages checkpoints / maintains exponential moving averages for flatter minima and OOD stability.
- **Formal `PrefixState` FSA Grammar (`--use-grammar`):** Constrains decoding to structurally valid `bekern` sequences with clean state resets on `<sys>`.
- **MTP-4 Self-Speculative Decoding (`--use-mtp-spec`):** Drafts up to 4 tokens per forward pass using `mtp_heads` with exact greedy/FSA parity.
- **SDPA Kernel Selection (`CUTLASS EFFICIENT_ATTENTION` vs cuDNN trap):** Under dynamic routing + multi-scale full pages + variable sequence lengths, cuDNN 9.10 SDPA recompiles a new CPU execution plan (`~640 ms/shape`) on every `(mem, T)` shape change — causing a **`49×` slowdown**. Explicitly prioritizing `SDPBackend.EFFICIENT_ATTENTION` (CUTLASS) with `MATH` fallback eliminates the stall completely.
- **In-Browser WebGPU Deployment:** `EXP-L3 step_000400.pt` (current WebUI default) runs end-to-end in WebGPU at **`1.28 s` encode / `75.6 tok/s` decode (`0` OOM)**.

### 2.2 RLVR-Next Post-Training Stack (`train_grpo_rlvr.py`)
- **Dr. GRPO (`v23`) + DAPO Asymmetric Clipping (`0.20/0.28`):** Unbiased group-relative policy optimization with decoupled lower/upper clip bounds, multi-epoch updates (`--ppo-epochs`), token-level loss normalization (`--loss-norm token`), and **Policy EMA**.
- **DensePRM:** Per-bar and per-system process rewards providing dense structural and musical credit assignment across full pages.
- **MVSC (Multi-View Symbolic Self-Consistency):** 4-view symbolic self-consistency reward over unlabeled archival manuscripts (`rlvr_megacorp_unlabeled_10k.tar`), enabling post-training gains without paired ground truth.

---

## 3. Measured Benchmarks

### 3.1 Current Champions & SFT Baselines (OMR-NorthStar v0.3 & `suite31_hw`)

| Checkpoint | Role / Recipe | NorthStar `NS` | `M_geom` | `Tier-W` | `CDR` | `RWP` | `ALS` | `HWM` (`CFR`) | `NC` Pass (`NMHR`) | `suite31_hw` Printed (`C/P`) | `suite31_hw` `HW11_valid` (`C/P`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EXP-L5b step_000200.pt`** | **All-Time `24/24`-NC Champion** (`v23` Dr. GRPO on `iter25_s2 6k`) | `55.06` | **`69.91`** | `65.10` | **`79.95`** | **`79.26`** | **`89.75`** | `41.99` (`25.0%`) | **`24/24` (`0.0%`)** | — | `0.5252` / **`0.4658`** (`100%/100%` DecOK) |
| **`EXP-L3 step_000400.pt`** | **Current WebUI Default** (WebGPU `1.28 s` enc / `75.6 tok/s` dec, `0` OOM) | **`55.77`** | — | — | — | — | — | **`42.27` (`15.0%`)** | — | **`0.9739` / `0.9477`** | `0.5212` / `0.4368` |
| **`iter25_s2 4k` EMA** | **Best SFT Baseline** (`0.00%` CFR on 43 ALS pages) | `54.18` | — | — | — | — | `89.53` | — | — | — | **`0.5425`** / `0.4570` |
| **`iter25_s2 6k` EMA** | SFT Base for `EXP-L5b` | — | — | **`65.51`** | — | — | — | — | — | — | — |

**`EXP-L5b step_000200.pt` detailed OMR-NorthStar v0.3 axes:**
- `S_note = 0.8550` · `S_struct = 0.9021` · `S_expr_music = 0.8044` · `20c_21c = 64.74` · `median_wFPP = 16.50` · `M_geom = 69.91` (all-time record) · `24/24` NC PASS (`0.0% NMHR`).

### 3.2 Public Hugging Face Datasets (`Open Sheet Music Archive` — `20,000` Pages)

Published in Parquet + native `Image()` format alongside companion repos `mscz-rs`, `hw-score-sim`, `doc-photo-degrade`, and `omr-northstar`:

| Dataset | Pages | Contents |
| :--- | :---: | :--- |
| **[`gregoreesmaa/archival-handwritten-music-10k`](https://huggingface.co/datasets/gregoreesmaa/archival-handwritten-music-10k)** | `10,000` | Real 18c–21c archival handwritten music manuscripts |
| **[`gregoreesmaa/vintage-engraved-music-5k`](https://huggingface.co/datasets/gregoreesmaa/vintage-engraved-music-5k)** | `5,000` | Vintage engraved music plates |
| **[`gregoreesmaa/synthetic-handwritten-music-5k`](https://huggingface.co/datasets/gregoreesmaa/synthetic-handwritten-music-5k)** | `5,000` | Paired `image` + `bekern` synthetic handwritten scores |

### 3.3 Historical Progression Archive (Early Iter 1–6)

Early single-stage bootstrap milestones (`eval_summary.json` / `suite31_hw` legacy 182-vocab core):

| Iter | Key Change | Printed Clean Note F1 | Printed Photo Note F1 | HW Clean Note F1 | HW Photo Note F1 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **2-Stage** | Best 2-Stage (`Arm C` + `exp2B`) | 0.7482 | 0.6949 | 0.0568 | 0.0387 |
| **Iter 5** | `1024px` full pages + `tok_dropout=0.15` (`FSA + MTP-4`) | 0.2863 | 0.0407 | 0.0255 | 0.0077 |
| **Iter 6** | `4×8` stride, high-pass BCE router, `MixStyle`, normalized `pos2d`, `1280px` | 0.7014 | 0.7213 | 0.0101 | 0.0023 |

---

## 4. Historical Forensic Lessons (Early Iter 5 & Iter 6)

Following the [`learn-from-suite31`](../.agents/skills/learn-from-suite31/SKILL.md) eyeball + CPU-ablation protocol uncovered five concrete root causes:

1. **Router Inversion & `max_keep_ratio=0.25` Cap:**
   - In Iter 5, raw `1 - luma` inverted on dark phone borders and shadows (stealing routed tokens away from interior ink). Replacing it with a `31×31` local high-pass ink map + BCE saliency supervision fixed border theft in Iter 6.
   - However, Iter 6's tight `max_keep_ratio=0.25` cap starves dense multi-staff pages (4–7 staves, dense piano, crowded historical HW), dropping interior ink tokens on clean high-density prints.
2. **`128×` `pos2d` Frequency Aliasing:**
   - Scaling normalized `[0, 1]` coordinates by `128.0` in `_sinusoidal_pos2d` aliases high-frequency sinusoidal channels across dense pages and height/aspect shifts, degrading vertical pitch disambiguation on tall/multi-staff systems.
3. **Clean-vs-Photo Paradox (`0.7213` Photo > `0.7014` Clean) & Dark-Border Augmentation:**
   - Iter 6 scores *higher* on real phone photos than clean white renders (`0.7213` vs `0.7014`) because training leaned heavily on degraded/bordered framing; dark-border and clean-margin augmentation must be balanced so clean white pages and bordered photos sit in the same visual distribution.
4. **`grammar.py` `CHORD` Loop Bug:**
   - Under OOD historical handwriting, a loophole in `PrefixState` allowed infinite `CHORD` repetition loops (`sys=1`, hitting `max_len=3072`, causing `bekern-decode-rc-1` and `35.7%` HW `DecOK`). Tightening `PrefixState` chord-loop bounds eliminates runaway hangs.
5. **`80.8%` `hw-sim-v03` Barline Corruption & Real-HW Starvation:**
   - Forensic inspection of synthetic handwritten training pages (`hw-sim-v03`) revealed **`80.8%` barline corruption** (broken/misaligned barlines vs ground-truth `bekern`), teaching the model to hallucinate barlines and collapse on real historical manuscripts (`0.0101` HW Clean / `0.0023` HW Photo despite `0.7772` synthetic HW strip val Tok F1).

---

## 5. Future `~20M` Distilled Browser Student

Once `UniOMR` clears `>= 0.90` Strict Note F1 across both printed and handwritten `suite31_hw`:
- **Knowledge distillation** (sequence-level + logit KD + MTP-4 heads) into a **`~20M`-parameter student** (`d_model=256`, `4` enc / `4` dec layers).
- **Target browser footprint:** **`~10 MB` INT4 / `~20 MB` INT8** in ONNX / WebGPU / WASM — instant cold-start download and real-time full-page OMR on older laptops and mobile browsers.

---

## 6. Historical Archive: Iter 16 Plan (2026-11-30)

**Scope decision.** Iter 16 = *Iter 15 recipe + fixes* on the legacy 265-vocab `iter15_pro200m` preset
(`tmp-train/mvd/iter_recipe.py`, recipe `iter16a`). bekern-full (746 vocab, 4 layers) is **not** trained now (-> Iter 17):
* learn64: HW vocab is fine (OOV = 0; TokF1 0.758) but ordering collapses (LCS 0.290, NoteF1 0.209; ~85% of HW loss is
  TokF1->LCS; printed has no waterfall; `canonical_tok_lcs - raw_tok_lcs < 0.02` => not a header-spelling issue).
  A bigger label vocabulary does not address ordering/attachment; it adds a new head + labels with no evidence it helps.
* A cold/re-initialised head forfeits the warm start (cold full-page start diverged at ~12k in Iter 15; Iter 11 lesson).
* One-variable-at-a-time: this run isolates the ordering-signal changes below.

**Warm start (recommended).** `--init-from` Iter 15 64k EMA (printed 0.94 already; saves ~16k steps) with 24k steps
(Iter 15: 64k bought ~+0.02 HW over 16k-44k). Fallback if 8k gate fails on regressions: `D:\tmp\iter15_stage1_best_init.pt`
(strip warmup, stage `s1_strip`, 4k). Ordering-damage from the 64k weights is the risk the 8k/16k gates measure.

| Change | Targets | Cost / risk | Status |
|---|---|---|---|
| `--struct-token-loss-weight 2.0` (CE x2 on `<sys>`, `<staff>`, `bar*`) | system/measure anchors -> ordering | one flag, default 1.0 bit-identical, low | **implemented** (+tests) |
| CASS (scheduled-sampling-style, model preds in context) from 20% not 35% | exposure bias on long scrambled seqs | flag only, low | in recipe |
| bar-clean real-HW strips kept at 15% (mixed 0.85) + `v4_hw70` stratification | dense HW ordering signal, full-page for cross-system | low (same as Iter 15 local stage 2) | in recipe |
| `bekern_canon` labels (I1 regrouping of voices/chords) | removes label-order ambiguity (a *cause* of unlearnable ordering) | low: full-page manifest wired via `build_iter16_manifest.py`; strips opt-in via `--canonicalize-strips` (default `False` for compat; recommended `True` for `iter16b`) | **implemented** (`UniStripDataset` + `train_uni_v2.py` + tests) |
| Remixed HW manifest: compose ~84 Debussy pages (P0), grow RISM pseudo 792 -> 2-3k (P1), bar-clean `hw-sim` (P2) | archival rows recycled ~353x -> memorisation | data work (other tracks); HW weight held constant late | pending data |
| KD on HW rows (`--kd-hw-scale 0.5`, Iter14 teacher is ahead on HW 0.265 vs 0.21) | HW ordering via better teacher | medium: teacher noise on real HW; A/B arm only | `--set kd-hw-scale=0.5` |
| System/measure-level ordering loss (permutation-aware / per-measure LCS reward), sequence-level RL repair | direct ordering objective | high effort, speculative | Iter 17 |
| Eval-side: EOS/length control, truncation + rest-bar flags + opt-in active decode guards (`--suppress-early-eos`, `--all-rest-gate`, default OFF) | `clara`/`k421` early stop & `aloha-oe` all-rest margin hallucinations | harness (`decode_flags.py` + `eval_uni_suite31.py` + `eval_uni_northstar_infer.py`) | **implemented** (post-hoc flags + opt-in active guards + tests) |

Smoke ablation (CPU, `test_iter_infra.py`): with weight 2.0 the share of CE mass on anchor tokens rises >1.3x on a
synthetic batch; this validates the plumbing only, **not** an accuracy gain (needs the 8k/16k gates).

**Gates** (`tmp-train/mvd/iter_gates.py`, suite31_hw EMA milestone, strict Note F1; backtest: Iter 15's own 16k eval
(HW 0.158) trips STOP):

| Step | STOP if | WARN if |
|---|---|---|
| 8k | printed_clean < 0.92 or HW clean < 0.20 or decode_ok < 0.99 or loss diverges (<-1 / NaN) | HW LCS < 0.30, HW hr outside 0.7-1.3, fullpage-HW val SER rising |
| 16k | printed < 0.935, HW clean < 0.26, HW LCS < 0.38, divergence | TokF1-LCS gap > 0.40, all45 < 0.74, HW photo < 0.24 |
| 24k | HW clean < 0.32 (=> recipe, not steps, is the limit) | printed < 0.94, all45 < 0.78 |

STOP => halt (`STOP.flag`), iterate; do not burn to 64k. Goal (all45 >= 0.90, NS >= 90) is far; gates only decide continue/iterate.

**Tooling (all generic, no iter-specific constants; 38 CPU tests in `test_iter_infra.py`).**
* Local 4080S: `scripts/run-iter-local.ps1 --recipe iter16a --stage s2_full --out-dir D:\tmp\iter16a_s2 --init-from <ckpt>
  --teacher-ckpt <iter14> --input fullpage-manifest=<m.jsonl> --stop-flag D:\tmp\iter16a-evals\STOP.flag`
  -> NCHW, `--no-cudnn`, B=1, 1280 px (<14 GB), refuses if GPU busy, auto-resume, `TRAINING.pid`, halts on STOP.flag.
* Colab: `tmp-train/mvd/run_colab_iter.py --tag iter16a_s2 --stage s2_full --init-hf-path <HF ckpt> --data-shard hf=subdir
  [--prune-loop]` -> bundle = `git archive HEAD tmp-train/mvd` (dirty tree refused), uploads <= 25 MB only, HF `latest/` restore
  on the VM (`colab_remote_train.py`), one session (lock), GPUs tried sequentially, `--channels-last` stripped.
* HF prune: `hf_prune.py --apply --loop 600` (orphaned LFS versions; dry-run default; refuses if HEAD lists no LFS files).
* Eval: `watch_milestones.py --run-tag ... --hf-prefix ... --gates iter16a` (suite31 + NorthStar) now waits for a free GPU,
  holds `gpu-eval.lock`, and writes `STOP.flag`; `iter_eval_hook.py` is the suite31-only/local-dir variant. Never concurrent with training.

