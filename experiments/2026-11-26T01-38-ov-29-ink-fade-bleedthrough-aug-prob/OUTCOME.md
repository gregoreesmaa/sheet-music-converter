# Outcome — `2026-11-26T01-38-ov-29-ink-fade-bleedthrough-aug-prob`

- **Status:** `COMPLETED`
- **Verdict:** **`DISCARD`** *(Keep current default `aug_prob=0.75` for Iter 16b/17. Hypothesis that `aug_prob=0.55` is Pareto-optimal is falsified — `arm_b_prob_055` scored worst on both `proxy_val` and `suite31_hw`. More fundamentally, the 600-step scratch proxy with un-warmed `GPUEmaShadow(0.995)` is severely under-trained (`val_ser ~ 0.98`, Strict Note F1 `0.012–0.019`) and visually insensitive (`stress_ce_delta < 7e-5`; `hw_clean == hw_photo` bit-identical on arms A & C), so arm deltas are within early-training noise.)*
- **Completed At (UTC):** `2026-11-30T17:44:26Z` (script started `2026-11-30T15:28:14Z`; queue wrapper started `15:17:01Z` with 2 transient Colab L4 `503 Service Unavailable` retries)
- **Platform / GPU:** Google Colab `NVIDIA L4` (`24 GB`, Ada `cc=8.9`, `torch=2.14.1+cu130`, native BF16) — verified **stopped** (`colab stop -s ov-29` → `Session terminated`, exit `0`)
- **Elapsed Wall-Clock:** `8,172.42 s` (`136.2 min` script runtime: `3,721 s` train + `4,406 s` eval; `8,853.27 s` = `147.6 min` total session) vs `35 min` estimate
- **Baseline / Init:** Scratch `UniOMRv2Net(UniOMRv2Config.small_45m(grad_checkpoint=True))` (`41,356,299` params, `seed=42`, `lr=3e-4`, `B=2 × ga=4 = 8`, `600` steps/arm, `dim=1280`, `max_seq_len=1536`, `GPUEmaShadow(decay=0.995)`)
- **HF Artifacts (`gregoreesmaa/sheet-music-converter-omr`, `dataset`):**
  - Eval JSON: `evals/2026-11-26T01-38-ov-29-ink-fade-bleedthrough-aug-prob.json`
  - Run Ledger: `runs/2026-11-26T01-38-ov-29-ink-fade-bleedthrough-aug-prob.json`
- **Local Log:** `D:\tmp\queue-resume\2026-11-26T01-38-ov-29-ink-fade-bleedthrough-aug-prob.log`

---

## Measured Results (`600` scratch steps/arm on `iter10_5_proxy_2k`, evaluated on `proxy_val` 64p + `suite31_hw` 45p × 2 domains = 90p)

### 1. `suite31_hw` OOD Benchmark (45 pieces: 31 printed + 14 real HW, `clean` & `photo`, `decode_ok_rate = 1.0` on all arms)

| Arm (`aug_prob`) | PR Clean Tok / Note F1 | PR Photo Tok / Note F1 | HW Clean Tok / Note F1 | HW Photo Tok / Note F1 | All45 Clean Tok / Note F1 | All45 Photo Tok / Note F1 | Composite `0.5*(C+P)` Tok / Note F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_prob_030` (`0.30`) | `0.1167` / **`0.0182`** | **`0.1205`** / **`0.0189`** | `0.0856` / **`0.0153`** | `0.0856` / **`0.0153`** | `0.1070` / **`0.0173`** | **`0.1096`** / **`0.0178`** | `0.1083` / **`0.0175`** |
| `arm_b_prob_055` (`0.55`) | `0.1106` / `0.0121` | `0.1114` / `0.0122` | `0.0901` / `0.0135` | `0.0991` / `0.0131` | `0.1042` / `0.0125` | `0.1076` / `0.0124` | `0.1059` / `0.0125` |
| `arm_c_prob_075` (`0.75`, default) | **`0.1199`** / `0.0156` | `0.1095` / `0.0119` | **`0.1054`** / `0.0147` | **`0.1054`** / `0.0147` | **`0.1154`** / `0.0153` | `0.1082` / `0.0128` | **`0.1118`** / `0.0140` |

*Pitch / Rhythm Token F1 on `all45_clean` / `all45_photo`: `0.30` = `0.1251/0.1121` (C), `0.1218/0.1134` (P); `0.55` = `0.1048/0.1051` (C), `0.1017/0.1033` (P); `0.75` = **`0.1326`**/`0.1092` (C), **`0.1256`**/`0.1081` (P).*

### 2. `proxy_val` (64 held-out pages) — Clean vs Archival Fade+Bleed Stress Test

| Arm (`aug_prob`) | Clean CE ↓ | Clean Tok F1 ↑ | Clean SER ↓ | Stress CE ↓ | Stress Tok F1 ↑ | `stress_ce_delta` | `sys_count_exact` (C / S) | Train / Eval Secs | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_prob_030` (`0.30`) | `1.531913` | **`0.131111`** | **`0.975739`** | `1.531854` | **`0.132815`** | `-0.000059` | `0.1094` / `0.1094` | `1240.7` / `1255.2` | `8.537 GB` |
| `arm_b_prob_055` (`0.55`) | `1.533077` | `0.124275` | `0.982852` | `1.533140` | `0.127131` | `+0.000063` | `0.1094` / `0.1094` | `1239.6` / `1568.5` | `8.540 GB` |
| `arm_c_prob_075` (`0.75`) | **`1.527587`** | `0.131090` | `0.976374` | **`1.527521`** | `0.131489` | `-0.000066` | `0.1094` / `0.1094` | `1240.7` / `1582.4` | `8.536 GB` |

---

## Scrutiny & Anomaly Check

1. **Coverage & Platform Hygiene:** All `64/64` `proxy_val` samples and `45/45` `suite31_hw` pieces (`90` pages) scored across all 3 arms with `decode_ok_rate = 1.0`, zero NaNs/OOMs, identical `seed=42`, identical `600` steps, and identical `8.54 GB` peak VRAM. Colab session `ov-29` confirmed terminated (`exit_code=0`). (Note: `decode_ok_rate` here uses the legacy scorer without the newer truncation guard.)
2. **CONFOUND #1 — Severe 600-Step Scratch Under-Training & Visual Insensitivity (CRITICAL):**
   - Training `small_45m` from scratch for `600` steps (`4,800` samples = `2.4` epochs) leaves all 3 arms near the LM-prior floor: `val_ce_loss ≈ 1.528–1.533`, `val_ser ≈ 0.976–0.983`, `val_sys_count_exact = 0.1094` (`7/64`, identical across all arms and splits), and `suite31_hw` Strict Note F1 = **`0.012–0.019`** (~1.5% Note F1 vs Iter-15's `0.713–0.715`).
   - **Direct proof of visual insensitivity:** Applying the heavy deterministic archival stress transform (45% iron-gall fade + 16% mirrored verso bleed-through + yellowed mottle) shifted `val_ce_loss` by `< 7e-5` (`-5.9e-5` / `+6.3e-5` / `-6.6e-5`), and both `arm_a_prob_030` and `arm_c_prob_075` produced **bit-identical** metrics on `hw_clean` vs `hw_photo` (`tok_f1`, `pitch_tok_f1`, `rhythm_tok_f1`, `note_f1` identical to 6 decimal places). At 600 scratch steps, the decoder is not yet sensitive enough to visual contrast to cleanly separate `aug_prob` settings.
3. **CONFOUND #2 — Un-Warmed `GPUEmaShadow(decay=0.995)` Lag:**
   - As diagnosed in `ov-15`, `GPUEmaShadow(decay=0.995)` without warmup retains `0.995^600 = 4.94%` random step-0 init weight and heavily averages pre-cooldown weights, depressing greedy decode accuracy across all 3 arms.
4. **Hypothesis Falsified & Conflicting Noise-Floor Metrics:**
   - The hypothesized Pareto winner `arm_b_prob_055` (`0.55`) was the **worst** arm on every aggregate (`val_clean_ce`, `val_token_f1`, `all45_clean/photo` Tok F1 and Note F1).
   - `arm_c_prob_075` (already the existing default `0.75`) won `val_clean_ce` (`1.5276`), `val_stress_ce` (`1.5275`), `hw` Tok F1 (`0.1054`), and composite `all45` Tok F1 (`0.1118`), while `arm_a_prob_030` won composite Strict Note F1 by `+0.0035` (`0.0175` vs `0.0140`) — well inside the `< 0.005` noise floor specified by `PLAN.md`'s `DISCARD` gate.
5. **Wall-Clock vs Estimate:** `136.2 min` script runtime (`147.6 min` with 2 L4 `503` retries) vs `35 min` estimate (`~2.06 s/step` train + `~24 min/arm` for `proxy_val` + 90-page `suite31_hw` greedy decode).

---

## Verdict & Concrete Recommendation for Iter 16b / 17

- **Verdict:** **`DISCARD`** (per `PLAN.md` Decision Tree: all 3 arms within noise / hypothesis falsified → keep current default `aug_prob=0.75`).
- **Recommendation for Iter 16b / 17:**
  1. **Do NOT promote `0.30` or `0.55`** and do not alter default `aug_prob=0.75` or the current augmentation pipeline based on this run.
  2. **Do NOT run future photometric/augmentation sweeps from scratch for 600 steps.** If yellowed-paper + ink-fade + mirrored verso bleed-through `aug_prob` is revisited for Iter 16b/17 HW robustness, run it as a **warm-started** fine-tuning ablation (initialized from a visually grounded Iter-15/16 EMA checkpoint with `>0.70` Note F1, warmed EMA or RAW eval, plus an explicit `aug_prob=0.0` control) so `stress_ce_delta` and `hw_photo` Note F1 actually measure visual robustness rather than LM-prior noise.
