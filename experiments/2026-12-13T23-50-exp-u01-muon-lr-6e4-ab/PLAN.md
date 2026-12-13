# Experiment Plan: `EXP-U01` — Muon LR `6e-4` (`2.0×`) Scaling A/B (`500`-Step Quick Gate)

- **Experiment ID:** `EXP-U01` (`2026-12-13T23-50-exp-u01-muon-lr-6e4-ab`)
- **Decision:** **`GOAHEAD -> EXPERIMENT`** (fast 500-step paired A/B on Local RTX 4080 SUPER before `iter31`; `$0.00 / 0.00` Dec Colab CU)
- **Date:** `2026-12-13`
- **Hardware:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` CU)**
- **Base Checkpoint:** `D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt` (`UniOMR-144M` / `v3_rebalanced_140m`, `133,960,064` 2D Muon params, baseline global 2D `W_rms = 0.093486`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, pure SFT — no teacher KD)

---

## 1. Forensic Motivation (from `train_uni_v2.py` & `run1/train_log.json`)

1. **Code audit (`tmp-train/mvd/train_uni_v2.py`):**
   - `BatchedMuon` uses `adjust_lr_fn="match_rms_adamw"` (`ratio = 0.2 * sqrt(max(a, b))`, e.g., `5.54×` for `768×768` and `14.66×` for `5376×768` SwiGLU), which matches AdamW's empirical update RMS conservatively at `1.0×` LR.
   - `--muon-lr` is already wired cleanly through `build_optimizer_v2(..., muon_lr=args.muon_lr)` into `HybridOptimizerV2`: Muon and AdamW maintain independent base LRs (`eff_muon_lr` vs `lr`) and scale proportionally under `opt.set_lr(lr_scale)`.
   - Decoupled weight decay in `BatchedMuon.step()` uses `1.0 - lr * wd` (where `lr = eff_muon_lr`), so `2.0×` `muon_lr` also scales Muon weight decay `2.0×`, naturally resisting weight RMS blow-up.
2. **Trajectory audit (`D:\tmp\uniomr-144m-v3-run1\train_log.json`, `12,000` steps):**
   - Across the entire `3e-4` plateau (steps `501–10,000`), Muon gradient norms (`gn_m`) are monotonically decaying and sit at **`0.43×` of AdamW gradient norms (`gn_a`)**:
     - Steps `501–1000`: `gn_m` med `0.492` vs `gn_a` med `0.815` (`m/a = 0.603`)
     - Steps `4001–6000`: `gn_m` med `0.263` vs `gn_a` med `0.591` (`m/a = 0.444`)
     - Steps `6001–8000`: `gn_m` med `0.235` vs `gn_a` med `0.549` (`m/a = 0.429`)
     - Steps `8001–10000`: `gn_m` med `0.219` (`p95 = 0.400`) vs `gn_a` med `0.511` (`p95 = 1.663`, `m/a = 0.428`)
   - Post-warmup (`steps > 500`) clipping/spike pressure on Muon is near-zero: `gn_m >= 1.0` on only **`0.39%`** of steps (`45/11,500`) vs **`22.63%`** for AdamW (`2,602/11,500`), with **`0`** non-finite steps across all `12,000` steps.
   - Meanwhile, `ce_loss` plateaued slowly (`0.6050 -> 0.5781 -> 0.5708` over `6,000` plateau steps). Doubling Muon LR to `6e-4` while keeping AdamW at `3e-4` (preserving stability on embeddings, `lm_head`, norms, and Conv stem) is a high-leverage lever for `iter31`, but requires a controlled 500-step A/B first to verify `W_rms` stability from a warm-started checkpoint.

---

## 2. Exact A/B Commands (Windows PowerShell, Local RTX 4080 SUPER, `0.00` CU)

Both arms are identical except `--muon-lr` (`3e-4` vs `6e-4`) and `--out-dir`. Both use `--seed 42`, `--warmup-steps 50`, and `--wsd-decay-frac 0.0` so steps `51–500` measure pure steady-state peak-LR convergence without WSD decay confounding.

### Arm A — Control (`--muon-lr 3e-4`, `1.0×` AdamW)

```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --optimizer muon `
  --lr 3e-4 `
  --muon-lr 3e-4 `
  --weight-decay 0.01 `
  --grad-clip 1.0 `
  --lr-schedule wsd `
  --warmup-steps 50 `
  --wsd-decay-frac 0.0 `
  --steps 500 `
  --batch-size 1 `
  --grad-accum 8 `
  --no-cudnn `
  --grad-checkpoint `
  --max-mem-tokens 4096 `
  --mixstyle-prob 0.0 `
  --max-image-repeats 4 `
  --fullpage-max-dim 1280 `
  --eval-every 500 `
  --seed 42 `
  --out-dir D:\tmp\exp-u01-muon-lr-ctrl-3e4
```

### Arm B — Treatment (`--muon-lr 6e-4`, `2.0×` AdamW)

```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --optimizer muon `
  --lr 3e-4 `
  --muon-lr 6e-4 `
  --weight-decay 0.01 `
  --grad-clip 1.0 `
  --lr-schedule wsd `
  --warmup-steps 50 `
  --wsd-decay-frac 0.0 `
  --steps 500 `
  --batch-size 1 `
  --grad-accum 8 `
  --no-cudnn `
  --grad-checkpoint `
  --max-mem-tokens 4096 `
  --mixstyle-prob 0.0 `
  --max-image-repeats 4 `
  --fullpage-max-dim 1280 `
  --eval-every 500 `
  --seed 42 `
  --out-dir D:\tmp\exp-u01-muon-lr-treat-6e4
```

---

## 3. Pass / Fail Promotion Gates (for `iter31`)

Evaluate on the final `100` steps (`steps 401–500`) of `train_log.json` and the `step 500` EMA checkpoint (`uni_omr_v2_ema_latest.pt`):

| Gate | Metric | Pass Criterion |
|---|---|---|
| **G1 — Convergence gain** | `Δce_loss = mean(ce_loss_treat[401..500]) - mean(ce_loss_ctrl[401..500])` | **`<= -0.020`** |
| **G2 — Weight RMS bound** | `W_rms_ratio = W_rms_2d(treat_ema_500) / W_rms_2d(ctrl_ema_500)` (and vs `step8000` `0.093486`) | **`<= 1.15×`** |
| **G3 — Numerical stability** | Non-finite steps (`NaN`/`Inf` in `loss`/`grad_norm`) & severe spikes (`gn_m > 5.0` or `loss > 2.5×` rolling median after step `50`) | **`0` NaNs / `0` severe spikes** |

### Verdict Action
- **ALL PASS (G1 + G2 + G3):** **`PROMOTE`** `--muon-lr 6e-4` (with `--lr 3e-4` for AdamW) into `iter31` (`UniOMR-144M`).
- **G2 or G3 FAIL (or G1 > -0.020):** **`DISCARD`** `6e-4`; if `Δce_loss ∈ (-0.020, -0.008]` with clean G2/G3, optionally note `4.5e-4` (`1.5×`) as a secondary candidate, otherwise keep `3e-4` for `iter31`.

### Post-Run Verification One-Liner

```powershell
@'
import json, math, statistics, torch

def load_arm(d):
    with open(f"{d}\\train_log.json") as f:
        rows = json.load(f)
    tail = [r for r in rows if 401 <= r["step"] <= 500]
    post = [r for r in rows if r["step"] > 50]
    med_loss = statistics.median(r["loss"] for r in post)
    nans = sum(1 for r in rows if not (math.isfinite(r["loss"]) and math.isfinite(r["grad_norm_muon"])))
    spikes = sum(1 for r in post if r["grad_norm_muon"] > 5.0 or r["loss"] > 2.5 * med_loss)
    ckpt = torch.load(f"{d}\\uni_omr_v2_ema_latest.pt", map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", {}))
    sq, n = 0.0, 0
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and "emb" not in k and "lm_head" not in k:
            sq += float((v.float() ** 2).sum().item())
            n += v.numel()
    return {
        "ce_401_500": statistics.mean(r["ce_loss"] for r in tail),
        "gn_m_med": statistics.median(r["grad_norm_muon"] for r in tail),
        "gn_a_med": statistics.median(r["grad_norm_adamw"] for r in tail),
        "nans": nans,
        "spikes": spikes,
        "w_rms": (sq / max(n, 1)) ** 0.5,
    }

ctrl = load_arm(r"D:\tmp\exp-u01-muon-lr-ctrl-3e4")
treat = load_arm(r"D:\tmp\exp-u01-muon-lr-treat-6e4")
dce = treat["ce_401_500"] - ctrl["ce_401_500"]
wratio = treat["w_rms"] / ctrl["w_rms"]
print("CTRL :", ctrl)
print("TREAT:", treat)
print(f"Δce_loss={dce:+.4f} (gate <= -0.020) | W_rms_ratio={wratio:.4f}x (gate <= 1.15x) | nans={treat['nans']} spikes={treat['spikes']}")
'@ | .\.venv\Scripts\python.exe -
```

---

## 4. Expected Wall-Clock & Compute Budget

- **Measured post-teacher-drop throughput (`run1` steps `8,000–12,000` on Local RTX 4080 SUPER, `bs=1, ga=8`, `no-cudnn`, `grad-checkpoint`):** `2.19–2.85 s/step` (`5.44 GiB` peak VRAM, well under the `13.8 GiB` Windows WDDM cap).
- **Per-arm wall-clock (`500` steps):** `~18–24 min` (`~12 min` if `max_seq_len` / batch mix is lighter).
- **Total A/B wall-clock (sequential on 4080S):** **`~36–48 min`** (`2 × 500` steps).
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER, preserving all `301.79` Dec Colab CU).
