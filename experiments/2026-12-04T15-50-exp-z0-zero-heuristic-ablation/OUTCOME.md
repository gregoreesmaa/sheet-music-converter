# OUTCOME — `EXP-Z0`: 3-Arm De-Confounded Pure-CE vs Kitchen-Sink vs `SigLIP2-SO400M-NaFlex` Vision Backbone Ablation (`2026-12-04T15-50-exp-z0-zero-heuristic-ablation`)

- **Verdict:** **`KEEP ARM A`** (`DISCARD` Arm B & `DISCARD` Arm C)
- **Date Closed:** `2026-12-05`
- **Eval Protocol:** OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) on Local RTX 4080 SUPER (matched `iter24` data, matched WSD LR schedule, evaluated at `step_002000_ema.pt` gate).

---

## 1. Apples-to-Apples Results (`step_002000_ema.pt` Gate)

| Arm | Architecture / Loss Stack | NorthStar v0.3 (`261p`) | `HWM` (`CFR_HWM`) | `24/24` NC | `suite31_hw` `PR` (c/p) | `suite31_hw` `HW11_valid` (c/p) | Decode Speed | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (Control, `iter24_s2 2k`)** | `pro200m` + `InkTokenRouterV2` + full aux heads & loss stack | **`50.78`** | **`39.96`** (`30.0%`) | **`24/24` PASS** | **`0.9326 / 0.9410`** | **`0.5091 / 0.4412`** | **`150–180 tok/s`** | **`KEEP`** |
| **Arm B (`Pure-CE pro200m`)** | `pro200m`, Pure-CE only, `--no-dynamic-routing` | `44.68` (`-6.10`) | `36.06` (`45.0%`) | — | — | `0.4560 / 0.3664` (`-5.31 / -7.48 pp`) | `17–38 tok/s` (`4–5×` slower) | **`DISCARD`** |
| **Arm C (`SigLIP2-SO400M-NaFlex`)** | `google/siglip2-so400m-patch16-naflex` + warm-started `pro200m` decoder, Pure-CE | Triage-stopped | — | — | `0.4085 / 0.4083` (`-52.4 / -53.3 pp` across `[01..17]`) | Triage-stopped | — | **`DISCARD`** |

### Key Arm C Triage Evidence (`[01..17]` Printed Pieces, RTX 4080S)
- `PR_clean` across `[01..17]`: `0.4085` vs Arm A `0.9326` (**`-52.4 pp`**); `PR_photo`: `0.4083` vs Arm A `0.9410` (**`-53.3 pp`**).
- Representative piece collapses:
  - `beethoven-grosse-fuge`: `0.184` vs `1.000`
  - `chopin-mazurka06-2`: `0.145` vs `0.994`
  - `schoenberg-op19-2`: `0.059` vs `0.984`
- Internal `fullpage_val` at `step 2000` had already signaled a huge adaptation gap (`SER=0.5513 / F1=0.7146`, `fullpage_hw_val SER=0.8071 / F1=0.5603` vs Arm A `0.36 / 0.88` and `0.57 / 0.65`).

---

## 2. Scientific Conclusions & Architectural Implications

1. **Aux Heads & `InkTokenRouterV2` Dynamic Routing Are Load-Bearing (Arm B `DISCARD`):**
   - Stripping `InkTokenRouterV2` + `sys_y` / `mtp` / `bd3` / `stroke_hog` / `struct` loss weights caused a **`-6.10 NS`** regression, **`+15 pp` `CFR_HWM`** (`30% -> 45%`), **`-5.31 / -7.48 pp`** `HW11_valid` drop, AND **`4–5×` slower autoregressive decoding** (`17–38 tok/s`) due to uncompressed encoder memory.
   - Decision: **Keep our proven `pro200m` + `InkTokenRouterV2` + aux-head Stage-2 recipe** (already validated in `iter25_s2 2k` hitting all-time highs `Tier-W 62.88`, `M_geom 68.72`, `S_struct 0.9011`, `RWP 78.70`, `24/24 NC PASS`).
2. **Natural-Image Pretrained ViT (`SigLIP2-SO400M-NaFlex`) Does Not Transfer to Dense OMR at 2k Steps (Arm C `DISCARD`):**
   - Replacing our OMR-native anisotropic conv stem + `InkTokenRouterV2` with `SigLIP2-SO400M-NaFlex` (`16px` isotropic patches, `max_num_patches=1536`) collapsed printed F1 by **`-52.4 pp`**, especially on dense multi-stave / polyphonic scores (`beethoven-grosse-fuge`, `schoenberg-op19-2`).
   - Decision: **Do NOT pivot the vision backbone to general-domain natural-image ViTs.** Keep `pro200m` OMR-native encoder; if self-supervised visual pretraining is pursued, use OMR-domain SSL (`EXP-SSL-02` I-JEPA on RISM/archival scores) rather than natural-image checkpoints.

---

## 3. Cleanup & Ledger Hygiene

- Pruned `checkpoints/exp_z0_arm_b_purece/` (`4.0 GB`) and `checkpoints/exp_z0_arm_c_siglip2/` (`4` files, `~10.4 GB` live + orphans -> `22.636 GB` reclaimed via `hf_prune.py --apply`, bringing HF live storage down to **`60.955 GB`**).
- Removed local `D:\tmp\exp-z0-zero-heuristic\arm_c\step_002000_ema.pt` (`2.09 GB`).
- Kept `tmp-train/mvd/uni_omr_v2.py` `param_summary()` defensive `getattr` fix (`25b1bfa`).
