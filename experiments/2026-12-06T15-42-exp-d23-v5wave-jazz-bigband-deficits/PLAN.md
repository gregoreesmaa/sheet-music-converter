# Execution Plan — `2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits` (`EXP-D23`)

## 1. Platform Chosen & Rationale

- **Phase 1 — Data Generation, Rendering, Photo-Degradation & Strict Audits:** **Local CPU (Ryzen 7 7800X3D, 64 GB RAM, `D:\tmp\`)** — `$0` cloud / `0` Colab CU / `0` GPU cost.
  - Estimated wall-clock: `~35–60 min` total (`~2,000` pages across MuseScore 4 batch `--musescore-dpi 300 --randomize-engraving-geometry`, `hw-score-sim` for `hw_sim × tab_guitar`, Rust release `photo-degrade.exe --profile-mix variance_v4`, `assembly-serialize.exe` `musicxml -> bekern-full`, and strict Python audits).
  - Disk hygiene: Keep `TMP`/`TEMP` and all staging/output shards strictly on `D:\tmp\exp_d23_v5wave\` (zero scratch bytes on `C:`). Verify no lingering `MuseScore4` processes before batch renders; never set `QT_QPA_PLATFORM=offscreen`.
- **Phase 2 — Downstream SFT Verification (`iter27+`):** Merge the passing `~2,000p` wave (`< 4%` of `iter27` total mix) alongside `2026-12-06T13-38-v5wave-choir-unicode-lyrics` into the `iter27` flagship manifest on **Colab A100/H100** or **Local RTX 4080 SUPER (BF16, `--no-cudnn`, NCHW)** after passing the mandatory `.agents/skills/optimize-training-perf/SKILL.md` 20-step perf gate.

---

## 2. Identifiers for Follow-Up Queries

- **Local Workspace & Artifact Root:** `D:\tmp\exp_d23_v5wave\`
  - Sub-wave 1 (`V5Wave-Jazz-BigBand`, `~1,600p`): `D:\tmp\exp_d23_v5wave\jazz_bigband\`
  - Sub-wave 2 (`10D` Tail Micro-Waves, `~400p`): `D:\tmp\exp_d23_v5wave\tail_microwaves\`
  - Combined Wave Manifest: `D:\tmp\exp_d23_v5wave\exp_d23_manifest.jsonl`
  - Merged `iter27`-Candidate Manifest (for full-corpus `[P0]`/`[P1]` check): `D:\tmp\exp_d23_v5wave\iter27_candidate_manifest.jsonl`
  - `VARIANCE.md v5 (10D)` Strict Audit JSON & Markdown:
    - `D:\tmp\exp_d23_v5wave\v5_10d_audit.json`
    - `D:\tmp\exp_d23_v5wave\v5_10d_audit.md`
    - `D:\tmp\exp_d23_v5wave\v5_10d_deficits_after.json`
  - Eyeball QA Contact Sheets & Log: `D:\tmp\exp_d23_v5wave\eyeball_qa\`
  - Build Log: `D:\tmp\exp_d23_v5wave\build.log`
- **Local Background Task ID:** *(record `taskId` here upon launch)*
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits.json`
  - Staged dataset tarball: `datasets/exp_d23_v5wave_jazz_bigband_deficits.tar`
  - Manifest & audit report:
    - `datasets/exp_d23_v5wave_jazz_bigband_deficits_manifest.jsonl`
    - `evals/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits_audit.json`

---

## 3. Required Data, Composition & Licensing

- **Commercial-Clean PD & Synthetic Allowlist (`VARIANCE.md §6.1`):**
  - 100% permissive (`CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`) or original procedural/synthetic MusicXML generated in-house (`commercial_use_allowed == True`, full legal chain-of-custody fields populated).
  - **ZERO** `CC-BY-NC`, `cvc-muscima`, `debussy-omr`/Gallica, `openewld` post-1950, `DoReMi`, or `mozart-k458`.
  - **ZERO** overlap with `Global EvalBlocklist` (`suite31_hw` 45p, `NorthStar v0.3` 261p, `NorthStar-Vault-60`, `gate20`).
- **Baseline Deficit Reference:** `D:\tmp\iter26_v5_10d_deficits.json` (`43,722` total / `42,616` music rows).
- **Target Wave Budget (`~2,000` pages total; `< 4%` of `iter27` merged manifest):**

| Sub-Wave / Slice | Target Pages | Unique Works | Baseline (`iter26`) | Post-Wave Target | Key Mechanisms & Flags |
|---|---:|---:|---|---|---|
| **1A. Big-Band 12–24st Landscape (`JazzFont`/`Petaluma`)** | `~1,000p` | `>= 25` | `t6_landscape_jazz_font_share = 13.86%` (`n=974`) | **`>= 35.0%`** | `score-render` landscape `a4_land`/`b4` + `--musescore-fonts Petaluma,MuseJazz` + `--randomize-engraving-geometry` (`aff757d`) |
| **1B. Jazz Curved/Bracketless Tuplets + Canonical `nh-slash` + `<harm>`** | `~550p` | `>= 20` | `v5_nh_slash_pitched_leak = 80p` (`[P0]`) | **`0p` pitched leak**; rich unpitched `nh-slash` + `<harm>` | Canonical unpitched `nh-slash` emission + `jazz_curved_tup` + `photo-degrade --profile-mix variance_v4` (`spiral_left >= 15%`) |
| **1C. `TACET` Wavy Staves (`tacet_squiggle_slice`)** | `~50p` | `>= 8` | `0p` (`0` works) | **`>= 30p`** (`>= 5` works) | Big-band/ensemble part pages with explicit `TACET` wavy/squiggle rest staves |
| **2A. `organ_3staff_pedal_xstaff`** | `~60p` | `>= 10` | `1p` (`1` work) | **`>= 20p`** (`>= 5` works) | 3-staff organ (manuals + pedal) with cross-staff beaming (`xstaff`) |
| **2B. `pop_pvg_nav_volta`** | `~60p` | `>= 10` | `12p` (`5` works) | **`>= 40p`** (`>= 5` works) | 3-staff Piano-Vocal-Guitar with D.S./D.C./Coda navigation + 1st/2nd volta brackets |
| **2C. `hw_sim × tab_guitar`** | `~100p` | `>= 12` | `0p` (`0` works) | **`>= 80p`** (`>= 5` works) | Dual std+TAB & 6-line guitar TAB rendered via `hw-score-sim` (real fret digits, `tab_empty_fret <= 5%`) |
| **2D. `cutaway_part_multirest`** | `~80p` | `>= 10` | Multiple `t=2` zero/under-min cells (`1–5p`) | **`>= 15p` / `>= 5` works** per target cell | Orchestral/band cutaway parts with multi-span multirests |
| **2E. Mid-Piece `<pickup>` Upsample (`2–3×`)** | `~70p` | `>= 15` | `mid_piece_pickup_pct = 0.622%` | **`>= 1.50%`** (`[P1]` pass) | 2–3× upsample of commercial-clean mid-piece anacrusis / `<pickup>` bars |
| **2F. Visual-Only Ossia Distractors (`1–2%`)** | `~30p` | `>= 10` | `0%` explicit distractor | **`1.0–2.0%`** of wave (`~20–40p`) | Small-scale visual ossia staff rendered on PNG; canonical `bekern-full` GT encodes main staff only |
| **Total `EXP-D23` Wave** | **`~2,000p`** | **`>= 100`** | — | **`< 4%` of `iter27`** | `65/35` photo/clean parity (`*_photo.jpg` suffix rule), `layer_mask == 15` (`100%`) |

*(Note: `spiral_left_share: 0.44% -> >= 15%` is enforced via `photo-degrade --profile-mix variance_v4` across all photo pages of `EXP-D23` plus the `iter27` photo-regrade pass; `v5_nh_slash_pitched_leak: 80p -> 0p` is enforced both on `EXP-D23` and by stripping/re-canonicalizing the 80 legacy pitched-slash rows during the `iter27` manifest merge.)*

---

## 4. Exact Launch, Audit & QA Commands

### Step 1: Build `V5Wave-Jazz-BigBand` (`~1,600p`) & Surgical `10D` Tail Micro-Waves (`~400p`)
```powershell
$env:TMP = "D:\tmp\exp_d23_v5wave\tmp"
$env:TEMP = "D:\tmp\exp_d23_v5wave\tmp"
New-Item -ItemType Directory -Force D:\tmp\exp_d23_v5wave\tmp, D:\tmp\exp_d23_v5wave\eyeball_qa | Out-Null

# 1A-1C: V5Wave-Jazz-BigBand (~1,600p: curved tuplets, canonical unpitched nh-slash + <harm>,
#        TACET wavy staves, 12-24st landscape JazzFont/Petaluma, --randomize-engraving-geometry,
#        --profile-mix variance_v4)
.\.venv\Scripts\python.exe -u tmp-train/mvd/build_bigband_jazz_wave.py `
  --out-dir D:\tmp\exp_d23_v5wave\jazz_bigband `
  --target-pages 1600 `
  --musescore-dpi 300 `
  --randomize-engraving-geometry `
  --profile-mix variance_v4 `
  --tacet-min-pages 35 `
  --seed 20261206

# 2A-2F: Surgical 10D Tail Micro-Waves (~400p: organ_3staff_pedal_xstaff, pop_pvg_nav_volta,
#        hw_sim x tab_guitar, cutaway_part_multirest, 2-3x mid-piece <pickup>, 1-2% ossia distractors)
.\.venv\Scripts\python.exe -u tmp-train/mvd/build_v5wave_tail_microwaves.py `
  --out-dir D:\tmp\exp_d23_v5wave\tail_microwaves `
  --organ-pages 60 `
  --pop-pvg-pages 60 `
  --hw-tab-pages 100 `
  --cutaway-pages 80 `
  --pickup-upsample-pages 70 `
  --ossia-distractor-pages 30 `
  --randomize-engraving-geometry `
  --profile-mix variance_v4 `
  --seed 20261206
```
*(If `build_bigband_jazz_wave.py` flags or `build_v5wave_tail_microwaves.py` are updated/added at implementation time, record the exact pushed commit SHA and CLI diff in this section before launch.)*

### Step 2: Mandatory `validate_bekern_full_gt_rows` Gate (`0` Offending Rows)
```powershell
.\.venv\Scripts\python.exe -u -c "
import json, sys
sys.path.insert(0, 'tmp-train/mvd')
from train_uni_v2 import validate_bekern_full_gt_rows

manifest = r'D:\tmp\exp_d23_v5wave\exp_d23_manifest.jsonl'
rows = []
with open(manifest, encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append((r['image'], r.get('bekerns', []), r.get('domain', ''), r.get('bekern_version', '')))
validate_bekern_full_gt_rows(rows, context='exp-d23-v5wave')
print(f'PASS: validate_bekern_full_gt_rows verified {len(rows)} rows with 0 offending')
"
```

### Step 3: Mandatory `audit_hw_variance.py --v5-10d` Strict Gate (Wave + Merged `iter27` Candidate)
```powershell
# 3A: Wave-level schema, bekern-full, legal-chain, pixel hygiene & v5-10d check
.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  D:\tmp\exp_d23_v5wave\exp_d23_manifest.jsonl `
  --strict `
  --require-v3-schema `
  --require-bekern-full `
  --require-legal-chain `
  --read-image-dims `
  --v5-10d `
  --out D:\tmp\exp_d23_v5wave\v5_10d_wave_audit.json `
  --md-out D:\tmp\exp_d23_v5wave\v5_10d_wave_audit.md

# 3B: Full merged iter27-candidate manifest strict v5 (10D) gate (MUST exit 0)
.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  D:\tmp\exp_d23_v5wave\iter27_candidate_manifest.jsonl `
  --strict `
  --require-v3-schema `
  --require-bekern-full `
  --require-legal-chain `
  --joint-coverage-mode strict `
  --v5-10d `
  --emit-deficits D:\tmp\exp_d23_v5wave\v5_10d_deficits_after.json `
  --out D:\tmp\exp_d23_v5wave\v5_10d_audit.json `
  --md-out D:\tmp\exp_d23_v5wave\v5_10d_audit.md
```

### Step 4: Mandatory Stratified Eyeball QA (`>= 24` Pages Inspected Visually)
Generate and visually inspect stratified PNG contact sheets in `D:\tmp\exp_d23_v5wave\eyeball_qa\` covering **every** sub-slice (`>= 3` pages each, clean + photo pairs):
1. `V5Wave-Jazz-BigBand` 12–24-staff landscape JazzFont/Petaluma (verify non-clipped margins, readable clefs/key sigs, randomized `.mss` geometry stays legible).
2. Curved/bracketless jazz tuplets + canonical unpitched `nh-slash` + `<harm>` (verify slash noteheads align with `nh-slash` GT and `<harm>` stays in `<harm>`, zero `<harm>`-in-`<dir>`).
3. `TACET` wavy staves (verify unmistakable wavy/squiggle tacet glyph and matching `bekern-full` encoding).
4. `spiral_left` photo-degraded pages (`--profile-mix variance_v4`: verify spiral wire/holes sit cleanly on the binding margin without severing left-edge clefs/braces).
5. `organ_3staff_pedal_xstaff` (verify 3 staves + pedal clef + cross-staff beams).
6. `pop_pvg_nav_volta` (verify 3-staff PVG layout + visible D.S./Coda/volta brackets matching GT).
7. `hw_sim × tab_guitar` (verify handwritten 6-line TAB fret digits are legible and match `bekern-full` fret tokens, `0` blank TAB staves).
8. `cutaway_part_multirest`, mid-piece `<pickup>`, and visual-only ossia distractors (verify visual ossia staff is clearly smaller/secondary and omitted from canonical main-staff GT).

---

## 5. Checkpointing, Resume & Remote HF Sync Plan

- **Atomic Local Checkpointing (`D:\tmp\exp_d23_v5wave\`):**
  - Every generated PNG/JPEG, `*_params.json`, `.musicxml`, `.bekern`, and `.jsonl` row writes to `*.tmp` followed by atomic `os.replace` (`--resume` skips already-completed stems cleanly using deterministic `(seed, stage, stem)` streams).
  - Append-only state ledger in `D:\tmp\exp_d23_v5wave\.pipeline-state` allows instant restart after interruption with zero duplicate or corrupted files.
- **Hugging Face Private Hub Sync (`gregoreesmaa/sheet-music-converter-omr`):**
  - Once Steps 2–4 pass with `0` `[P0]` blockers, pack images + manifest into `D:\tmp\exp_d23_v5wave\exp_d23_v5wave_jazz_bigband_deficits.tar` (with SHA-256 checksum) and upload to `datasets/exp_d23_v5wave_jazz_bigband_deficits.tar`, `datasets/exp_d23_v5wave_jazz_bigband_deficits_manifest.jsonl`, `evals/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits_audit.json`, and `runs/2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits.json`.
- **Downstream GPU Training Checkpointing (Phase 2 `iter27+`):**
  - Any `iter27+` run consuming this wave MUST run with `--save-every-minutes 5.0` (atomic raw + EMA `.pt` checkpoints) and rolling HF Hub sync every `10–15 min` (mandatory on Colab/Kaggle ephemeral VMs).

---

## 6. Evaluation Gate & Decision Tree ("What We Do With the Result")

### Phase 1 — Data Wave Gate (Required Before Merging into `iter27+`)
All of the following MUST pass on disk:
1. **`validate_bekern_full_gt_rows`:** **`0` offending rows** across 100% of `exp_d23_manifest.jsonl`.
2. **`audit_hw_variance.py --v5-10d --strict` (merged `iter27_candidate_manifest.jsonl`):** **Exit code `0`** (`0` `[P0]` violations):
   - `v5_nh_slash_pitched_leak == 0` pages (down from `80p`)
   - `tacet_squiggle_slice >= 30p` (`>= 5` works; up from `0p`)
   - `organ_3staff_pedal_xstaff >= 20p` (`>= 5` works; up from `1p`)
   - `pop_pvg_nav_volta >= 40p` (`>= 5` works; up from `12p`)
   - `hw_sim × tab_guitar >= 80p` (`>= 5` works; up from `0p`)
   - `t6_landscape_jazz_font_share >= 35.0%` (up from `13.86%`)
   - `spiral_left_share >= 15.0%` (up from `0.44%`)
   - `mid_piece_pickup_pct >= 1.50%` (up from `0.622%`)
   - `cutaway_part_multirest` target `t=2` cells cleared (`>= 15p`, `>= 5` works)
   - Visual-only ossia distractors in `[1.0%, 2.0%]` of wave, `layer_mask == 15` on `100%` of rows, `0` license/quarantine/EvalBlocklist violations, and total wave share **`< 4.0%`** of `iter27`.
3. **Eyeball QA:** `>= 24 / 24` inspected stratified pages PASS visual & GT alignment inspection (`0` clipped notation, `0` tofu boxes, `0` corrupt slashes or blank TAB staves).

### Phase 2 — Decision Tree (`PROMOTE` / `ITERATE` / `DISCARD`)
- **`PROMOTE`:**
  - Phase 1 Data Wave Gate passes **100%** (Exit `0` on `audit_hw_variance.py --v5-10d --strict`, `0` offending in `validate_bekern_full_gt_rows`, `24/24` Eyeball QA PASS, wave share `< 4%`).
  - Downstream `iter27` eval (`NorthStar v0.3` `261p` + `suite31_hw` `90p`) improves or holds `NS v0.3` overall (`>= 55.17`) with measurable gains on jazz/big-band/RWP/dense-staff/TAB/organ/PVG slices, **zero** regression (`>= -0.2 pt`) on classical printed or `HWM`, and **`24/24 NC PASS`** preserved.
  - **Action:** Freeze `exp_d23_v5wave_jazz_bigband_deficits.tar` on HF Private Hub as a permanent canonical `iter27+` training shard and mark all targeted `v5` `[P0]`/`[P1]` deficits closed.
- **`ITERATE`:**
  - Any single `t=3` slice, `[P1]` quota, or Eyeball QA category fails (e.g., `t6_landscape_jazz_font_share` lands at `28%`, `hw_sim × tab_guitar` has `> 5%` empty-fret artifacts, or visual-only ossia distractors induce slight recall drop on multi-voice pages), **OR** Phase 2 `iter27` shows targeted slice gains with a small isolated regression (`0.2–0.8 pt`) on one axis.
  - **Action (Mandatory `ITERATE` Continuation):** Immediately diagnose the exact failing slice/ratio, patch the generator or slice weight, and queue a targeted follow-up experiment (`depends_on: ["2026-12-06T15-42-exp-d23-v5wave-jazz-bigband-deficits"]`) to close the residual gap before flagship promotion.
- **`DISCARD`:**
  - Systematic GT corruption (`validate_bekern_full_gt_rows` structural mismatch on `nh-slash`/`TACET`/`TAB` that cannot be repaired cleanly in-wave), unrecoverable visual defects on `hw_sim × tab_guitar` / `.mss` randomization, **OR** Phase 2 `iter27` degrades core `NS v0.3` / `suite31_hw` note F1 by `> 1.0 pt` or breaks `24/24 NC PASS`.
  - **Action:** Quarantine `D:\tmp\exp_d23_v5wave\`, exclude from `iter27+` manifests, document root cause in `OUTCOME.md`, and keep the frozen `iter26b` manifest intact until the underlying renderer/serializer bug is fixed.
