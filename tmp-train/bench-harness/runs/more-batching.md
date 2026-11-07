# Cross-page batching for the photo-degrade GPU path

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER 16 GB.
Scope: one `queue.submit` covering all 10 pages instead of per-file dispatches.
Read-only research — no source edits. Code refs are to the current tree.

## 1. Where the per-file launch/transfer overhead sits (measured from code)

### 1.1 Current dispatch count: 4 submits + 4 blocking syncs per file

The `--gpu` path no longer does 6 single-stage round-trips. Per
[chain10.md](chain10.md), residency work fused it to **4 submits/file**:

| # | call site (`data-gen/photo-degrade/src/main.rs`) | GPU call | what it does |
|---|---|---|---|
| 1 | grain block (~line 552, `g.grain`) | `GrainKnobs` single-stage | paper grain, own upload/submit/download |
| 2 | chain1 (~line 827, `g.chain(&buf, w, h, &pre_cfg)`) | `chain_full`, only `run_bend/run_persp` | bend + perspective, one submit |
| 3 | rotation (~line 901, `g.resample`) | single-stage resample | rotation warp, desk fill, own round-trip |
| 4 | chain2 (~line 1432, `g.chain(&buf, w, h, &post_cfg)`) | `chain_full`, `run_blur/run_light/run_ca/run_noise` | blur+tilt, lighting, CA, noise, one submit |

So 10 pages = **40 submits, 40 `queue.submit`s, 40 blocking
`poll(wait_indefinitely)` syncs**, on **one shared `GpuContext`** (single
`wgpu::Device`/`Queue`, `Send + Sync`, shared by all worker threads —
`main.rs` lines 241–255, 271–283).

### 1.2 Cost per call, from `data-gen/degrade-gpu/src/gpu.rs`

Every public method follows the same shape (single-stage `grain`/`resample`/
`noise`, fused `bend_persp`/`light_ca`, and `chain_full` lines 742–947):

1. `create_buffer_init` upload of the full `f32` RGB host buffer (**H2D**),
2. resident `STORAGE` buffer(s) (`chain_full`: `up` + `ping` + `pong`),
3. 2 fresh `UNIFORM` buffers per dispatched stage (`dims` 16 B + `prm` 64 B),
4. 1 `MAP_READ` staging buffer + `copy_buffer_to_buffer` + `queue.submit`,
5. `map_async` + `device.poll(wait)` (worker thread blocks) + **D2H** download.

Per-file transfer volume (full-res 2481x3507 = 8,700,867 px; `f32` RGB =
12 B/px = **~104.4 MB/page**):

- 4 H2D uploads + 4 D2H downloads = **~8 page-transfers ≈ ~835 MB/file**,
  ~8.3 GB over a 10-page run. Batching does **not** reduce this by one byte —
  the same pixels move either way. Only launch/sync/alloc counts drop.
- Per-call fixed cost (alloc + submit + sync, ex-compute) is ~65 ms
  uncontended ([chain10.md](chain10.md) §Result: "≈ 65 ms/call"). Current
  fixed bill: 40 calls x 65 ms ≈ **2.6 s of device-serialized time** per
  10-page run.

### 1.3 Why 4 syncs/file are mandatory, not accidental

Each GPU segment feeds a CPU stage immediately: grain → CPU paper-aging,
chain1 → CPU framing (framing must stay post-warp/pre-rotation — suite-pinned
contract, [chain10.md](chain10.md) §Design note), rotation → CPU
artifacts/wear, chain2 → CPU capture. The `poll(wait)` after each segment is
a true data dependency. Batching can only **amortize** these syncs across
pages (1 barrier-sync per segment per wave), never eliminate them.

### 1.4 The hidden serialization: one shared `Queue`

`wgpu::Queue::submit` serializes internally, so the 40 submits already
execute serially on the device; what overlaps today is H2D upload prep,
allocation, and — crucially — **other files' CPU stages** (thread-per-file,
`main.rs` lines 228–283). Any batched design replaces this with wavefront
lockstep (see §4.3).

## 2. Batched design (contract-preserving)

### 2.1 Recommended shape: one encoder, N passes, per-page buffers — NOT one giant atlas buffer

Two candidate shapes:

- **(A) Single atlas buffer** (10 pages stacked, one bind group, page index
  in shader): fewest bind groups, but one `STORAGE` binding of ~1.0–1.4 GB.
  `wgpu` default `max_storage_buffer_binding_size` is **128 MB**; a single-page
  104 MB buffer squeaks under it, a 10-page atlas does not. Would need raised
  adapter limits (fragile across backends) or sharded bindings — complexity
  for no transfer saving.
- **(B) Per-page buffers, one encoder, 10 passes per segment, one submit**
  (recommended): hoist the `chain_full` dispatch loop to iterate pages.
  Each page keeps its own `(up, ping, pong, staging)` triple and its own
  `dims`/`prm` bind groups; all passes record into one encoder; one
  `queue.submit`; one `poll(wait)`; then 10 `get_mapped_range` reads.
  No limit issues, no kernel changes (kernels already take explicit
  `src/dst/dims/prm` — page addressing is just buffer selection, no shader
  page-index math).

Different page geometries are already handled: every kernel takes explicit
`dims` uniforms and dispatches only its active region (`div_ceil(16)`), and
`chain_full` already sizes resident buffers at per-page max-dims. Pages differ
after framing/rotation (rotation expands the canvas per-page since
`rotation_deg` differs per seed), so atlas cells would need max-over-pages
padding (~1.35x worst case) anyway — design B pays zero padding.

### 2.2 Per-page uniforms preserved → seeded RNG preserved

Grain and noise use GPU hash streams keyed by **per-page seed uniforms**
(`grain_seed32` / `noise_seed32` of the per-file `file_seed`,
`gpu_backend.rs` lines 278–291). There is no cross-page RNG state: stream =
`hash(seed_uniform, x, y, n)`. As long as each page's passes carry that
page's own seed uniform — which design B does by construction — output is
**bit-exact vs sequential per-file execution**. This is directly testable the
same way `shared_chain_split_matches_single_submit` proves split==single:
run batched vs 10x `chain_full`, assert byte equality.

### 2.3 Seam handling: batch per segment, barrier between

The framing seam stays on CPU per file. Execution becomes wavefront:

```
10 pages --grain(batch)--> CPU aging (parallel) --chain1(batch)-->
CPU framing (parallel) --rot(batch)--> CPU artifacts/wear (parallel) -->
chain2(batch) --> CPU capture/downscale/jpeg (parallel)
```

4 batched submits per 10-page wave instead of 40. Requires restructuring the
thread-per-file scope (`main.rs` lines 272–283) into stage-lockstep waves, or
a batching queue inside `Gpu::chain`/`grain`/`resample` that accumulates up to
K waiting pages before dispatching (adds tail-latency tuning).

## 3. Expected gain arithmetic (Amdahl)

Baseline: GPU path ~3.5–3.6 s wall for 10 full-res pages
([big10-nvjpeg.md](big10-nvjpeg.md): new best 3.50 s; [chain10.md](chain10.md):
min 3.61 s, median 3.86 s).

- Eliminated fixed cost: 36 saved syncs x ~65 ms ≈ **~2.3 s of
  device-serialized overhead removed** (40 → 4 submits).
- But wall ≠ device-serialized time. [chain10.md](chain10.md) run-1
  thread-time sums: GPU segments (grain 3.35 + chain1 3.90 + rot 3.20 +
  chain2 2.09) ≈ 12.5 s; whole-pipeline thread-time ≈ 40 s. GPU fixed cost
  (2.6 s) is ~21% of GPU thread-time, ~6–7% of total. Ten files on ~16
  threads ⇒ wall ≈ single-file latency ≈ 3.6 s, of which per-file fixed GPU
  cost is 4 x 65 ms = 260 ms (~7%).
- **Expected wall saving: ~0.2–0.3 s off ~3.5 s (6–9%), best case ~0.5 s
  (14%) if device serialization fully dominates the critical path.**
  Transfer bytes are unchanged, kernel FLOPs are unchanged — this is purely
  the launch/sync/alloc share, and Amdahl caps it there.

VRAM check (RTX 4080 SUPER, 16 GB): 10 pages x 104.4 MB ≈ **~1.0 GB** of
pixel payload — fits easily. But design B holds all pages' resident triples
live in one submit: chain2 at rotated max-dims (~1.35x ⇒ ~141 MB/page) x
(up+ping+pong+staging ≈ 4x) x 10 ≈ **~5.6 GB transient peak**. Fits 16 GB,
yet wasteful; waves of 5 halve it for one extra sync per segment. Either way
no capacity blocker, but a pool (not per-call `create_buffer`) is advisable
since allocation is part of the 65 ms being chased.

Context: the codec lever is exhausted (nvJPEG ≈ 1% of wall,
[big10-nvjpeg.md](big10-nvjpeg.md)); sparse CPU stages (aging ~2.2 s, ink
~2.2 s, capture ~2.2 s, downscale ~2.7 s thread-time) are untouched by this
work; train-width-1024 is ~7x fewer pixels and dwarfs any batching win. The
remaining GPU levers rank: (1) fewer pixels, (2) sparse-stage GPU
(`sparse.rs` dense-halves are proven but unwired), (3) this batching.

## 4. Contract verdicts

### 4.1 Determinism `(seed, stage, key)`: PRESERVED

Per-file streams derive from `file_seed = seed + i * 0x9E37…` (`main.rs`
line 282) → per-stage GPU seeds via `grain_seed32`/`noise_seed32` folds →
hash draws keyed `(seed_uniform, x, y, n)`. Batching moves bytes, not bits:
same seeds, same kernels, same order per page ⇒ bit-exact. The existing
bit-exactness proof pattern (`chained_is_bit_exact`,
`shared_chain_split_matches_single_submit`) extends directly to a
`batched_matches_sequential` test.

### 4.2 `tmp+rename` resume: UNAFFECTED

Resume keys on append-only `<out>/.pipeline-state` rows + per-file
`write_artifact` tmp+rename (`main.rs` lines 298–325). Batching changes only
in-memory execution grouping; artifacts are still written per file, and
completion order may shuffle — but `.pipeline-state` is keyed by
`(stage, unit)`, not completion order, so a killed run still resumes
correctly. No contract change; no new failure mode beyond "a killed wave
loses up to K pages of GPU work," which resume already absorbs.

### 4.3 Real risks (why the verdict is cautious)

1. **Overlap destruction.** Today file B's CPU aging/ink/wear runs while file
   A's GPU submit executes. Wavefront lockstep idles CPU threads at each
   barrier; stragglers (tight-crop framing, large rotation canvas) gate the
   wave. Net wall could stay flat or regress if barriers misalign.
2. **Restructure depth.** The orchestrator's thread-per-file scope must become
   stage-synchronous (or gain a batching queue with timeout/flush tuning).
   Touches the exact `write_artifact` / `degrade_file` flow the resume
   contract depends on — high care, no behavior change allowed.
3. **Transient VRAM ~5.6 GB** per full 10-wave (fine on 16 GB, but rules out
   naive scaling to 50-page waves; chunk waves at ~5–10).
4. **`sepblur` precedent:** the last "fewer passes, more machinery" idea
   measured 6.1 s vs 4.3 s and was reverted. This proposal is smaller in the
   same direction — measure the 65 ms/call split (submit vs alloc vs sync)
   with a microbench before restructuring.

## Verdict

**Feasible, contract-safe, but low value: expected ~0.2–0.3 s off ~3.5 s
(6–9%) at the cost of restructuring the thread-per-file orchestrator into
wavefront lockstep.** Batching breaks neither the `(seed, stage, key)`
determinism contract (per-page seed uniforms, hash streams have no shared
state — bit-exactness provable by test) nor tmp+rename resume (per-file
artifact writes unchanged). VRAM (~1 GB payload, ~5.6 GB transient peak)
fits the 16 GB card. Recommended only after cheaper fixed-cost cuts —
persistent buffer/staging pools and fewer blocking polls where the seam
allows — and behind a `batched_matches_sequential` bit-exactness test using
design B (per-page buffers, one encoder, N passes, one submit). Do not use a
single giant atlas buffer (wgpu 128 MB default binding limit) and do not add
a second device (the `sepblur` 6.1 s lesson).
