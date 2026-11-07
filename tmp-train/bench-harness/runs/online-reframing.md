# Alternative framings of the whole degradation problem (not per-stage speedups)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER, CUDA 13.3.
Scope: read-only research. No source edits. Sibling evidence reused:
`runs/big10-baseline.md`, `runs/big10-nvjpeg.md` (current best **3.50 s /
10 full pages** 2481x3507, `--gpu` + nvJPEG), `runs/big10-train1024.md`
(5.29x via `--train-width 1024`), `runs/spike78-cpu-neural.md` (neural
emulator KILLed), `BENCH.md`. Corpus scale: 25,490 degraded training pages
(`trained-big500.toml`: big500-renders x big500-degraded10, 10 variants/page,
page 2480x3508).

## 0. The frame the per-stage work assumes — and why it may be wrong

All current optimization assumes: degrade every page at full res
(2481x3507 = 8.7 MP), write JPEG files, train later. At the measured best
(350 ms/page), one 10-variant warehouse over the big500 corpus costs
25,490 x 0.35 s ≈ **2.5 h one-time** on this box, and nvJPEG files are
~265 KB/page at q75 (`big10-nvjpeg.md`), so the warehouse is **~6.8 GB**.
That is already cheap. The four reframings below ask whether the pipeline
should exist at all, run at all at full res, or run more than once.

Pixel-scale warning that conditions every vendor number below: 8.7 MP/page
is **~173x the pixels of a 224x224 ImageNet input** (50 kpx) and ~5.9x a
1024-wide train page (1024x1448 = 1.48 MP). Vendor img/s figures measured
at 224–512 px do NOT transfer; divide by ~10–170x before applying them here.

## (a) Online GPU augmentation inside the training loop (DALI / kornia)

Idea: store only clean renders; degrade on-GPU per batch during training.
Deletes the offline pipeline, JPEG warehouse, and variant-count ceiling
(effectively infinite variants).

State of the art with URLs (measured vs marketing separated):

- NVIDIA DALI + nvJPEG hardware decode: NVIDIA's FAQ claims **up to 2.5x
  speedup vs OpenCV decode on A100** (marketing ceiling, JPEG-only, A100
  hardware decoder): [DALI FAQ](https://docs.nvidia.com/deeplearning/dali/archives/dali_1_37_1/user-guide/FAQ.html).
  The A100 JPEG-decoder launch blog stresses the same CPU-bottleneck removal:
  [Loading Data Fast with DALI (A100)](https://developer.nvidia.com/blog/loading-data-fast-with-dali-and-new-jpeg-decoder-in-a100/).
- Independent/measured: a DALI-vs-torchvision comparison reports **DALI GPU
  ~3,910 img/s, 3.7x vs torchvision** on a V100-era Tesla setup
  ([PrivateAI/DALI benchmark](https://www.private-ai.com/2020/01/nvidia-dali-speeding-up-pytorch/));
  an early NVIDIA Volta claim of **7,850 img/s sustained on one node**
  ([InsideHPC/V100 Tensor Cores](https://insidehpc.com/2018/05/new-ai-performance-milestones-nvidia-volta-gpu-tensor-cores/))
  is vendor marketing at small res. A 2026 RGB-pipeline study (L4, batch
  256) measured medians of **DALI 5,029 and AlbumentationsX 4,679 img/s**
  across shared recipes: [arXiv 2609.06635](https://arxiv.org/html/2609.06635) —
  but Kornia GPU in the same study ran at **0.49x Kornia CPU / well below
  AX**, i.e. kornia is only fast as a fused/compiled batch pipeline.
- Kornia's own paper shows augmentation cost ≈ one ResNet18 epoch over
  2,560 fake images with **negligible extra GPU memory**
  ([arXiv 2011.09832](https://arxiv.org/pdf/2011.09832)); kornia docs are
  explicit that **SIMD CPU libs (albumentations) beat kornia single-image**,
  kornia wins only GPU-batched + compiled: [kornia.augmentation docs](https://kornia.readthedocs.io/en/latest/augmentation.html).
- OCR-domain datapoint: a Vietnamese-OCR DALI study found **DALI-on-CPU beat
  DALI-on-GPU (+13%) on a strong-CPU box** — GPU execution is not automatic:
  [VietConizer/DALI case study](https://ducto489.github.io/projects/ocr-dali/).
- OMR-domain precedent for synthetic distortion working: Camera-PrIMuS
  (87,678 clean + synthetically distorted incipits,
  [ISMIR 2018](http://ismir2018.ircam.fr/doc/pdfs/33_Paper.pdf),
  [dataset index](https://apacha.github.io/OMR-Datasets/)) trains CRNN-CTC to
  **99.2% note-type on clean / 96.6% on distorted**
  ([Appl. Sci. 2023](https://www.mdpi.com/2076-3417/13/16/9360/htm)) — but
  that paper explicitly notes Camera-PrIMuS **lacks uneven illumination and
  other real-photo features**, i.e. cheap global warps underfit reality.
  Our pipeline's sparse effects (tears, coffee, pencil, tape, folds) are
  exactly the long tail Camera-PrIMuS misses.

Throughput math at OUR sizes: even the honest 4–5k img/s figures are at
~224 px. Scaling by pixels to 1.48 MP train pages gives ~100–150 img/s
optimistic on a 4080 SUPER for fused global ops — and our sparse
ink-aware effects (per-file seeded particle sims, residue rects, tape
geometry) have **no DALI/kornia primitive**; each needs a custom CUDA op
or a DALI external-source fallback that reintroduces the CPU + transfer
cost the reframing was meant to kill. Meanwhile the training GPU is busy
training: augmentation steals SMs and VRAM from the model, and this dev
machine trains head-only fine-tunes locally (AGENTS.md) — contention hurts
more on one GPU than on a farm.

Storage math: warehouse deleted (~6.8 GB full-res, ~1.7 GB at train width)
replaced by clean renders only (~25,490 clean PNGs ≈ tens of GB unless
also JPEGed — the "savings" are partly illusory since clean inputs must
still be stored and decoded).

Determinism/fidelity risk — the hard blockers:

- Standing contract requires **bit-identical outputs from (seed, stage,
  unit key)** with `mark_done` resume rows and tmp+rename artifacts.
  Online infinite augmentation replaces this with per-epoch RNG streams;
  reproducing an exact training page requires logging (epoch, step, seed)
  per sample — a new provenance system, not a free win.
- Offline-farm builds (AGENTS.md: orchestrators build offline on render
  farms) cannot run a CUDA training loop; online augmentation forces GPU
  presence at train time everywhere.
- Python is not installed on this machine (AGENTS.md); DALI/kornia/torchdata
  drag the entire Python+torch stack into a pure-Rust repo (license/stack
  break, cf. spike78 §8's identical verdict on the neural emulator).

Gain estimate: per-epoch degrade cost hidden behind training **only if**
augmentation throughput ≥ training consumption (~100+ train-pages/s at
1.48 MP — plausible for global ops, unproven for sparse effects); one-time
offline cost (2.5 h) → 0, storage −6.8 GB. Risk: HIGH (determinism,
offline builds, custom-op gap, GPU contention, Python stack).

## (b) Degrade at engraving level (perturb MIDI/MusicXML before render)

Idea: instead of (only) post-processing pixels, perturb the symbolic score
— transpose, respace, rebeam, swap note values, copy-paste rare symbols —
then render. New *content* per variant, not new *photos* of the same content.

Prior art / URLs:

- The repo **already does this**: `data-gen/notation-vary` (transpose /
  respace variants + copy-paste of rare symbols: dots, staccato) sits
  between render and degrade (`render → hand-ink → vary → degrade → pack`).
  So (b) is a dial to turn up, not a new pipeline.
- OMR literature confirms symbolic diversity matters more than pixel
  diversity for rare classes: DeepScores (300k pages, rendered at 400 dpi,
  [arXiv 1804.00525](https://arxiv.org/pdf/1804.00525)) is clean-render-only
  and its authors flag the **synthetic→photo domain gap as the open problem**
  ([DeepScores & DWD, 2018](https://ar5iv.labs.arxiv.org/html/1810.05423));
  DoReMi (MIDI+MEI+MusicXML+PNG superset) reaches 64% mAP with half the
  data ([DoReMi summary](https://sugaku.net/oa/W2795705148/)).
- MusiXQA (2025) catalogues the dataset ladder from typeset (DeepScores) to
  simulated-camera (Camera-PrIMuS): [arXiv 2506.23009](https://arxiv.org/html/2506.23009v2/).

Math: symbolic perturbation itself is ~free (microseconds of XML edits).
The cost is the RENDER that must follow each perturbed variant: MuseScore
headless export per score (the heaviest, least-parallel stage in the data
chain; AGENTS.md documents single-instance socket sharding and stale-lock
hazards). If render costs R s/score-variant and degrade costs 0.35 s/page,
(b) multiplies dataset *content* diversity at price R, while pixel degrade
multiplies *photo* diversity at 0.35 s. They are complements: (b) fixes
class imbalance (rare symbols), pixel degrade fixes the camera gap.

Fidelity risk: LOW for the perturbation itself (notation stays valid by
construction; ground truth regenerates from the perturbed XML — actually
*better* labels than pixel ops). Risk is THROUGHPUT: render-bound, and
every engraving variant still wants its 10 photo variants downstream.

Gain estimate: +content diversity at ~0 extra degrade cost; does not reduce
the 3.50 s/10-pages figure at all. Orthogonal lever, already owned —
turn the dial up (more vary variants per score) before reframing anything.

## (c) Render-once at low res + neural upscaler for grain

Idea: render/degrade small, then neural-super-resolve (Real-ESRGAN-class)
to training size. Compute scales with pixels, so degrading at 0.25x dims
is ~16x cheaper; the upscaler "pays back" resolution.

Numbers: Real-ESRGAN 4x on 1080p ≈ **3 s on an RTX 5080, 2 GB tiled**
([Botmonster local-upscaling measurements](https://botmonster.com/ai/local-ai-image-upscaling-real-esrgan-topaz-supir/));
DLSS-class neural reconstruction claims **2–4x vs native render**
([NVIDIA neural-rendering summary](https://eureka.patsnap.com/report-neural-rendering-vs-manual-rendering-cost-efficiency-analysis)).
Compare our measured floor: full 10-page `--gpu`+nvJPEG = 3.50 s total,
i.e. **0.35 s/page including everything**. A neural upscaler at ~1–3 s/page
is **3–9x SLOWER than the entire current pipeline per page**, before
counting the low-res degrade itself.

Fidelity risk: FATAL for this task. Super-resolution hallucinates high
frequencies — exactly the staff-line/glyph-edge pixels the
downscale→luma→Otsu gate checks (`big10-train1024.md` gate runs). Sibling
spike78 §8 already KILLed a distilled neural degrader on the same gate:
it "cannot beat the procedural path on the fidelity gate where it
matters." An upscaler is the same bet with worse odds (generative vs
emulative). REJECT outright.

## (d) Precompute-once warehouse amortization

Idea: keep the offline pipeline exactly as-is, run it exactly once per
dataset version, amortize over all training epochs. This is the null
reframing — and the math says it already wins.

Measured warehouse costs (this machine, release binaries):

| config | per-page | 25,490 pages one-time | storage (nvJPEG q~75) |
|---|---|---|---|
| full-res 2481x3507, `--gpu`+nvJPEG (current best) | 0.35 s | **≈ 2.5 h** | ~265 KB/pg → **~6.8 GB** |
| train-width 1024 (`--train-width 1024`, 5.29x, `big10-train1024.md`) | 0.092 s | **≈ 39 min** | ~70 KB/pg → **~1.7 GB** |

Per-epoch training cost of the warehouse: **zero** — plain JPEG decode
(nvJPEG hardware path on A100/A30/H100 per
[nvJPEG docs](https://docs.nvidia.com/cuda/archive/12.1.1/pdf/nvJPEG.pdf);
2.5x decode claim in the DALI FAQ above applies to ANY training loader,
no DALI needed). Standard tar-shard streaming (WebDataset: sequential
tar reads beat random small-file I/O,
[PyTorch many-files-many-GPUs](https://docs.pytorch.org/blog/efficient-pytorch-io-library-for-large-datasets-many-files-many-gpus/),
[WebDataset format](https://deepwiki.com/webdataset/webdataset/2.1-webdataset-format))
removes the small-files I/O tax if it ever bites; at 1.7–6.8 GB it will not.

Break-even vs online (a): online saves the one-time 39 min–2.5 h and a few
GB — i.e. it saves ~nothing at big500 scale — while charging per-epoch GPU
SMs, custom-op engineering for ~10 sparse effects, a Python stack, and the
determinism/offline-build contracts. Online only pulls ahead when the
required variant count exceeds ~50–100x the corpus (infinite-augmentation
regime), which the current fixed-10-variant training setup
(`trained-big500.toml`) does not need.

Fidelity risk: NONE — it is the current verified path (Otsu gates pass,
determinism bit-exact, params JSON per file).

## Recommendation

**Highest leverage: (d) precompute-once warehouse at training resolution —
i.e. make `--train-width 1024` (or the converter's true model-input width)
the canonical degrade size and stop optimizing full-res throughput.**

Gain arithmetic: 3.50 s → ~0.9 s per 10 pages measured (5.29x, no code
risk: already prototyped as subtask 2); corpus one-time cost 2.5 h → 39 min
CPU (≈ 15 min `--gpu`); warehouse 6.8 GB → ~1.7 GB; per-epoch data cost
unchanged at ~zero (plain JPEG decode, tar-sharded if I/O ever matters).
Every remaining full-res micro-optimization (codecs: exhausted per
`big10-nvjpeg.md` — codec now ~1% of wall; warps/blur: bounded by transfer)
is optimizing a resolution the model never sees — the converter's own
`tuned` config trains at page_width 2480 today, so the one open question is
confirming the model-input width, not pipeline speed.

Second priority: turn up (b) — more `notation-vary` variants per score —
because content diversity (rare symbols, rhythms) is the axis pixel
degradation cannot buy, and it is nearly free at the XML level.

Explicitly reject: (c) neural upscaling (3–9x slower per page than the whole
current pipeline + hallucinates the exact pixels the Otsu gate protects);
defer (a) online DALI/kornia until variant demand exceeds ~50x corpus AND a
Python/CUDA training stack exists AND sparse effects get custom ops AND the
determinism contract is renegotiated — at least four preconditions, zero of
which hold today.
