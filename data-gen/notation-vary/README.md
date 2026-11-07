# notation-vary

Rust CLI that augments sheet-music ground-truth JSON into varied training
pairs. Each input sample yields `N` augmented copies with different
engraving fonts, horizontal spacing, and transposition, plus copy-paste
oversampling of the rare classes (augmentation dots and staccato).

## Input schema

Ground truth is JSON, either wrapped or bare:

```json
{
  "samples": [
    {
      "id": "s001",
      "font": "Bravura",
      "spacing": 1.0,
      "notes": [
        { "pitch": 60, "duration": "quarter", "dots": 0, "articulations": [], "x": 10.0 },
        { "pitch": 64, "duration": "eighth", "dots": 1, "articulations": ["staccato"] }
      ]
    }
  ]
}
```

A bare `[{...}, ...]` array is accepted too. Fields:

- `id` (string, required): stable sample identifier.
- `font` (string, optional): engraving font; defaults to the first `--fonts` entry.
- `spacing` (number, optional): staff spacing factor; defaults to `1.0`.
- `notes` (array): each note has `pitch` (MIDI 0–127, required),
  `duration` (default `"quarter"`), `dots` 0–2 (default `0`),
  `articulations` (default `[]`; `"staccato"` is the rare class),
  and optional `x` position scaled by the spacing augmentation.

## Usage

```sh
cargo run -- --input ground-truth.json --out-dir aug \
  --num-variants 4 --seed 42 \
  --transpose-min -2 --transpose-max 2 \
  --spacing-min 0.85 --spacing-max 1.15 \
  --fonts Bravura,Emmentaler,Gonville,Petaluma,Leland \
  --rare-boost 0.5
```

## Augmentations (per variant, seeded RNG)

1. **Font**: uniform pick from `--fonts`; stored back into the sample.
2. **Spacing**: uniform scale from `--spacing-min..=--spacing-max`
   applied to `spacing` and every note `x`.
3. **Transposition**: uniform whole-semitone shift from
   `--transpose-min..=--transpose-max`, clamped to MIDI 0–127.
4. **Rare dot/staccato copy-paste**: with probability `--rare-boost`,
   if no note carries dots or staccato, synthesize rarity on one random
   note (extra dot, max 2, or a `staccato` articulation), then clone 1–2
   rare-marked notes and insert the copies at random positions. This
   lifts the frequency of the rare classes without changing the
   ground-truth files.

RNG consumption order (font, spacing, transpose, rare roll) is fixed, so
the same `--seed` and input always produce identical output.

## Output

- `aug/<id>.aug<k>.json` — the `k`-th augmented variant of sample `id`.
- `aug/pairs.jsonl` — one JSON object per line linking each augmented
  file to its ground truth and the exact ops applied:

```json
{"original_id":"s001","augmented_file":"s001.aug0.json","ops":{"font":"Petaluma","spacing_factor":1.03,"transpose_semitones":-1,"added_dots":1,"added_staccato":0,"pasted_copies":1}}
```

## Checks

```sh
cargo build
cargo test
```
