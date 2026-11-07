# Dataset card: sheet-music-pilot

Sheet-music image<->notation pairs packed with `dataset-pack`.

## Splits (seed 20261022)

| split | count |
|-------|-------|
| train | 77 |
| val   | 10 |
| test  | 13 |
| total | 100 |

Ratios train/val/test = 0.800/0.100/0.100.
Assignment is deterministic: `sha256("{seed}/{id}")`.

## Source

- Raw pairs: `tmp-train/farm-pilot/pairs` (100 valid, 0 invalid at pack time)
- Manifest: `manifest.jsonl` (one JSON object per sample: id, split, relative image/notation paths, sha256, byte sizes)
- Meta: `dataset-meta.json`; id lists: `splits/{train,val,test}.txt`

## TODO (fill in before release)

- [ ] Provenance: where did the scores/images come from? License?
- [ ] Preprocessing: binarization, deskew, cropping, normalization?
- [ ] Intended use / known limitations (engraving styles, eras, noise)
- [ ] DVC remote: `dvc remote add -d storage <url>` then `dvc push`

## Reproduce

```bash
dataset-pack pack --input tmp-train/farm-pilot/pairs --out . --name sheet-music-pilot --seed 20261022
dvc repro
```
