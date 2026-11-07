"""v3 levels: deterministic hand-ink at low/medium/high/scribbly strengths.

Same topology-preserving model as v3_hand_ink.py (seeded smooth remap +
ink jitter + paper grain; nothing deleted, labels still apply), with the
wobble amplitude / ink variance / grain turned up per level. Low reuses
the existing v3_hand_ink.png byte-for-byte (same seed + params); this
script writes only medium, high and scribbly.

Reads : ../v2/v2_source_crop.png (ds0002-1 768x768 band)
Writes: v3_med.png, v3_high.png, v3_scribbly.png (+ *_params.json),
        v3_levels_metrics.json
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "v2", "v2_source_crop.png")
SEED = 1234

LEVELS = {
    # name: (max_disp_px, field_sigma, ink_amp, ink_lo, grain)
    "v3_med": (3.0, 14.0, 0.10, 0.95, 1.6),
    "v3_high": (5.0, 10.0, 0.14, 0.93, 2.2),
    "v3_scribbly": (8.0, 8.0, 0.20, 0.90, 3.0),
}
INK_SIGMA = 40.0


def render(src_arr, seed, max_disp, field_sigma, ink_amp, ink_lo, grain_sig):
    rng = np.random.RandomState(seed)
    h, w, _ = src_arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    dx = ndimage.gaussian_filter(rng.randn(h, w), field_sigma)
    dy = ndimage.gaussian_filter(rng.randn(h, w), field_sigma)
    peak = max(abs(dx).max(), abs(dy).max())
    dx, dy = dx / peak * max_disp, dy / peak * max_disp
    my = np.clip(yy + dy, 0, h - 1).ravel()
    mx = np.clip(xx + dx, 0, w - 1).ravel()
    warped = np.empty_like(src_arr)
    for c in range(3):
        warped[:, :, c] = ndimage.map_coordinates(
            src_arr[:, :, c], [my, mx], order=0,
            mode="nearest").reshape(h, w)
    smooth = ndimage.gaussian_filter(rng.randn(h, w), INK_SIGMA)
    gain = np.clip(1.0 + ink_amp * smooth, ink_lo, 1.0 + ink_amp * 1.7)
    ink = np.empty_like(warped)
    for c in range(3):
        chan = warped[:, :, c]
        g = np.where(chan < 100.0, gain, np.maximum(gain, 1.0))
        ink[:, :, c] = 255.0 - (255.0 - chan) * g
    tint = np.array([1.0, 0.986, 0.945]).reshape(1, 1, 3)
    grain = rng.randn(h, w, 1) * grain_sig
    out = np.clip((ink - 128.0) * tint + 128.0 + grain, 0, 255)
    return out.astype(np.uint8), float(np.abs(dx).max() + abs(dy).max())


def dark_stats(src_g, out_g):
    s = src_g < 128
    recall = float(np.logical_and(s, out_g < 128).sum()) / float(s.sum())
    count_ratio = float((out_g < 128).sum()) / float(s.sum())
    mass_ratio = float((255 - out_g.astype(float)).sum()
                       / float((255 - src_g.astype(float)).sum()))
    return recall, count_ratio, mass_ratio


def main():
    src = Image.open(SRC).convert("RGB")
    assert src.size == (768, 768), src.size
    arr = np.array(src).astype(float)
    sg = np.array(src.convert("L"))
    # staff-space probe: median distance between strong row-profile peaks
    # on the source (sanity scale for the wobble amplitudes).
    prof = (np.array(src.convert("L")) < 128).mean(axis=1)
    peaks = [i for i in range(1, len(prof) - 1)
             if prof[i] > 0.25 and prof[i] >= prof[i - 1]
             and prof[i] >= prof[i + 1]]
    gaps = np.diff(sorted(peaks))
    staff = float(np.median(gaps[(gaps > 3) & (gaps < 40)]))
    print("source staff-space estimate: %.1f px" % staff, flush=True)
    summary = {}
    for name, (disp, fsig, iamp, ilo, gs
               ) in LEVELS.items():
        out, _ = render(arr, SEED, disp, fsig, iamp, ilo, gs)
        Image.fromarray(out).save(os.path.join(HERE, name + ".png"))
        og = np.array(Image.fromarray(out).convert("L"))
        recall, count_ratio, mass_ratio = dark_stats(sg, og)
        summary[name] = {
            "max_abs_displacement_px": disp,
            "field_sigma_px": fsig,
            "ink_amplitude": iamp,
            "grain_sigma": gs,
            "positional_dark_recall": round(recall, 4),
            "dark_count_ratio": round(count_ratio, 4),
            "ink_mass_ratio": round(mass_ratio, 4),
        }
        print("%s recall=%.4f count=%.4f mass=%.4f"
              % (name, recall, count_ratio, mass_ratio), flush=True)
        params = {
            "route": "deterministic hand-ink wobble (no generative model)",
            "input": "v2_source_crop.png (ds0002-1 768x768 band)",
            "seed": SEED,
            "level": name,
            "field_sigma_px": fsig,
            "max_abs_displacement_px": disp,
            "ink_amplitude": iamp,
            "grain_sigma": gs,
            "label_note": "topology-preserving: dark-count ratio %.4f "
                          "(nothing deleted); wobble <= %.1fpx"
                          % (count_ratio, disp),
        }
        with open(os.path.join(HERE, name + "_params.json"), "w") as f:
            json.dump(params, f, indent=2)
    with open(os.path.join(HERE, "v3_levels_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote v3 levels", flush=True)


if __name__ == "__main__":
    main()
