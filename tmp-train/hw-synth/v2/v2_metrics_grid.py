"""v2 metrics + comparison grid (plain PNGs, no repo-source modification).

Reads:  big500 ds0002-1.png, v1 probe outputs, v2 outputs, fontmatrix refs.
Writes: v2_source_crop.png, v2_ref_*.png, v2_detail_zoom.png,
        v2_metrics.json, v2_compare_grid.png  (all in this v2/ dir).
"""
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(HERE, "..")
RENDERS = os.path.join(
    HERE, "..", "..", "..", "data-gen", "score-corpus", "big500-renders")
FONTM = os.path.join(
    HERE, "..", "..", "..", "data-gen", "score-corpus", "renders-fontmatrix")

CROP = 768
PANEL = 384
BAR = 30


def band_crop(pil_im):
    w, h = pil_im.size
    left = (w - CROP) // 2
    top = int(h * 0.18)
    return pil_im.crop((left, top, left + CROP, top + CROP))


def gray(pil_im):
    return np.array(pil_im.convert("L"))

def edge_iou(a, b):
    ea = cv2.Canny(a, 100, 200) > 0
    eb = cv2.Canny(b, 100, 200) > 0
    inter = np.logical_and(ea, eb).sum()
    union = np.logical_or(ea, eb).sum()
    return float(inter) / float(max(union, 1))

def dark_recall(src, out):
    s = src < 128
    return float((np.logical_and(s, out < 128)).sum()) / float(max(s.sum(), 1))

def mad(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() / 255.0)


def main():
    src_full = Image.open(os.path.join(RENDERS, "ds0002-1.png")).convert("RGB")
    src = band_crop(src_full)
    src.save(os.path.join(HERE, "v2_source_crop.png"))
    sg = gray(src)

    variants = {
        "v1_s040": os.path.join(V1, "hw_ds0002-1_crop_s040.png"),
        "v1_s060": os.path.join(V1, "hw_ds0002-1_crop_s060.png"),
        "low_s015": os.path.join(HERE, "v2_low_s015.png"),
        "low_s020": os.path.join(HERE, "v2_low_s020.png"),
        "low_s025": os.path.join(HERE, "v2_low_s025.png"),
        "low_s030": os.path.join(HERE, "v2_low_s030.png"),
        "cnny_s050_c10": os.path.join(HERE, "v2_cnny_s050_c10.png"),
        "cnny_s050_c07": os.path.join(HERE, "v2_cnny_s050_c07.png"),
        "cnny_s065_c10": os.path.join(HERE, "v2_cnny_s065_c10.png"),
        "cnny_s075_c10": os.path.join(HERE, "v2_cnny_s075_c10.png"),
        "cnny_s085_c10": os.path.join(HERE, "v2_cnny_s085_c10.png"),
    }
    metrics = {}
    imgs = {}
    for name, path in variants.items():
        im = Image.open(path).convert("RGB")
        assert im.size == (CROP, CROP), (name, im.size)
        imgs[name] = im
        g = gray(im)
        metrics[name] = {
            "edge_iou_vs_source": round(edge_iou(sg, g), 4),
            "dark_pixel_recall": round(dark_recall(sg, g), 4),
            "mean_abs_diff": round(mad(sg, g), 4),
        }
    with open(os.path.join(HERE, "v2_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    for name, m in metrics.items():
        print("%-14s edgeIoU=%.4f darkRecall=%.4f MAD=%.4f"
              % (name, m["edge_iou_vs_source"], m["dark_pixel_recall"],
                 m["mean_abs_diff"]), flush=True)

    # Ceiling refs (read-only crops, different piece sample01, labelled).
    pet = band_crop(Image.open(
        os.path.join(FONTM, "sample01_Petaluma_PetalumaText-1.png")
        ).convert("RGB"))
    jaz = band_crop(Image.open(
        os.path.join(FONTM, "sample01_MuseJazz_MuseJazzText-1.png")
        ).convert("RGB"))
    pet.save(os.path.join(HERE, "v2_ref_petaluma.png"))
    jaz.save(os.path.join(HERE, "v2_ref_musejazz.png"))

    # Detail zoom: 192x192 beamed-chord band, src | low_s030 | cnny_s085.
    box = (220, 40, 412, 232)
    zoom = Image.new("RGB", (PANEL, PANEL), "white")
    cols3 = [("src", src),
             ("low_s030", imgs["low_s030"]),
             ("cnny_s085", imgs["cnny_s085_c10"])]
    d = ImageDraw.Draw(zoom)
    for i, (tag, im) in enumerate(cols3):
        zoom.paste(im.crop(box).resize((128, PANEL), Image.LANCZOS),
                   (i * 128, 0))
        d.text((i * 128 + 6, 4), tag, fill="red")
    zoom.save(os.path.join(HERE, "v2_detail_zoom.png"))

    # Grid, 4 cols x 4 rows.
    cells = [
        ("SOURCE ds0002-1", src),
        ("V1 probe s040 (lyrics garbled)", imgs["v1_s040"]),
        ("V1 probe s060 (melted?)", imgs["v1_s060"]),
        ("CEILING Petaluma font (diff piece)", pet),
        ("R1 low s015", imgs["low_s015"]),
        ("R1 low s020", imgs["low_s020"]),
        ("R1 low s025", imgs["low_s025"]),
        ("R1 low s030", imgs["low_s030"]),
        ("R2 cnny s050 c1.0", imgs["cnny_s050_c10"]),
        ("R2 cnny s050 c0.7", imgs["cnny_s050_c07"]),
        ("R2 cnny s065 c1.0", imgs["cnny_s065_c10"]),
        ("R2 cnny s075 c1.0", imgs["cnny_s075_c10"]),
        ("R2 cnny s085 c1.0 [BEST]", imgs["cnny_s085_c10"]),
        ("CEILING MuseJazz font (diff piece)", jaz),
        ("canny control map", Image.open(
            os.path.join(HERE, "v2_cnny_control_canny.png")).convert("RGB")),
        ("detail zoom src|best", zoom),
    ]
    cols, rows = 4, 4
    grid = Image.new("RGB", (cols * PANEL, rows * (PANEL + BAR)), "white")
    gd = ImageDraw.Draw(grid)
    for i, (label, im) in enumerate(cells):
        r, c = divmod(i, cols)
        x, y = c * PANEL, r * (PANEL + BAR)
        grid.paste(im.resize((PANEL, PANEL), Image.LANCZOS), (x, y))
        gd.text((x + 6, y + PANEL + 6), label, fill="black")
    grid.save(os.path.join(HERE, "v2_compare_grid.png"))
    print("wrote grid + metrics", flush=True)


if __name__ == "__main__":
    main()
