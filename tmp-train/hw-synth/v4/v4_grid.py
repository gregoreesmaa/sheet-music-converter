"""Full grid v2: rows = models (+ combos), columns = levels, plus zoom strip.

Same-source ds0002-1 band everywhere. Each row: label + 4 cells at 448px
+ a zoom column (top = LOW chord-band zoom, bottom = SCRIBBLY zoom) so
handwriting texture is visible, not just layout. Rows are included only
when all four level cells exist on disk; the script prints which rows
made it. Writes: hw_grid_all.png
"""
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "..", "v3")
V2 = os.path.join(HERE, "..", "v2")
V1 = os.path.join(HERE, "..")

CANDIDATE_ROWS = [
    ("v3 hand-ink (determ.)", [os.path.join(V3, n) for n in
     ("v3_hand_ink.png", "v3_med.png", "v3_high.png", "v3_scribbly.png")]),
    ("SD1.5 plain img2img", [os.path.join(V2, "v2_low_s015.png"),
     os.path.join(V2, "v2_low_s030.png"),
     os.path.join(V1, "hw_ds0002-1_crop_s040.png"),
     os.path.join(V1, "hw_ds0002-1_crop_s060.png")]),
    ("SD1.5 + ControlNet", [os.path.join(V2, n) for n in
     ("v2_cnny_s050_c10.png", "v2_cnny_s065_c10.png",
      "v2_cnny_s075_c10.png", "v2_cnny_s085_c10.png")]),
    ("SDXL img2img", [os.path.join(HERE, "sdxl_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
    ("Z-Image Turbo", [os.path.join(HERE, "zimage_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
    ("FLUX.2 klein (v3-anchored)", [os.path.join(HERE, "klein_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
    ("Qwen-Edit (v3-anchored)", [os.path.join(HERE, "qwen_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
    ("SDXL over v3 anchors", [os.path.join(HERE, "sdxl_v3_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
    ("Z-Image over v3 anchors", [os.path.join(HERE, "zimage_v3_%s.png" % lv)
                       for lv in ("low", "med", "high", "scribbly")]),
]
COLS = ["LOW", "MEDIUM", "HIGH", "SCRIBBLY"]
CELL = 448
BAR = 36
GUTTER = 190
ZOOMBOX = (220, 40, 412, 232)


def main():
    rows = [(label, cells) for label, cells in CANDIDATE_ROWS
            if all(os.path.exists(c) for c in cells)]
    missing = [label for label, cells in CANDIDATE_ROWS
               if not all(os.path.exists(c) for c in cells)]
    print("rows in grid: %s" % [r for r, _ in rows], flush=True)
    print("rows missing cells: %s" % missing, flush=True)
    W = GUTTER + 4 * CELL + CELL
    H = BAR + len(rows) * (CELL + BAR)
    grid = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(grid)
    for j, name in enumerate(COLS):
        d.text((GUTTER + j * CELL + 6, 8), name, fill="black")
    d.text((GUTTER + 4 * CELL + 6, 8), "ZOOM low/scribbly", fill="black")
    for i, (label, cells) in enumerate(rows):
        y = BAR + i * (CELL + BAR)
        d.text((6, y + 6), label, fill="black")
        is_qwen = label.startswith("Qwen")
        ims = []
        for j, path in enumerate(cells):
            im = Image.open(path).convert("RGB")
            if im.size != (768, 768):
                print("note: %s is %s, resizing to 768 for grid" % (
                    os.path.basename(path), im.size), flush=True)
                im = im.resize((768, 768), Image.LANCZOS)
            ims.append(im)
            grid.paste(im.resize((CELL, CELL), Image.LANCZOS),
                       (GUTTER + j * CELL, y))
            if is_qwen and j == 1:
                d.text((GUTTER + j * CELL + 6, y + 6),
                       "IGNORED INPUT (see report)", fill="red")
        for k, src_im in enumerate((ims[0], ims[3])):
            z = src_im.crop(ZOOMBOX).resize((CELL, CELL // 2),
                                            Image.LANCZOS)
            grid.paste(z, (GUTTER + 4 * CELL, y + k * (CELL // 2)))
    out = os.path.join(HERE, "hw_grid_all.png")
    grid.save(out)
    print("wrote %s %s (%d rows)" % (out, grid.size, len(rows)), flush=True)


if __name__ == "__main__":
    main()
