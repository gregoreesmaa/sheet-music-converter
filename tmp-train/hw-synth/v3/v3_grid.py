"""Grid: rows = models, columns = handwritten-ness levels.

Rows: v3 deterministic hand-ink / SD1.5 plain img2img / SD1.5 + ControlNet.
Cols: low / medium / high / scribbly. All cells are the same ds0002-1
768x768 band (v1 crops share the v2 geometry).
Writes: hw_grid.png (cells at 384px + labels).
"""
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "v2")
V1 = os.path.join(HERE, "..")

ROWS = [
    ("v3 hand-ink (determ.)", [
        "v3_hand_ink.png", "v3_med.png", "v3_high.png", "v3_scribbly.png"]),
    ("SD1.5 plain img2img", [
        os.path.join(V2, "v2_low_s015.png"),
        os.path.join(V2, "v2_low_s030.png"),
        os.path.join(V1, "hw_ds0002-1_crop_s040.png"),
        os.path.join(V1, "hw_ds0002-1_crop_s060.png")]),
    ("SD1.5 + ControlNet", [
        os.path.join(V2, "v2_cnny_s050_c10.png"),
        os.path.join(V2, "v2_cnny_s065_c10.png"),
        os.path.join(V2, "v2_cnny_s075_c10.png"),
        os.path.join(V2, "v2_cnny_s085_c10.png")]),
]
COLS = ["LOW", "MEDIUM", "HIGH", "SCRIBBLY"]
CELL = 384
BAR = 34
GUTTER = 150


def main():
    grid = Image.new("RGB", (GUTTER + 4 * CELL, BAR + 3 * (CELL + BAR)),
                     "white")
    d = ImageDraw.Draw(grid)
    for j, name in enumerate(COLS):
        d.text((GUTTER + j * CELL + 6, 8), name, fill="black")
    for i, (row, cells) in enumerate(ROWS):
        y = BAR + i * (CELL + BAR)
        d.text((6, y + 6), row, fill="black")
        for j, rel in enumerate(cells):
            path = rel if os.path.isabs(rel) else os.path.join(HERE, rel)
            im = Image.open(path).convert("RGB")
            assert im.size == (768, 768), (rel, im.size)
            grid.paste(im.resize((CELL, CELL), Image.LANCZOS),
                       (GUTTER + j * CELL, y))
    out = os.path.join(HERE, "hw_grid.png")
    grid.save(out)
    print("wrote", out, grid.size, flush=True)


if __name__ == "__main__":
    main()
