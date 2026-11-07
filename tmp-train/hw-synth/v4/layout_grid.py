"""Contact sheet: 6 layout variants x (clean | hand-inked), page 1 each."""
import os
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "layout_renders")
CLEAN2 = os.path.join(HERE, "layout_renders2")  # fixed F lives here
HAND = os.path.join(HERE, "layout_hand")

VARIANTS = [
    ("A", "base (spatium 1.6, spacing 1.0)", "layout_renders"),
    ("B", "small-dense (spatium 1.3)", "layout_renders"),
    ("C", "big-loose (spatium 2.0)", "layout_renders"),
    ("D", "tight measures (spacing 0.75)", "layout_renders"),
    ("E", "wide measures (spacing 1.3)", "layout_renders"),
    ("F", "copyist breaks (irregular lines)", "layout_renders2"),
]

CELL_W, BAR, GUT = 760, 34, 8


def load(path, max_h):
    im = Image.open(path).convert("RGB")
    r = min(1.0, CELL_W / im.size[0], max_h / im.size[1])
    return im.resize((int(im.size[0] * r), int(im.size[1] * r)), Image.LANCZOS)


def main():
    rows = []
    for name, desc, clean_dir in VARIANTS:
        c = load(os.path.join(HERE, clean_dir, "ds0002lay_%s-1.png" % name), 1000)
        h = load(os.path.join(HAND, "ds0002lay_%s-1_hand.png" % name), 1000)
        rows.append((name, desc, c, h))
    rh = max(max(c.size[1], h.size[1]) for _, _, c, h in rows) + BAR
    W = GUT * 3 + CELL_W * 2
    grid = Image.new("RGB", (W, rh * len(rows)), "white")
    d = ImageDraw.Draw(grid)
    for i, (name, desc, c, h) in enumerate(rows):
        y = i * rh
        d.text((GUT, y + 8),
                 "%s %s -- clean (left) | hand-inked (right)"
                 % (name, desc), fill="black")
        grid.paste(c, (GUT, y + BAR))
        grid.paste(h, (GUT * 2 + CELL_W, y + BAR))
    out = os.path.join(HERE, "layout_grid.png")
    grid.save(out)
    print("wrote %s %s (%d rows)" % (out, grid.size, len(rows)), flush=True)


if __name__ == "__main__":
    main()
