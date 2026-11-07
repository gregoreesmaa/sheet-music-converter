"""Scratch: re-render op59n3 manuscript at max-dim 2500 (child rendered thumbnails)."""
import fitz

SRC = "data-gen/score-corpus/handwritten-500/_staging/pdfs/PMLP04779-Op.59-3_Manuscript.pdf"
OUT = "data-gen/score-corpus/handwritten-500/_staging/raster/beethoven-op59n3"
MAXDIM = 2500

doc = fitz.open(SRC)
print("pages:", doc.page_count)
for i, page in enumerate(doc):
    r = page.rect
    z = MAXDIM / max(r.width, r.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z))
    pix.save(f"{OUT}/p{i + 1:03d}.png")
print("done")
