"""klein full pages: whole-page handwritten edits (no crops).

Inputs (resized to 768x1088, VAE-safe) from the same ds0002 score:
  klein_page_clean      <- big500-renders/ds0002-1.png (clean engraving)
  klein_page_hand       <- data-gen/hand-ink sample ds0002-1_hand.png
                           (v3_high full-page wobble + klein inkwork)
  klein_page_clean2     <- big500-renders/ds0002-2.png (second page)
Same redraw-by-hand prompt as the klein grid row, seed 1234.
Writes PNG + JSON log per page into tmp-train/hw-synth/v4-full/.
"""
import json
import os
import sys
import time
import types

try:
    import onnxruntime  # noqa: F401
except Exception:
    import importlib.machinery
    stub = types.ModuleType("onnxruntime")
    stub.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", loader=None)
    sys.modules["onnxruntime"] = stub

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUTD = os.path.join(HERE, "full")

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
PROMPT = ("redraw this sheet music page by hand with pen and ink on paper: "
          "hand-ruled staff lines, handwritten note heads, stems and beams, "
          "natural ink texture, keep every symbol exactly where it is")
JOBS = [
    ("klein_page_clean", os.path.join(
        ROOT, "data-gen", "score-corpus", "big500-renders", "ds0002-1.png")),
    ("klein_page_hand", os.path.join(
        ROOT, "data-gen", "hand-ink", "samples", "ds0002-1_hand.png")),
    ("klein_page_clean2", os.path.join(
        ROOT, "data-gen", "score-corpus", "big500-renders", "ds0002-2.png")),
]
SIZE = (768, 1088)
SEED = 1234


def main():
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    for stem, path in JOBS:
        init = Image.open(path).convert("RGB").resize(SIZE, Image.LANCZOS)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, image=init, generator=gen).images[0]
        dt = time.time() - t1
        out.save(os.path.join(OUTD, stem + ".png"))
        with open(os.path.join(OUTD, stem + "_params.json"), "w") as f:
            json.dump({
                "route": "FLUX.2 klein 4B full-page hand redraw",
                "model": MODEL_ID, "input": path,
                "input_resized_to": list(SIZE), "seed": SEED,
                "seconds": round(dt, 1),
            }, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    main()
