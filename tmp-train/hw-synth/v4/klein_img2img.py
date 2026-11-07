"""FLUX.2 klein 4B row, v3-chained: same fixed edit prompt applied to the
four v3 hand-ink levels as visual anchors.

Base: black-forest-labs/FLUX.2-klein-4B (Apache 2.0). Flux2KleinPipeline
takes (image, prompt) with no strength knob, so the low/med/high/scribbly
gradient comes from the v3 init (1.6/3/5/8px wobble) while klein supplies
the handwriting inkwork. Deterministic via torch.Generator(seed 1234).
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

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
PROMPT = ("redraw this sheet music page by hand with pen and ink on paper: "
          "hand-ruled staff lines, handwritten note heads, stems and beams, "
          "natural ink texture, keep every symbol exactly where it is")
LEVELS = {"low": "v3_hand_ink.png", "med": "v3_med.png",
          "high": "v3_high.png", "scribbly": "v3_scribbly.png"}
SEED = 1234


def main():
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    for level, init_name in LEVELS.items():
        init = Image.open(os.path.join(HERE, "..", "v3",
                                       init_name)).convert("RGB")
        assert init.size == (768, 768), (init_name, init.size)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, image=init,
                   generator=gen).images[0]
        dt = time.time() - t1
        stem = "klein_%s" % level
        out.save(os.path.join(HERE, stem + ".png"))
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump({
                "route": "FLUX.2 klein 4B edit of v3 hand-ink level",
                "model": MODEL_ID,
                "input": "v3/%s (ds0002-1 band, %s)" % (init_name, level),
                "level": level, "seed": SEED,
                "seconds": round(dt, 1),
            }, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
