"""Combo rows: Z-Image Turbo img2img over the four v3 hand-ink anchors.

Same settings as zimage_img2img.py, but init = v3 level image and
strength fixed at 0.30; the gradient comes from the v3 anchor.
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
from diffusers import ZImageImg2ImgPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "..", "v3")

MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
PROMPT = ("handwritten sheet music manuscript, pen and ink on cream paper, "
          "hand-drawn staff lines, handwritten note heads and stems, "
          "slight ink bleed")
LEVELS = {"low": "v3_hand_ink.png", "med": "v3_med.png",
          "high": "v3_high.png", "scribbly": "v3_scribbly.png"}
STRENGTH = 0.30
STEPS = 8
SEED = 1234


def main():
    t0 = time.time()
    pipe = ZImageImg2ImgPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    for level, init_name in LEVELS.items():
        init = Image.open(os.path.join(V3, init_name)).convert("RGB")
        assert init.size == (768, 768), (init_name, init.size)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, image=init, strength=STRENGTH,
                   num_inference_steps=STEPS, generator=gen).images[0]
        dt = time.time() - t1
        stem = "zimage_v3_%s" % level
        out.save(os.path.join(HERE, stem + ".png"))
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump({
                "route": "Z-Image-Turbo img2img over v3 hand-ink anchor",
                "model": MODEL_ID, "input": "v3/%s" % init_name,
                "level": level, "strength": STRENGTH,
                "num_inference_steps": STEPS,
                "seed": SEED, "seconds": round(dt, 1),
            }, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
