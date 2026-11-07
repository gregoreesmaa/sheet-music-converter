"""Engraved render -> handwritten-style variant via local SD1.5 img2img.

Read-only w.r.t. repo inputs: reads PNGs from data-gen/score-corpus/big500-renders,
writes only into tmp-train/hw-synth/. Deterministic: fixed seed -> torch.Generator,
params JSON saved next to every output.
"""
import json
import os
import sys
import time

import sys
import types

try:
    import onnxruntime  # noqa: F401
except Exception:
    # venv pins onnxruntime 1.18 (NumPy-1.x build) next to numpy 2.5, so the
    # real import is broken venv-wide (pre-existing, not ours to fix here).
    # diffusers only needs the name at import time; we never use the ONNX
    # path, so a stub keeps shared deps untouched.
    import importlib.machinery
    stub = types.ModuleType("onnxruntime")
    stub.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", loader=None)
    sys.modules["onnxruntime"] = stub

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RENDERS = os.path.join(
    HERE, "..", "..", "data-gen", "score-corpus", "big500-renders")

MODEL_ID = "runwayml/stable-diffusion-v1-5"
PROMPT = ("handwritten sheet music manuscript, pen and ink on cream paper, "
          "hand-drawn staff lines, handwritten note heads and stems, "
          "slight ink bleed")
NEGATIVE = ("printed score, engraved music font, digital text, typeface, "
            "blurry, watermark, low quality, photograph of people")

JOBS = [
    # (input png, mode, out stem, strength, steps)
    ("ds0001-1.png", "page", "hw_ds0001-1_page_s035", 0.35, 20),
    ("ds0001-1.png", "page", "hw_ds0001-1_page_s055", 0.55, 20),
    ("ds0002-1.png", "crop", "hw_ds0002-1_crop_s040", 0.40, 20),
    ("ds0002-1.png", "crop", "hw_ds0002-1_crop_s060", 0.60, 20),
]
SEED = 1234


def load_source(name, mode):
    im = Image.open(os.path.join(RENDERS, name)).convert("RGB")
    if mode == "page":
        im = im.resize((768, 1088), Image.LANCZOS)  # ~aspect of 2481x3507, /8-aligned
    else:  # detail crop at native res, upper system band
        w, h = im.size
        left = (w - 768) // 2
        top = int(h * 0.18)
        im = im.crop((left, top, left + 768, top + 768))
    return im


def main():
    t0 = time.time()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe = pipe.to("cuda")
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    for src_name, mode, stem, strength, steps in JOBS:
        init = load_source(src_name, mode)
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=init,
                   strength=strength, num_inference_steps=steps,
                   guidance_scale=7.5, generator=gen).images[0]
        dt = time.time() - t1
        png_path = os.path.join(HERE, stem + ".png")
        out.save(png_path)
        params = {
            "model": MODEL_ID, "variant": "fp16",
            "input": src_name, "input_mode": mode,
            "input_size": list(init.size), "output_size": list(out.size),
            "prompt": PROMPT, "negative_prompt": NEGATIVE,
            "seed": SEED, "strength": strength,
            "num_inference_steps": steps, "guidance_scale": 7.5,
            "seconds": round(dt, 1),
        }
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump(params, f, indent=2)
        print("wrote %s %s in %.1fs" % (png_path, out.size, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
