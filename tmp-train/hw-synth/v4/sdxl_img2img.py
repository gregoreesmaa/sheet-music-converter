"""SDXL img2img row: same source crop, strengths 0.15/0.30/0.40/0.60.

Base: stabilityai/stable-diffusion-xl-base-1.0 (fp16, CPU offload).
Deterministic: fixed seed -> torch.Generator; PNG + JSON log per level.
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
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "v2", "v2_source_crop.png")

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
PROMPT = ("handwritten sheet music manuscript, pen and ink on cream paper, "
          "hand-drawn staff lines, handwritten note heads and stems, "
          "slight ink bleed")
NEGATIVE = ("printed score, engraved music font, digital text, typeface, "
            "blurry, watermark, low quality, photograph of people")
STRENGTHS = {"low": 0.15, "med": 0.30, "high": 0.40, "scribbly": 0.60}
STEPS = 25
GUIDANCE = 7.5
SEED = 1234


def main():
    t0 = time.time()
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    init = Image.open(SRC).convert("RGB")
    assert init.size == (768, 768), init.size
    for level, strength in STRENGTHS.items():
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=init,
                   strength=strength, num_inference_steps=STEPS,
                   guidance_scale=GUIDANCE, generator=gen).images[0]
        dt = time.time() - t1
        stem = "sdxl_%s" % level
        out.save(os.path.join(HERE, stem + ".png"))
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump({
                "route": "SDXL img2img", "model": MODEL_ID,
                "input": "v2_source_crop.png (ds0002-1 768x768 band)",
                "level": level, "strength": strength,
                "num_inference_steps": STEPS, "guidance_scale": GUIDANCE,
                "seed": SEED, "seconds": round(dt, 1),
            }, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
