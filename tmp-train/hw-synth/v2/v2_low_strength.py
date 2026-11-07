"""Route 1 (v2): low-strength SD1.5 img2img sweep on the same ds0002-1 crop.

Same model/prompt/seed/steps as tmp-train/hw-synth/sd_img2img.py, only
strength varies: 0.15 / 0.20 / 0.25 / 0.30. Writes PNG + per-image JSON log
(model, strength, seed, sampler) into this v2/ dir. Read-only vs repo inputs.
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
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RENDERS = os.path.join(
    HERE, "..", "..", "..", "data-gen", "score-corpus", "big500-renders")

MODEL_ID = "runwayml/stable-diffusion-v1-5"
PROMPT = ("handwritten sheet music manuscript, pen and ink on cream paper, "
          "hand-drawn staff lines, handwritten note heads and stems, "
          "slight ink bleed")
NEGATIVE = ("printed score, engraved music font, digital text, typeface, "
            "blurry, watermark, low quality, photograph of people")

STRENGTHS = [0.15, 0.20, 0.25, 0.30]
STEPS = 20
GUIDANCE = 7.5
SEED = 1234


def load_source():
    im = Image.open(os.path.join(RENDERS, "ds0002-1.png")).convert("RGB")
    w, h = im.size
    left = (w - 768) // 2
    top = int(h * 0.18)
    return im.crop((left, top, left + 768, top + 768))  # same crop as probe


def main():
    t0 = time.time()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe = pipe.to("cuda")
    sampler = type(pipe.scheduler).__name__
    print("model loaded in %.1fs (sampler=%s)" % (time.time() - t0, sampler),
          flush=True)
    init = load_source()
    for strength in STRENGTHS:
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=init,
                   strength=strength, num_inference_steps=STEPS,
                   guidance_scale=GUIDANCE, generator=gen).images[0]
        dt = time.time() - t1
        stem = "v2_low_s%03d" % round(strength * 100)
        out.save(os.path.join(HERE, stem + ".png"))
        params = {
            "route": "low-strength img2img",
            "model": MODEL_ID, "variant": "fp16",
            "input": "ds0002-1.png (same 768x768 crop as probe, top=0.18h)",
            "input_size": list(init.size), "output_size": list(out.size),
            "prompt": PROMPT, "negative_prompt": NEGATIVE,
            "seed": SEED, "strength": strength,
            "num_inference_steps": STEPS, "guidance_scale": GUIDANCE,
            "sampler": sampler,
            "seconds": round(dt, 1),
        }
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump(params, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
