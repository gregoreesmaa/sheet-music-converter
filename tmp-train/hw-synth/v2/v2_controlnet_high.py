"""Route 2b (v2): higher-strength ControlNet-canny img2img.

Same setup as v2_controlnet_canny.py; strengths 0.75 / 0.85 at full
conditioning scale 1.0. Canny anchors every stroke position, so higher
strength should add hand-ink rendering without moving notation.
Writes PNG + per-image JSON log into this v2/ dir. Read-only vs inputs.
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

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RENDERS = os.path.join(
    HERE, "..", "..", "..", "data-gen", "score-corpus", "big500-renders")

MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROL_ID = "lllyasviel/sd-controlnet-canny"
CONTROL_LICENSE = "Open RAIL-M (not GPL; see model card)"
PROMPT = ("handwritten sheet music manuscript, pen and ink on cream paper, "
          "hand-drawn staff lines, handwritten note heads and stems, "
          "slight ink bleed")
NEGATIVE = ("printed score, engraved music font, digital text, typeface, "
            "blurry, watermark, low quality, photograph of people")

JOBS = [
    ("v2_cnny_s075_c10", 0.75, 1.0),
    ("v2_cnny_s085_c10", 0.85, 1.0),
]
STEPS = 20
GUIDANCE = 7.5
SEED = 1234


def load_source():
    im = Image.open(os.path.join(RENDERS, "ds0002-1.png")).convert("RGB")
    w, h = im.size
    left = (w - 768) // 2
    top = int(h * 0.18)
    return im.crop((left, top, left + 768, top + 768))


def canny_rgb(pil_im):
    arr = np.array(pil_im)
    edges = cv2.Canny(arr, 100, 200)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def main():
    t0 = time.time()
    controlnet = ControlNetModel.from_pretrained(
        CONTROL_ID, torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        MODEL_ID, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16")
    pipe = pipe.to("cuda")
    sampler = type(pipe.scheduler).__name__
    print("model loaded in %.1fs (sampler=%s)" % (time.time() - t0, sampler),
          flush=True)
    init = load_source()
    control = canny_rgb(init)
    for stem, strength, scale in JOBS:
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=init,
                   control_image=control, strength=strength,
                   num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                   controlnet_conditioning_scale=scale,
                   generator=gen).images[0]
        dt = time.time() - t1
        out.save(os.path.join(HERE, stem + ".png"))
        params = {
            "route": "structure-guided ControlNet-canny img2img (high)",
            "model": MODEL_ID, "variant": "fp16",
            "controlnet": CONTROL_ID,
            "controlnet_license": CONTROL_LICENSE,
            "control_image": "v2_cnny_control_canny.png "
                             "(cv2.Canny 100/200 of same ds0002-1 crop)",
            "input": "ds0002-1.png (same 768x768 crop as probe, top=0.18h)",
            "input_size": list(init.size), "output_size": list(out.size),
            "prompt": PROMPT, "negative_prompt": NEGATIVE,
            "seed": SEED, "strength": strength,
            "controlnet_conditioning_scale": scale,
            "num_inference_steps": STEPS, "guidance_scale": GUIDANCE,
            "sampler": sampler,
            "seconds": round(dt, 1),
        }
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump(params, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
