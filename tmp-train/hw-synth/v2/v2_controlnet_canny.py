"""Route 2 (v2): structure-guided SD1.5 + ControlNet-canny img2img.

Control image = cv2 Canny edges of the same ds0002-1 768x768 crop used in
the probe and the v2 low-strength sweep (no controlnet_aux install needed).
Weights: lllyasviel/sd-controlnet-canny (Open RAIL-M licence, not GPL).
Only the needed safetensors weight + config are fetched into the shared
project-local HF cache. Writes PNG + per-image JSON log into this v2/ dir.
Read-only vs repo inputs.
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

# (out stem, strength, controlnet_conditioning_scale)
JOBS = [
    ("v2_cnny_s050_c10", 0.50, 1.0),
    ("v2_cnny_s065_c10", 0.65, 1.0),
    ("v2_cnny_s050_c07", 0.50, 0.7),
]
STEPS = 20
GUIDANCE = 7.5
SEED = 1234


def load_source():
    im = Image.open(os.path.join(RENDERS, "ds0002-1.png")).convert("RGB")
    w, h = im.size
    left = (w - 768) // 2
    top = int(h * 0.18)
    return im.crop((left, top, left + 768, top + 768))  # same crop as probe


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
    control.save(os.path.join(HERE, "v2_cnny_control_canny.png"))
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
            "route": "structure-guided ControlNet-canny img2img",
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
