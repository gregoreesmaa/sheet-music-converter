"""Qwen-Image-Edit feasibility probe: single edit of the v3_med anchor.

Base: Qwen/Qwen-Image-Edit-2511 (Apache 2.0, ~20B). Sequential CPU
offload; 10 steps; seed 1234. If this single image is impractical on a
16GB card, the row is documented as blocked with measured numbers.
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
from diffusers import QwenImageEditPipeline
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
PROMPT = ("redraw this sheet music page by hand with pen and ink on paper: "
          "hand-ruled staff lines, handwritten note heads, stems and beams, "
          "natural ink texture, keep every symbol exactly where it is")
SEED = 1234
STEPS = 10


def main():
    t0 = time.time()
    pipe = QwenImageEditPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    init = Image.open(os.path.join(HERE, "..", "v3",
                                   "v3_med.png")).convert("RGB")
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    t1 = time.time()
    out = pipe(prompt=PROMPT, image=init,
               num_inference_steps=STEPS, generator=gen).images[0]
    dt = time.time() - t1
    out.save(os.path.join(HERE, "qwen_probe.png"))
    with open(os.path.join(HERE, "qwen_probe_params.json"), "w") as f:
        json.dump({"route": "Qwen-Image-Edit probe", "model": MODEL_ID,
                   "input": "v3_med.png", "steps": STEPS, "seed": SEED,
                   "seconds": round(dt, 1)}, f, indent=2)
    print("wrote qwen_probe in %.1fs" % dt, flush=True)


if __name__ == "__main__":
    sys.exit(main())
