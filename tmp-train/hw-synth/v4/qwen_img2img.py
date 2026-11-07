"""Qwen-Image-Edit row, v3-chained: same edit prompt applied to the four
v3 hand-ink levels as visual anchors (no strength knob on edit pipelines).

Base: Qwen/Qwen-Image-Edit-2511 (Apache 2.0). 30 steps + negative prompt
(the 10-step probe without negative prompt ignored the input and drew
marble). Sequential CPU offload; expect ~8-10 min per image on 16GB.
Deterministic via torch.Generator(seed 1234).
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
NEGATIVE = ("abstract art, marble texture, swirls, blurry, watermark, "
            "photograph of people, random shapes")
LEVELS = {"low": "v3_hand_ink.png", "med": "v3_med.png",
          "high": "v3_high.png", "scribbly": "v3_scribbly.png"}
STEPS = 30
SEED = 1234


def main():
    t0 = time.time()
    pipe = QwenImageEditPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    print("model loaded in %.1fs" % (time.time() - t0), flush=True)
    for level, init_name in LEVELS.items():
        init = Image.open(os.path.join(HERE, "..", "v3",
                                       init_name)).convert("RGB")
        assert init.size == (768, 768), (init_name, init.size)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        t1 = time.time()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=init,
                   num_inference_steps=STEPS, generator=gen).images[0]
        dt = time.time() - t1
        stem = "qwen_%s" % level
        out.save(os.path.join(HERE, stem + ".png"))
        with open(os.path.join(HERE, stem + "_params.json"), "w") as f:
            json.dump({
                "route": "Qwen-Image-Edit of v3 hand-ink level",
                "model": MODEL_ID,
                "input": "v3/%s (ds0002-1 band, %s)" % (init_name, level),
                "level": level, "num_inference_steps": STEPS,
                "seed": SEED, "seconds": round(dt, 1),
            }, f, indent=2)
        print("wrote %s in %.1fs" % (stem, dt), flush=True)


if __name__ == "__main__":
    sys.exit(main())
