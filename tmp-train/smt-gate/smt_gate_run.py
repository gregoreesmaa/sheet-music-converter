"""Zero-shot SMT inference over gate20 DEV-probe system crops (never test-probe).

Usage: smt_gate_run.py <model_id> <crop_dir> <out_dir>
Writes <out_dir>/<crop-stem>.json per crop: {model, crop, seconds, ntokens, text}.
Skips crops with an existing output (resume). Inference only; no training.
"""
import sys, os, time, json, glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vermods'))
import torch
from PIL import Image
from torchvision import transforms
import numpy as np
from transformers import PretrainedConfig
from ver_d25acd4.smt_model.configuration_smt import SMTConfig

_o = SMTConfig.__init__
def _p(self, *a, _o=_o, **k):
    PretrainedConfig.__init__(self)
    _o(self, *a, **k)
SMTConfig.__init__ = _p
from ver_d25acd4.smt_model.modeling_smt import SMTModelForCausalLM
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load


def convert_img_to_tensor(image):
    t = transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()])
    return t(np.asarray(image))


def main():
    model_id, crop_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = SMTConfig.from_pretrained(model_id)
    model = SMTModelForCausalLM(config)
    state = safetensors_load(hf_hub_download(model_id, 'model.safetensors'), device='cpu')
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    crops = sorted(glob.glob(os.path.join(crop_dir, '*.png')))
    print('model %s crops %d' % (model_id, len(crops)), flush=True)
    done = 0
    with torch.no_grad():
        for c in crops:
            stem = os.path.splitext(os.path.basename(c))[0]
            op = os.path.join(out_dir, stem + '.json')
            if os.path.exists(op):
                done += 1
                continue
            img = Image.open(c).convert('L')
            t = convert_img_to_tensor(img).unsqueeze(0).to(device)
            t0 = time.time()
            preds, _ = model.predict(t, convert_to_str=True)
            dt = time.time() - t0
            text = ''.join(preds).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
            tmp = op + '.tmp'
            json.dump({'model': model_id, 'crop': c, 'seconds': round(dt, 2),
                       'ntokens': len(preds), 'text': text}, open(tmp, 'w'))
            os.replace(tmp, op)
            done += 1
            print('  [%d/%d] %s %.1fs %d tok' % (done, len(crops), stem, dt, len(preds)), flush=True)


if __name__ == '__main__':
    main()
