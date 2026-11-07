import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vermods'))
import torch, numpy as np
from PIL import Image
from torchvision import transforms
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
from datasets import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
mid = 'antoniorv6/smt-grandstaff'
config = SMTConfig.from_pretrained(mid)
model = SMTModelForCausalLM(config)
model.load_state_dict(safetensors_load(hf_hub_download(mid, 'model.safetensors')), strict=True)
model.to(device).eval()

def totensor(img):
    t = transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()])
    return t(np.asarray(img.convert('RGB')))

ds = load_dataset('antoniorv6/grandstaff', split='train[:1]')
s = ds[0]
gt = s['transcription'].strip('\n ')
gt_proc = gt.replace(' ', ' <s> ').replace('\t', ' <t> ').replace('\n', ' <b> ')
ten = totensor(s['image']).unsqueeze(0).to(device)
print('tensor', tuple(ten.shape), 'min', float(ten.min()), 'max', float(ten.max()))
with torch.no_grad():
    preds, out = model.predict(ten, convert_to_str=True)
print('ntokens:', len(preds))
print('HYP:', repr(''.join(preds)[:500]))
print('GT :', repr(gt_proc[:500]))
print('last hyp toks:', preds[-5:])
print('w2i bos/eos:', config.w2i.get('<bos>'), config.w2i.get('<eos>'))
