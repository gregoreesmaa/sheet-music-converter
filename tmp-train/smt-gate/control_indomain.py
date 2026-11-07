"""In-distribution control: 2 GrandStaff train images -> inference -> SMT CER.

Proves the harness (preprocess + pinned code + weights) reproduces strong
in-domain transcription, so gate-page failures are domain gap, not harness bug.
"""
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
import Levenshtein

device = 'cuda' if torch.cuda.is_available() else 'cpu'
mid = 'antoniorv6/smt-grandstaff'
config = SMTConfig.from_pretrained(mid)
model = SMTModelForCausalLM(config)
model.load_state_dict(safetensors_load(hf_hub_download(mid, 'model.safetensors')), strict=True)
model.to(device).eval()

def totensor(img):
    t = transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()])
    return t(np.asarray(img.convert('RGB')))

ds = load_dataset('antoniorv6/grandstaff', split='train[:2]')
model.eval()
import torch as T
with T.no_grad():
    for idx, s in enumerate(ds):
        img = s['image']
        gt = s['transcription'].strip('\n ')
        gt = gt.replace(' ', ' <s> ').replace('\t', ' <t> ').replace('\n', ' <b> ')
        ten = totensor(img).unsqueeze(0).to(device)
        preds, _ = model.predict(ten, convert_to_str=True)
        hyp = ''.join(preds).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
        cer = Levenshtein.distance(hyp, gt) / max(1, len(gt))
        print('sample %d: CER=%.4f img=%s hyp_len=%d gt_len=%d' % (idx, cer, img.size, len(hyp), len(gt)))
