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

def prepare_tokens(raw):
    # mirrors upstream prepare_data (the training-time tokenization)
    gt = raw.strip('\n ')
    import re
    gt = re.sub(r'(?<=\=)\d+', '', gt)
    gt = gt.replace(' ', ' <s> ').replace('\u00b7', '').replace('\t', ' <t> ').replace('\n', ' <b> ')
    return gt.split(' ')

ds = load_dataset('antoniorv6/grandstaff', split='train[:4]')
with torch.no_grad():
    for idx, s in enumerate(ds):
        ref = prepare_tokens(s['transcription'])
        ten = totensor(s['image']).unsqueeze(0).to(device)
        preds, _ = model.predict(ten, convert_to_str=True)
        hyp = [p for p in preds]
        cer = Levenshtein.distance(' '.join(hyp), ' '.join(ref)) / max(1, len(' '.join(ref)))
        ser = Levenshtein.distance(hyp, ref) / max(1, len(ref))
        print('sample %d: charCER=%.4f tokSER=%.4f ntok=%d/%d' % (idx, cer, ser, len(hyp), len(ref)))
