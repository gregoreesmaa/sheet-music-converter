import sys
sys.path.insert(0, 'tmp-train/smt-upstream')
import torch
from transformers import PretrainedConfig
from smt_model.configuration_smt import SMTConfig
_o = SMTConfig.__init__
def _p(self, *a, **k):
    PretrainedConfig.__init__(self)
    _o(self, *a, **k)
SMTConfig.__init__ = _p
from smt_model import SMTModelForCausalLM
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
for mid in ['antoniorv6/smt-grandstaff']:
    cfg = SMTConfig.from_pretrained(mid)
    model = SMTModelForCausalLM(cfg)
    code_keys = set(model.state_dict().keys())
    ckpt = load_file(hf_hub_download(mid, 'model.safetensors'), device='cpu')
    ckpt_keys = set(ckpt.keys())
    print('code-only:', len(code_keys - ckpt_keys))
    print('ckpt-only:', len(ckpt_keys - code_keys))
    # structural compare: normalize names
    import re
    def norm(k):
        k = k.replace('cross_attention', 'cross_attn').replace('self_attention', 'self_attn')
        k = k.replace('.lq.', '.q_proj.').replace('.lk.', '.k_proj.').replace('.lv.', '.v_proj.')
        k = k.replace('out_layer', 'OUTLAYER')
        return k
    ck2 = sorted(norm(k) for k in ckpt_keys)
    co2 = sorted(norm(k) for k in code_keys)
    only_ck = [k for k in ck2 if k not in co2]
    only_co = [k for k in co2 if k not in ck2]
    print('after norm, ckpt-only:', only_ck)
    print('after norm, code-only:', only_co)
    # shape check on aligned pairs
    inv = {}
    for k in ckpt_keys:
        inv.setdefault(norm(k), []).append(k)
    ok = True
    for k in code_keys:
        n = norm(k)
        if n in inv:
            for ck in inv[n]:
                if tuple(ckpt[ck].shape) != tuple(model.state_dict()[k].shape):
                    print('SHAPE MISMATCH', ck, tuple(ckpt[ck].shape), k, tuple(model.state_dict()[k].shape))
                    ok = False
    print('shapes all match:', ok)
