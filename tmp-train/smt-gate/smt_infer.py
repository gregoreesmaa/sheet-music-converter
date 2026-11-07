import sys, time, glob
sys.path.insert(0, 'tmp-train/smt-upstream')
import torch
from PIL import Image
from torchvision import transforms
from transformers import PretrainedConfig
# Inference code pinned to upstream commit d25acd4: its module attribute
# names (input_attention/ffNet/out_layer/...) match the HF checkpoints
# byte-exactly (strict load: 0 missing, 0 unexpected). Later master
# refactors renamed those modules, so master code mis-loads the weights.
# Staged under vermods/ via git-show; the upstream clone itself is untouched.
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'vermods'))
from ver_d25acd4.smt_model.configuration_smt import SMTConfig

# Shim: upstream SMTConfig.__init__ never calls super().__init__(), which
# transformers 4.43 tolerated. On transformers 5.x the base sets internal
# attrs (e.g. _experts_implementation_internal) that from_pretrained reads.
# Pre-run the base init; model values then override. Upstream clone untouched.
_orig_smtconfig_init = SMTConfig.__init__
def _patched_smtconfig_init(self, *args, **kwargs):
    PretrainedConfig.__init__(self)
    _orig_smtconfig_init(self, *args, **kwargs)
SMTConfig.__init__ = _patched_smtconfig_init
from ver_d25acd4.smt_model.modeling_smt import SMTModelForCausalLM

def convert_img_to_tensor(image):
    # Same as smt-upstream data_augmentation.convert_img_to_tensor
    # (inline to avoid the skimage-dependent transforms_custom import,
    # which is only needed for training-time augmentation).
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Grayscale(),
        transforms.ToTensor(),
    ])
    import numpy as np
    return transform(np.asarray(image))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device)
model_id = sys.argv[1]
crops = sys.argv[2:]
# Manual load: transformers 5.x from_pretrained finalize
# (mark_tied_weights_as_initialized) assumes a newer model API than this
# 4.43-era custom model implements. Config shim above + direct state load.
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load
config = SMTConfig.from_pretrained(model_id)
model = SMTModelForCausalLM(config)
state = safetensors_load(hf_hub_download(model_id, 'model.safetensors'), device='cpu')
model.load_state_dict(state, strict=True)
print('state load: strict OK')
model.to(device)
model.eval()
print('loaded', model_id)
for c in crops:
    img = Image.open(c).convert('L')
    t = convert_img_to_tensor(img).unsqueeze(0).to(device)
    print(c, 'tensor:', tuple(t.shape))
    t0 = time.time()
    with torch.no_grad():
        preds, _ = model.predict(t, convert_to_str=True)
    dt = time.time() - t0
    s = ''.join(preds).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
    print('  time %.1fs, %d tokens, %d chars' % (dt, len(preds), len(s)))
    print('  head:', repr(s[:300]))
