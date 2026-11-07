import subprocess, sys, os, importlib

CANDIDATES = ['fdeb7c3', 'd25acd4', '9c410eb']
BASE = 'tmp-train/smt-gate/vermods'

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True)

for sha in CANDIDATES:
    d = os.path.join(BASE, 'ver_' + sha, 'smt_model')
    os.makedirs(d, exist_ok=True)
    open(os.path.join(BASE, 'ver_' + sha, '__init__.py'), 'w').write('')
    open(os.path.join(d, '__init__.py'), 'w').write('')
    for fn in ['modeling_smt.py', 'configuration_smt.py']:
        r = sh('git', '-C', 'tmp-train/smt-upstream', 'show', sha + ':smt_model/' + fn)
        if r.returncode != 0:
            print(sha, fn, 'MISSING')
            continue
        open(os.path.join(d, fn), 'w').write(r.stdout)
    print(sha, 'staged')

sys.path.insert(0, BASE)
from transformers import PretrainedConfig
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
ckpt = load_file(hf_hub_download('antoniorv6/smt-grandstaff', 'model.safetensors'), device='cpu')

for sha in CANDIDATES:
    pkg = 'ver_' + sha + '.smt_model.configuration_smt'
    try:
        cfgmod = importlib.import_module(pkg)
        Cfg = cfgmod.SMTConfig
        o = Cfg.__init__
        def _p(self, *a, _o=o, **k):
            PretrainedConfig.__init__(self)
            _o(self, *a, **k)
        Cfg.__init__ = _p
        cfg = Cfg.from_pretrained('antoniorv6/smt-grandstaff')
        mod = importlib.import_module('ver_' + sha + '.smt_model.modeling_smt')
        Cls = getattr(mod, 'SMTModelForCausalLM', None)
        if Cls is None:
            print(sha, 'no SMTModelForCausalLM, has:', [x for x in dir(mod) if 'SMT' in x or 'Model' in x])
            continue
        m = Cls(cfg)
        missing, unexpected = m.load_state_dict(ckpt, strict=False)
        print(sha, 'missing=%d unexpected=%d has_predict=%s' % (len(missing), len(unexpected), hasattr(m, 'predict')))
        if missing:
            print('   missing:', sorted(set(str(x) for x in missing))[:4])
        if unexpected:
            print('   unexpected:', sorted(set(str(x) for x in unexpected))[:4])
    except Exception as e:
        print(sha, 'ERROR', type(e).__name__, str(e)[:300])
