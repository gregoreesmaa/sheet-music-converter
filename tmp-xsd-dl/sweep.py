"""Full sweep: all 29 packed gate hyps vs vendored 3.1 XSD (offline)."""
import glob
import os
import urllib.request

import xmlschema

ASSETS = 'converter/assembly-serialize/assets/musicxml-3.1'


def no_net(*a, **k):
    raise RuntimeError('network access attempted: %r' % (a,))


urllib.request.urlopen = no_net

xs = xmlschema.XMLSchema(
    ASSETS + '/musicxml.xsd',
    locations=[('http://www.w3.org/XML/1998/namespace', ASSETS + '/xml.xsd'),
               ('http://www.w3.org/1999/xlink', ASSETS + '/xlink.xsd')])

files = sorted(glob.glob('data-gen/score-corpus/gate20/probe-ckpt13000/'
                         'bridge/*/*.musicxml'))
print('files:', len(files))
npass = 0
for f in files:
    errs = list(xs.iter_errors(f))[:4]
    tag = os.path.basename(os.path.dirname(f))
    if not errs:
        npass += 1
        print('VALID  ', tag)
    else:
        print('INVALID', tag, '(%d errors)' % len(errs))
        for er in errs:
            print('    ', er.path, '::', (er.reason or '')[:150])
print('xsd_valid_pages: %d / %d' % (npass, len(files)))
