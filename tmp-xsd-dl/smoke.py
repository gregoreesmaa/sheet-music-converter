"""Smoke: offline XSD validation of vendored MusicXML 3.1 XSD."""
import urllib.request

import xmlschema

ASSETS = 'converter/assembly-serialize/assets/musicxml-3.1'


def no_net(*a, **k):
    raise RuntimeError('network access attempted: %r' % (a,))


urllib.request.urlopen = no_net  # prove offline: any fetch raises

xs = xmlschema.XMLSchema(
    ASSETS + '/musicxml.xsd',
    locations=[('http://www.w3.org/XML/1998/namespace', ASSETS + '/xml.xsd'),
               ('http://www.w3.org/1999/xlink', ASSETS + '/xlink.xsd')])
print('schema loaded offline OK')

for f in ['data-gen/score-corpus/gate20/ground-truth/ds0072.musicxml',
          'data-gen/score-corpus/gate20/probe-ckpt13000/bridge/ds0072-3/'
          'ds0072-3.musicxml']:
    try:
        xs.validate(f)
        print('VALID  ', f)
    except Exception as e:  # noqa: BLE001
        errs = list(xs.iter_errors(f))[:6]
        print('INVALID', f, '(%d errors)' % len(errs))
        for er in errs:
            print('   ', er.path, '::', (er.reason or '')[:160])
