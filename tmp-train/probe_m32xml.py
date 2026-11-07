import re
import xml.etree.ElementTree as ET

xml = open('data-gen/score-corpus/big500-renders/ds0409.musicxml',
           encoding='utf-8', errors='replace').read()
# strip DTD for ElementTree
xml = re.sub(r'<!DOCTYPE[^>]*>', '', xml)
root = ET.fromstring(xml)
for part in root.findall('part'):
    pid = part.get('id')
    measures = part.findall('measure')
    print('part', pid, 'nmeas:', len(measures))
print('---- measure 32 (index 31), all parts ----')
for part in root.findall('part'):
    pid = part.get('id')
    m = part.findall('measure')[31]
    print('=== part', pid, 'measure number=', m.get('number'))
    for it in m:
        if it.tag == 'note':
            txt = []
            for c in it:
                if c.tag in ('pitch', 'rest', 'duration', 'type', 'voice', 'staff', 'chord', 'tie', 'grace'):
                    if c.tag == 'pitch':
                        txt.append('pitch=' + ''.join(x.text for x in c))
                    elif c.tag == 'tie':
                        txt.append('tie=' + c.get('type'))
                    elif c.tag == 'chord':
                        txt.append('CHORD')
                    elif c.tag == 'rest':
                        txt.append('REST')
                    else:
                        txt.append(c.tag + '=' + (c.text or ''))
            tm = it.find('time-modification')
            if tm is not None:
                txt.append('tuplet=' + '/'.join(x.text for x in tm))
            tup = [t for t in it.findall('notations') ]
            tn = []
            for nn in it.findall('notations/tuplet'):
                tn.append(nn.get('type') + '#' + (nn.get('number') or '?'))
            if tn:
                txt.append('bracket=' + ','.join(tn))
            print('   ', ' '.join(txt))
