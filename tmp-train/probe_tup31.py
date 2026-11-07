import re
import xml.etree.ElementTree as ET

raw = open('data-gen/score-corpus/big500-renders/ds0409.musicxml',
           encoding='utf-8', errors='replace').read()
raw = re.sub(r'<!DOCTYPE[^>]*>', '', raw)
root = ET.fromstring(raw)
for part in root.findall('part'):
    if part.get('id') != 'P2':
        continue
    measures = part.findall('measure')
    for idx in (29, 30):
        m = measures[idx]
        print('=== P2 measure number=', m.get('number'))
        for note in m.findall('note'):
            desc = []
            p = note.find('pitch')
            if p is not None:
                desc.append('pitch=' + ''.join(x.text or '' for x in p))
            if note.find('rest') is not None:
                desc.append('REST')
            d = note.find('duration')
            if d is not None:
                desc.append('dur=' + (d.text or ''))
            v = note.find('voice')
            if v is not None:
                desc.append('v=' + (v.text or ''))
            for nn in note.findall('notations/tuplet'):
                desc.append('tuplet[' + (nn.get('type') or '?') + ']')
            print('   ', ' '.join(desc))
