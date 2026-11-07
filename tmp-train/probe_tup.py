import re
import xml.etree.ElementTree as ET

raw = open('data-gen/score-corpus/big500-renders/ds0409.musicxml',
           encoding='utf-8', errors='replace').read()
raw = re.sub(r'<!DOCTYPE[^>]*>', '', raw)
root = ET.fromstring(raw)
ns = ''
for part in root.findall('part'):
    pid = part.get('id')
    if pid != 'P2':
        continue
    measures = part.findall('measure')
    m = measures[31]
    print('P2 measure number=', m.get('number'))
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
        tm = note.find('time-modification')
        if tm is not None:
            desc.append('tmod=' + '/'.join(
                (tm.findtext('actual-notes') or '?') + ':' +
                (tm.findtext('normal-notes') or '?')))
        for nn in note.findall('notations/tuplet'):
            desc.append('tuplet[' + (nn.get('type') or '?') + '#' +
                        (nn.get('number') or '-') + ']')
        print('   ', ' '.join(desc))
