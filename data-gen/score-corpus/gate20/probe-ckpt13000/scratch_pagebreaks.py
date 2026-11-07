import xml.etree.ElementTree as ET
import glob, os
for f in sorted(glob.glob('data-gen/score-corpus/gate20/ground-truth/*.musicxml')):
    t = ET.parse(f).getroot()
    nmeas = 0
    breaks = []
    for m in t.iter('measure'):
        nmeas += 1
        for pr in m.findall('print'):
            if pr.get('new-page') == 'yes':
                breaks.append(m.get('number'))
    print(os.path.basename(f), 'measures=', nmeas, 'newpage=', breaks)
