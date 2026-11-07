import re

xml = open('data-gen/score-corpus/big500-renders/ds0409.musicxml',
           encoding='utf-8', errors='replace').read()
measures = [(m.start(), m.group(1))
            for m in re.finditer(r'<measure number="(\d+)"', xml)]
prints = [m.start() for m in re.finditer(r'newPage="yes"', xml)]
print('total measures:', len(measures), 'first:', measures[0][1],
      'last:', measures[-1][1])
mi = 0
for p in prints:
    while mi < len(measures) and measures[mi][0] < p:
        mi += 1
    print('newPage before measure:',
          measures[mi][1] if mi < len(measures) else None)
