#!/usr/bin/env python3
"""Derive a piano-only score from a voice+piano MusicXML ground truth.

Keeps part P2 (Piano), drops P1 (Voice). Page breaks ride on the kept
part's own <print new-page> markers, so per-page scoring still works.
"""
import sys
import xml.etree.ElementTree as ET

src, dst, keep = sys.argv[1], sys.argv[2], sys.argv[3]
t = ET.parse(src)
root = t.getroot()
pl = root.find('part-list')
if pl is not None:
    for p in pl.findall('score-part'):
        if p.get('id') != keep:
            pl.remove(p)
for part in root.findall('part'):
    if part.get('id') != keep:
        root.remove(part)
t.write(dst, encoding='unicode', xml_declaration=True)
print(f'wrote {dst}')
