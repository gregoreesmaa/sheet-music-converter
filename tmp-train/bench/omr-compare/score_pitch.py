#!/usr/bin/env python3
"""Pitch-set F1 of candidate MusicXML outputs vs per-page ground truth.

Same 7 degraded pages for every system. Ground truth pages come from
splitting the score MusicXML at <print new-page="yes"> markers.
Honest by construction: no rhythm, no alignment, just which pitches
appear on each page. A seeded random-diatonic baseline shows the
chance level any placeholder scheme scores without reading the image.

Usage (host .venv or any python3):
  python score_pitch.py --render DIR --ours DIR --oemer DIR
"""
import argparse
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter

STEMS = ['ds0001-1_d0', 'ds0001-2_d0', 'ds0001-3_d0',
         'ds0005-1_d0', 'ds0005-2_d0', 'ds0005-3_d0', 'ds0005-4_d0']
VOCAB = [(s, o) for s in 'ABCDEFG' for o in ('4', '5')]


def pitched(path):
    out = []
    for n in ET.parse(path).getroot().iter('note'):
        pr = n.find('pitch')
        if pr is not None:
            out.append((pr.findtext('step'), pr.findtext('alter') or '0',
                        pr.findtext('octave')))
    return out


def gt_pages(score, render):
    root = ET.parse(os.path.join(render, score + '.musicxml')).getroot()
    pages = {}
    for part in root.findall('part'):
        meas = list(part.findall('measure'))
        brk = [i for i, m in enumerate(meas)
               if m.find(".//print[@new-page='yes']") is not None]
        for i, m in enumerate(meas):
            pg = 1 + sum(1 for b in sorted(brk) if i >= b)
            for n in m.findall('note'):
                pr = n.find('pitch')
                if pr is not None:
                    pages.setdefault(pg, []).append(
                        (pr.findtext('step'), pr.findtext('alter') or '0',
                         pr.findtext('octave')))
    return pages


def f1(gt, hyp):
    g, h = Counter(gt), Counter(hyp)
    tp = sum(min(g[k], h[k]) for k in g)
    if not g or not h:
        return 0.0, len(gt), len(hyp), tp
    p = tp / sum(h.values())
    r = tp / sum(g.values())
    return (2 * p * r / (p + r) if p + r else 0.0), len(gt), len(hyp), tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--oemer', required=True)
    ap.add_argument('--stems', default=','.join(STEMS))
    a = ap.parse_args()
    stems = a.stems.split('.')
    gt_cache, rows = {}, []
    for stem in stems:
        score, pg = stem.split('-')[0], int(stem.split('-')[1].split('_')[0])
        gt_cache.setdefault(score, gt_pages(score, a.render))
        g = gt_cache[score][pg]
        o = pitched(os.path.join(a.ours, stem + '.musicxml'))
        cand = glob_oemer(a.oemer, stem)
        m = {'page': stem, 'gt': len(g)}
        m['ours_n'], m['ours_f1'] = len(o), f1(g, o)[0]
        if cand:
            h = pitched(cand)
            m['oemer_n'], m['oemer_f1'] = len(h), f1(g, h)[0]
        else:
            m['oemer_n'], m['oemer_f1'] = 0, 0.0
        r = random.Random(7)
        fake = [(s, '0', o) for s, o in (r.choice(VOCAB) for _ in o)]
        m['chance_f1'] = f1(g, fake)[0]
        rows.append(m)
    print(f"{'page':12} {'gt':>5} {'ours':>5} {'oursF1':>7} "
          f"{'oemer':>6} {'oemerF1':>8} {'chance':>7}")
    for m in rows:
        print(f"{m['page']:12} {m['gt']:5} {m['ours_n']:5} {m['ours_f1']:7.3f} "
              f"{m['oemer_n']:6} {m['oemer_f1']:8.3f} {m['chance_f1']:7.3f}")


def glob_oemer(d, stem):
    import glob as g
    hits = g.glob(os.path.join(d, stem + '*.musicxml'))
    return sorted(hits)[0] if hits else None


main()
