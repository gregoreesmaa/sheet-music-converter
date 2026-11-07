#!/usr/bin/env python3
"""T1.3: held-out gate20 dev system reference set builder.

Reads ``data-gen/score-corpus/gate20/gate_manifest.json`` and filters
strictly to ``split == "dev"`` pages (manifest value ``"dev-probe"``;
``"test-probe"`` pages are never opened, read, or cropped). For each
scored dev page:

* takes the page's per-system measure spans from
  ``assembly-serialize system-breaks`` on the score's ground-truth
  ``.musicxml`` (rendered page N == musicxml page N; notation-free
  trailing pages yield zero spans and are skipped),
* crops the matching system strips from
  ``gate20/clean/<id>.png`` and ``gate20/degraded/<id>_degraded.jpg``
  into ``sys-dev/clean/`` + ``sys-dev/degraded/`` (neural staff-aware
  bands from the shared rownet_v2 detector via build_sys_data import,
  same fractions on both images so clean/degraded stay correspondent
  by construction; equal-slice fallback per page when grouping is
  ambiguous, recorded in ``slice_fallback_pages``),
* emits ground-truth ``<id>-s<sys_idx>-bekern.txt`` (via
  ``bekern --measures``) and decoded ``<id>-s<sys_idx>-ref-notes.json``
  (via ``bekern-decode``) into ``sys-dev/refs/``,
* writes ``sys-dev/sys_dev_manifest.json`` (``n_systems``,
  ``test_pages_touched == 0``).

Writes ONLY under ``data-gen/score-corpus/gate20/sys-dev/``; every
other file under ``gate20/`` is opened read-only. ``gate_manifest.json``
SHA-256 is asserted before and after (frozen gate).

Usage (from repo root):
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/build_gate20_sys_dev.py
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sys_data import (  # shared rownet_v2 weights/preprocessing/grouping, no drift
    MERGE_PX,
    NEURAL_THRESHOLD,
    PAD_V_SPACES,
    content_check,
    group_page,
    neural_detect_staves,
    neural_staff_rows,
    parse_parts,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASER = os.path.join(REPO_ROOT, 'converter', 'assembly-serialize', 'target', 'release',
                    'assembly-serialize.exe')
GATE_DIR = os.path.join(REPO_ROOT, 'data-gen', 'score-corpus', 'gate20')
MANIFEST_PATH = os.path.join(GATE_DIR, 'gate_manifest.json')
EXPECTED_MANIFEST_SHA256 = '68a0b070277bda6b2e8fd89565fa8dc3952ac1fb29e25e5403c3d78bc4ed18eb'

OUT_DIR = os.path.join(GATE_DIR, 'sys-dev')
CLEAN_OUT = os.path.join(OUT_DIR, 'clean')
DEGRADED_OUT = os.path.join(OUT_DIR, 'degraded')
REFS_OUT = os.path.join(OUT_DIR, 'refs')
SYS_MANIFEST = os.path.join(OUT_DIR, 'sys_dev_manifest.json')

DEV_SPLITS = ('dev', 'dev-probe')

_opened_gate_inputs = []
test_pages_touched = 0
TEST_IDS = set()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def gate_open(path, mode='rb'):
    """Open a file under gate20/, refusing test-probe pages."""
    global test_pages_touched
    norm = path.replace(os.sep, '/')
    for tid in TEST_IDS:
        if tid in norm:
            test_pages_touched += 1
            raise RuntimeError('REFUSED test-probe contact: %s (matches %s)' % (path, tid))
    _opened_gate_inputs.append(path)
    return open(path, mode)


def run_system_breaks(xml_path):
    out = subprocess.run([ASER, 'system-breaks', '--input', xml_path],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    if out.returncode != 0:
        raise RuntimeError('system-breaks failed: %s' % out.stderr.strip()[-300:])
    return json.loads(out.stdout)


def emit_system_refs(xml_path, span, sys_stem):
    """Run bekern --measures + bekern-decode; return (tokens, notes_obj)."""
    span_arg = '%d..%d' % (span['start_measure'], span['end_measure'])
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([ASER, 'bekern', '--input', xml_path, '--measures', span_arg,
                            '--out', tmp, '--stem', sys_stem],
                           capture_output=True, text=True, cwd=REPO_ROOT)
        tmp_txt = os.path.join(tmp, sys_stem + '-bekern.txt')
        if r.returncode != 0 or not os.path.exists(tmp_txt):
            raise RuntimeError('bekern %s failed: %s'
                               % (span_arg, (r.stderr or r.stdout or '').strip()[-300:]))
        with open(tmp_txt) as f:
            text = f.read()
        tokens = text.split()
        if len(tokens) < 1:
            raise RuntimeError('bekern %s emitted 0 tokens' % span_arg)
        tmp_json = os.path.join(tmp, 'dec.json')
        r2 = subprocess.run([ASER, 'bekern-decode', '--input', tmp_txt, '--out', tmp_json],
                            capture_output=True, text=True, cwd=REPO_ROOT)
        if r2.returncode != 0 or not os.path.exists(tmp_json):
            raise RuntimeError('bekern-decode failed for %s: %s'
                               % (span_arg, (r2.stderr or r2.stdout or '').strip()[-300:]))
        with open(tmp_json) as f:
            notes = json.load(f)
    final_txt = os.path.join(REFS_OUT, sys_stem + '-bekern.txt')
    final_json = os.path.join(REFS_OUT, sys_stem + '-ref-notes.json')
    with open(final_txt, 'w') as f:
        f.write(text)
    with open(final_json, 'w') as f:
        json.dump(notes, f)
    return tokens, notes


def content_unique_groups(staves, spans, staves_per_part, active):
    """Single content-passing break placement, or None.

    Last resort before equal-slice fallback (the ranked-gap margin rule
    cannot separate breaks when a within-system staff gap rivals the true
    inter-system gaps, e.g. hidden-staff Lieder pages): try every choice
    of k-1 breaks and keep it iff EXACTLY ONE placement passes the shared
    content_check. Bounded (<=5000 placements) and uniqueness-gated --
    anything ambiguous returns None (never force).
    """
    import itertools
    import math
    n, k = len(staves), len(spans)
    if k <= 1 or n < k:
        return None
    if math.comb(n - 1, k - 1) > 5000:
        return None
    hits = []
    for cuts in itertools.combinations(range(n - 1), k - 1):
        groups, start = [], 0
        for c in cuts:
            groups.append(staves[start:c + 1])
            start = c + 1
        groups.append(staves[start:])
        if content_check(groups, spans, staves_per_part, active):
            hits.append(groups)
            if len(hits) > 1:
                return None  # ambiguous: never force
    return hits[0] if hits else None


def crop_has_no_peaks(clean_crop_path):
    """True iff the crop shows zero staff-line rows (unpaired visual)."""
    from PIL import Image
    with gate_open(clean_crop_path, 'rb') as f:
        with Image.open(f) as img:
            gray = img.convert('L')
            w, h = gray.size
            probs = neural_staff_rows(gray, w, h)
    peaks = [r for r in range(1, h - 1)
             if probs[r] > NEURAL_THRESHOLD and probs[r] >= probs[r - 1]
             and probs[r] >= probs[r + 1]]
    merged = []
    for pk in peaks:
        if merged and pk - merged[-1] <= MERGE_PX:
            if probs[pk] > probs[merged[-1]]:
                merged[-1] = pk
        else:
            merged.append(pk)
    return len(merged) == 0


def staff_aware_fracs(clean_path, xml_path, spans):
    """Return [(frac_top, frac_bot)] x k=len(spans) from staff bands, or None.

    Runs the shared rownet_v2 detector (same weights/preprocessing as
    build_sys_data.py) on the clean dev page, then groups staff rows via
    the shared group_page (exact-fit regular chunks, else k-1 largest
    inter-staff gaps with the separation-margin skip rule plus content
    check), then a uniqueness-gated content search as a last resort
    before fallback. Each band is padded by PAD_V_SPACES staff-spaces;
    interior cuts sit at midpoints of the inter-band gaps and extremes pin
    to the page edges so no pixels are lost or double-covered. Returns None
    when detection fails or every grouping path is ambiguous (caller falls
    back to equal slices for that page).
    """
    k = len(spans)
    try:
        staves, space = neural_detect_staves(clean_path)
    except (OSError, ValueError):
        return None
    groups = None
    try:
        staves_per_part, active = parse_parts(xml_path)
        groups = group_page(staves, space, spans, staves_per_part, active)
        if groups is None:
            groups = content_unique_groups(staves, spans, staves_per_part, active)
    except Exception:
        groups = None
    if groups is None or len(groups) != k or any(len(g) == 0 for g in groups):
        return None
    from PIL import Image
    with gate_open(clean_path, 'rb') as f:
        with Image.open(f) as img:
            img.load()
            h = img.size[1]
    bands = []
    for g in groups:
        y1 = min(s['y1'] for s in g) - PAD_V_SPACES * space
        y2 = max(s['y2'] for s in g) + PAD_V_SPACES * space
        bands.append([y1, y2])
    bounds = [0.0]
    for i in range(k - 1):
        bounds.append((bands[i][1] + bands[i + 1][0]) / 2.0)
    bounds.append(float(h))
    fracs = []
    for i in range(k):
        top = max(0.0, min(bounds[i] / h, 1.0))
        bot = max(0.0, min(bounds[i + 1] / h, 1.0))
        if bot <= top:
            return None
        fracs.append((top, bot))
    return fracs


def crop_strip(src_path, dst_path, frac_top, frac_bot):
    """Crop strip [frac_top, frac_bot) x full width; tmp+rename for safety."""
    from PIL import Image
    with gate_open(src_path, 'rb') as f:
        with Image.open(f) as img:
            img.load()
            w, h = img.size
            y1 = max(0, min(int(round(frac_top * h)), h - 1))
            y2 = max(y1 + 1, min(int(round(frac_bot * h)), h))
            crop = img.crop((0, y1, w, y2))
            box = [0, y1, w, y2]
    tmp_dst = dst_path + '.tmp'
    fmt = 'PNG' if dst_path.lower().endswith('.png') else 'JPEG'
    crop.save(tmp_dst, format=fmt)
    os.replace(tmp_dst, dst_path)
    return {'width': w, 'height': h, 'crop_box': box}


def main():
    global TEST_IDS
    if sha256_file(MANIFEST_PATH) != EXPECTED_MANIFEST_SHA256:
        print('FROZEN-GATE PRECONDITION FAILED: gate_manifest.json SHA-256 mismatch')
        return 1
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    pages = manifest['pages']
    TEST_IDS = set(p['id'] for p in pages if p['split'] not in DEV_SPLITS)
    for p in pages:
        if p['split'] not in DEV_SPLITS and not p['split'].startswith('test'):
            print('REFUSED: unexpected split value %r on %s' % (p['split'], p['id']))
            return 1
    dev_pages = [p for p in pages if p['split'] in DEV_SPLITS]
    print('dev pages: %d, sealed test pages (untouched): %d' % (len(dev_pages), len(TEST_IDS)))

    for d in (CLEAN_OUT, DEGRADED_OUT, REFS_OUT):
        os.makedirs(d, exist_ok=True)

    systems = []
    skipped_pages = []
    skipped_systems = []
    slice_fallback_pages = []
    token_counts = []
    for rec in dev_pages:
        pid = rec['id']
        score = rec['score']
        try:
            page = int(pid[len(score) + 1:])
        except ValueError:
            skipped_pages.append([pid, 'unparseable-page-suffix'])
            continue
        xml_path = os.path.join(GATE_DIR, rec['ground_truth_musicxml'].replace('/', os.sep))
        clean_path = os.path.join(GATE_DIR, rec['clean'].replace('/', os.sep))
        degr_rel = rec['degraded'].replace('/', os.sep)
        degr_path = os.path.join(GATE_DIR, degr_rel)
        if not (os.path.exists(xml_path) and os.path.exists(clean_path)
                and os.path.exists(degr_path)):
            skipped_pages.append([pid, 'missing-input-file'])
            continue
        # Seal hardening (reviewer T1.3-re): the TEST_IDS/gate_open counter
        # does not cover subprocess/XML/detection reads, so assert up front
        # that NO test page id appears in any gate20 path this page will read
        # (all reads — subprocess included — derive from these three paths).
        for _tp in (xml_path, clean_path, degr_path):
            for _tid in TEST_IDS:
                if _tid in _tp.replace(os.sep, '/'):
                    raise RuntimeError('REFUSED test-probe contact: %s matches %s'
                                       % (_tp, _tid))
        try:
            spans = [s for s in run_system_breaks(xml_path) if s['page'] == page]
        except RuntimeError as e:
            skipped_pages.append([pid, 'system-breaks-failed: %s' % e])
            continue
        if not spans:
            skipped_pages.append([pid, 'no-system-spans-on-page'])
            continue
        spans.sort(key=lambda s: s['system_idx'])
        k = len(spans)
        fracs = staff_aware_fracs(clean_path, xml_path, spans)
        if fracs is None:
            fracs = [(i / k, (i + 1) / k) for i in range(k)]
            slice_fallback_pages.append(pid)
            print('page %s: staff bands ambiguous/undetected; equal-slice fallback' % pid,
                  flush=True)
        for i, span in enumerate(spans):
            sys_stem = '%s-s%d' % (pid, span['system_idx'])
            try:
                tokens, _notes = emit_system_refs(xml_path, span, sys_stem)
                clean_info = crop_strip(clean_path,
                                        os.path.join(CLEAN_OUT, sys_stem + '.png'),
                                        fracs[i][0], fracs[i][1])
                if crop_has_no_peaks(os.path.join(CLEAN_OUT, sys_stem + '.png')):
                    raise RuntimeError('empty crop: no staff peaks '
                                       '(visual/spans mismatch on page)')
                degr_ext = os.path.splitext(degr_path)[1].lower()
                degr_info = crop_strip(degr_path,
                                       os.path.join(DEGRADED_OUT, sys_stem + degr_ext),
                                       fracs[i][0], fracs[i][1])
            except (RuntimeError, OSError, ValueError) as e:
                for p in (os.path.join(CLEAN_OUT, sys_stem + '.png'),
                          os.path.join(DEGRADED_OUT, sys_stem + '.jpg'),
                          os.path.join(DEGRADED_OUT, sys_stem + '.jpeg'),
                          os.path.join(REFS_OUT, sys_stem + '-bekern.txt'),
                          os.path.join(REFS_OUT, sys_stem + '-ref-notes.json')):
                    if os.path.exists(p):
                        os.remove(p)
                skipped_systems.append([sys_stem, '%d..%d: %s'
                                        % (span['start_measure'], span['end_measure'], e)])
                continue
            token_counts.append(len(tokens))
            systems.append({
                'id': pid, 'page': page, 'sys_idx': span['system_idx'],
                'start_measure': span['start_measure'], 'end_measure': span['end_measure'],
                'tokens': len(tokens),
                'clean': 'clean/%s.png' % sys_stem,
                'degraded': 'degraded/%s%s' % (sys_stem, degr_ext),
                'bekern': 'refs/%s-bekern.txt' % sys_stem,
                'ref_notes': 'refs/%s-ref-notes.json' % sys_stem,
                'clean_box': clean_info['crop_box'],
                'degraded_box': degr_info['crop_box'],
            })
        print('page %s: %d/%d systems ok' % (pid, sum(1 for s in systems if s['id'] == pid), k),
              flush=True)

    token_counts.sort()
    sys_manifest = {
        'gate': manifest.get('gate', 'gate20'),
        'subset': 'sys-dev',
        'split': 'dev-probe only; test-probe SEALED and untouched',
        'builder': 'tmp-train/mvd/build_gate20_sys_dev.py',
        'gate_manifest_sha256': sha256_file(MANIFEST_PATH),
        'crop': ('neural staff-aware bands (rownet_v2 + group_page via '
                 'build_sys_data import; uniqueness-gated content search last '
                 'resort; 2.5-space pad, midpoint cuts, extremes pinned); '
                 'equal-slice fallback per page; same fractions on clean and '
                 'degraded'),
        'slice_fallback_pages': sorted(slice_fallback_pages),
        'n_pages': len(set(s['id'] for s in systems)),
        'n_systems': len(systems),
        'test_pages_touched': test_pages_touched,
        'token_p50': token_counts[len(token_counts) // 2] if token_counts else 0,
        'token_p95': token_counts[min(len(token_counts) - 1, int(len(token_counts) * 0.95))] if token_counts else 0,
        'token_max': token_counts[-1] if token_counts else 0,
        'systems': systems,
        'skipped_pages': skipped_pages,
        'skipped_systems': skipped_systems,
    }
    with open(SYS_MANIFEST, 'w') as f:
        json.dump(sys_manifest, f, indent=2)
    if sha256_file(MANIFEST_PATH) != EXPECTED_MANIFEST_SHA256:
        print('FROZEN-GATE VIOLATION: gate_manifest.json changed during build')
        return 1
    if test_pages_touched != 0:
        print('SEAL VIOLATION: test pages touched: %d' % test_pages_touched)
        return 1
    print('wrote %s: n_systems=%d test_pages_touched=%d' % (SYS_MANIFEST, len(systems),
                                                            test_pages_touched))
    return 0


if __name__ == '__main__':
    sys.exit(main())
