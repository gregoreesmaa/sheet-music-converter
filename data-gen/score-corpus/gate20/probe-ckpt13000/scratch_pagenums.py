import glob, os, re
for f in sorted(glob.glob('data-gen/score-corpus/gate20/ground-truth/*.musicxml')):
    txt = open(f, encoding='utf-8').read()
    tags = re.findall(r'<print[^>]*new-page[^>]*>', txt)
    numbered = sorted(set(re.findall(r'page-number="(\d+)"', ' '.join(tags))))
    print(os.path.basename(f)[:22], 'newpage_tags=%d' % len(tags),
          'numbered_pages=%s' % (numbered if numbered else 'NONE'))
for f in sorted(glob.glob('data-gen/score-corpus/gate20/ground-truth/ds*.json')):
    import json
    d = json.load(open(f))
    print(os.path.basename(f), 'render_pages=', d.get('pages'))
