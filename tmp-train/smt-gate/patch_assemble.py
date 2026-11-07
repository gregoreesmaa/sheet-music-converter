p = 'tmp-train/smt-gate/ekern_to_bekern.py'
lines = open(p).read().split('\n')
idx = next(i for i, l in enumerate(lines) if l == '        t, s = convert_text(text)')
lines[idx:idx + 1] = [
    '        try:',
    '            t, s = convert_text(text)',
    '        except UnsupportedPage:',
    '            stats["crops-skipped-unconvertible"] = stats.get("crops-skipped-unconvertible", 0) + 1',
    '            n += 1',
    '            continue',
]
open(p, 'w').write('\n'.join(lines))
print('patched assemble skip')
