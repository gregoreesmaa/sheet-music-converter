p = 'tmp-train/smt-gate/ekern_to_bekern.py'
src = open(p).read()
old = """    nsp = max((len(c) for c in header_rows + data_rows if c), default=0)"""
new = """    # Initial spine count: the leading header width (authoritative), raised
    # to the modal data width when headers undercount (bare single-cell
    # '**ekern' headers). Never the max: one babbling model row with dozens
    # of cells must not mint dozens of staves (sq8438915-5-sys00: 206).
    from collections import Counter
    widths = Counter(len(c) for c in data_rows if c)
    mode_w = widths.most_common(1)[0][0] if widths else 0
    head_w = len(header_rows[0]) if header_rows else 0
    nsp = max(head_w, mode_w)"""
assert src.count(old) == 1
src = src.replace(old, new)
open(p, 'w').write(src)
print('patched nsp')
