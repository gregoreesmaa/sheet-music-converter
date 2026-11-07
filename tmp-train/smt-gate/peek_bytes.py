from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:1]')
t = ds[0]['transcription']
b = t.encode('utf-8')
print('bytes around first note:', b[60:160])
print('unique non-ascii:', sorted(set(t)) )
import unicodedata
nas = [ch for ch in set(t) if ord(ch) > 127]
for ch in nas:
    print(repr(ch), hex(ord(ch)), unicodedata.name(ch, '?'))
