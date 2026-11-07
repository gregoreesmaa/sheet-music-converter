from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:1]')
s = ds[0]
print('IMAGE:', s['image'])
t = s['transcription']
print('LEN:', len(t))
print(repr(t[:1500]))
