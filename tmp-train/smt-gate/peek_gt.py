import re
from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:1]')
s = ds[0]
gt = s['transcription'].strip('\n ')
print('RAW GT HEAD:', repr(gt[:300]))
print('has =N:', re.findall(r'=\d+', gt)[:5])
img = s['image']
print('mode/size:', img.mode, img.size)
