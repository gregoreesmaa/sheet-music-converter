import re

h = open('tmp-xsd-dl/index.html', encoding='utf-8', errors='replace').read()
for m in re.finditer(r'.{0,80}[Ss]chema.{0,120}', h):
    s = m.group(0).replace('\n', ' ')
    if 'href' in s or '.xsd' in s or 'download' in s.lower():
        print(s)
        print('---')
print('=== all hrefs ===')
for m in sorted(set(re.findall(r'href="([^"]+)"', h))):
    print(m)
