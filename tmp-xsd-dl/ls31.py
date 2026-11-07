import json
import subprocess

subprocess.run(['curl.exe', '-sL', '--max-time', '60',
                'https://api.github.com/repos/w3c/musicxml/contents/schema'
                '?ref=v3.1', '-o', 'tmp-xsd-dl/schema31.json'], check=True)
d = json.load(open('tmp-xsd-dl/schema31.json', encoding='utf-8'))
if isinstance(d, list):
    for x in sorted(d, key=lambda e: e['name']):
        print(x['type'], x['name'])
else:
    print(d)
print('===')
subprocess.run(['curl.exe', '-sL', '--max-time', '60',
                'https://api.github.com/repos/w3c/musicxml/contents/'
                '?ref=v3.1', '-o', 'tmp-xsd-dl/root31.json'], check=True)
d = json.load(open('tmp-xsd-dl/root31.json', encoding='utf-8'))
if isinstance(d, list):
    for x in sorted(d, key=lambda e: e['name']):
        print(x['type'], x['name'])
else:
    print(d)
