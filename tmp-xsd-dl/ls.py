import json
import subprocess

BASE = 'https://api.github.com/repos/w3c/musicxml/contents'


def get(path, ref='gh-pages', out=None):
    url = '%s/%s?ref=%s' % (BASE, path, ref) if path else '%s?ref=%s' % (BASE, ref)
    name = out or 'tmp-xsd-dl/node.json'
    subprocess.run(['curl.exe', '-sL', '--max-time', '60', url, '-o', name],
                   check=True)
    with open(name, encoding='utf-8') as f:
        return json.load(f)


def show(d):
    if isinstance(d, list):
        for x in sorted(d, key=lambda e: e['name']):
            print(x['type'], x['name'])
    else:
        print(d)


import sys

show(get('' if len(sys.argv) < 2 else sys.argv[1]))
