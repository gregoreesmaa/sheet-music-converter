"""Download the vendored MusicXML 3.1 XSD set (one-shot, needs network).

Fetches tag v3.1 of w3c/musicxml, schema/*.xsd + *.mod + catalog.xml,
into converter/assembly-serialize/assets/musicxml-3.1/. License record:
w3c/musicxml LICENSE.md (W3C CLA summary, permissive for vendoring;
see assets README recorded alongside).
"""
import subprocess
import sys

TAG = 'v3.1'
FILES = ['musicxml.xsd', 'opus.xsd', 'container.xsd', 'sounds.xsd',
         'xlink.xsd', 'xml.xsd', 'catalog.xml']
OUT = 'converter/assembly-serialize/assets/musicxml-3.1'


def main():
    import os

    os.makedirs(OUT, exist_ok=True)
    for name in FILES:
        url = ('https://raw.githubusercontent.com/w3c/musicxml/%s/schema/%s'
               % (TAG, name))
        dest = os.path.join(OUT, name)
        print('fetch', url)
        subprocess.run(['curl.exe', '-sSL', '--max-time', '60', url,
                        '-o', dest], check=True)
    # License file at tag.
    subprocess.run(['curl.exe', '-sSL', '--max-time', '60',
                    'https://raw.githubusercontent.com/w3c/musicxml/%s/LICENSE.md'
                    % TAG, '-o', os.path.join(OUT, 'LICENSE.md')],
                   check=True)
    for name in FILES + ['LICENSE.md']:
        p = os.path.join(OUT, name)
        print('%-14s %d bytes' % (name, os.path.getsize(p)))


if __name__ == '__main__':
    main()
