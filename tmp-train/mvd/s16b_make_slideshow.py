"""S16b slideshow builder: fullscreen click-through display for screen-shoot.

Reads ``s16b_screen_list.json`` (repo-relative PNG paths) and writes
``s16b_slideshow.html`` next to it with the paths embedded as a JS
array (no fetch, works over file://). The user opens the HTML, presses
F11 for fullscreen, and advances with click/Space/arrow keys while
photographing the screen. Deterministic: same list always yields the
same bytes.

Usage:
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/s16b_make_slideshow.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "s16b_screen_list.json")
OUT = os.path.join(HERE, "s16b_slideshow.html")

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>S16b screen-shoot slideshow</title>
<style>
  html, body { margin: 0; padding: 0; background: #000; height: 100%%;
               overflow: hidden; }
  #page { width: 100vw; height: 100vh; object-fit: contain;
          display: block; margin: 0 auto; }
  #hud { position: fixed; left: 12px; top: 8px; color: #888;
         font: 14px monospace; user-select: none; }
</style>
</head>
<body>
<div id="hud"></div>
<img id="page" alt="">
<script>
const PAGES = %s;
let i = 0;
const img = document.getElementById('page');
const hud = document.getElementById('hud');
function show() {
  img.src = '../../' + PAGES[i];
  hud.textContent = (i + 1) + ' / ' + PAGES.length + '  ' + PAGES[i];
  document.title = (i + 1) + ' / ' + PAGES.length;
}
function step(d) { i = (i + d + PAGES.length) %% PAGES.length; show(); }
document.addEventListener('click', () => step(1));
document.addEventListener('keydown', (e) => {
  if (e.key === ' ' || e.key === 'ArrowRight') step(1);
  else if (e.key === 'ArrowLeft') step(-1);
});
show();
</script>
</body>
</html>
"""


def main():
    with open(LIST, encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]
    pages = [e["png"] for e in entries]
    missing = [p for p in pages
               if not os.path.exists(os.path.join(HERE, "..", "..", p))]
    if missing:
        print("missing PNGs: %d e.g. %s" % (len(missing), missing[:3]),
              file=sys.stderr)
        return 1
    html = HTML % json.dumps(pages)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    os.replace(tmp, OUT)
    print("wrote %s: %d slides" % (OUT, len(pages)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
