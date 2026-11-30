"""Guard: every ``assembly-serialize bekern2musicxml`` call must pass ``--out`` as an
output DIRECTORY (the CLI writes ``<stem>.musicxml/.mscx/.mscz`` inside it).

Passing ``--out x.musicxml`` makes a *directory* with that name, so the expected file
never exists and callers silently fall to a python fallback (the watcher bug).
Static scan of tracked call sites; CPU-only, no binary needed.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CALL = re.compile(r"""bekern2musicxml['"]?[\s\S]{0,500}?['"]--out['"]\s*,\s*(?P<expr>[^\n]+)""")
BAD_EXPR = re.compile(r"(\.musicxml|\.xml\b|out_?xml|xml_?out|mxml|out_?file\b)", re.I)


def _tracked_sources() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "*.py", "*.ps1", "*.sh"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
    except Exception:
        out = [str(p.relative_to(REPO)) for p in REPO.rglob("*.py") if ".venv" not in p.parts]
    return [REPO / p for p in out if (REPO / p).is_file()]


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def find_bad_calls(sources: list[Path]) -> list[str]:
    bad = []
    for p in sources:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "bekern2musicxml" not in text:
            continue
        for m in CALL.finditer(text):
            if BAD_EXPR.search(m.group("expr")):
                line = text.count("\n", 0, m.start("expr")) + 1
                bad.append(f"{_rel(p)}:{line}: --out {m.group('expr').strip()}")
    return bad


def test_scanner_flags_file_path_out():
    sample = "run([exe, 'bekern2musicxml', '--input', i, '--out', str(out_xml)])"
    tmp = Path(__file__).with_name("_guard_sample.py")
    tmp.write_text(sample, encoding="utf-8")
    try:
        assert find_bad_calls([tmp])
        tmp.write_text(sample.replace("str(out_xml)", "str(out_dir), '--stem', 'x'"), encoding="utf-8")
        assert not find_bad_calls([tmp])
    finally:
        tmp.unlink(missing_ok=True)


def test_all_bekern2musicxml_callers_pass_a_directory():
    srcs = _tracked_sources()
    assert any("watch_milestones" in str(s) for s in srcs)
    bad = find_bad_calls(srcs)
    assert not bad, "bekern2musicxml --out must be a DIRECTORY:\n" + "\n".join(bad)
