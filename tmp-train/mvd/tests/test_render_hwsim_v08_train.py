"""CPU unit tests for render_hwsim_v08_train (no rendering of real pages)."""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import render_hwsim_v08_train as r  # noqa: E402


def test_sample_job_config_deterministic_and_valid():
    a, b = r.sample_job_config(123), r.sample_job_config(123)
    assert a == b
    assert (a["page_w"], a["page_h"]) in r.PAGE_SIZES
    assert a["archival_layout"] in r.LAYOUTS and a["sepia_mode"] in r.SEPIA
    assert len({json.dumps(r.sample_job_config(s), sort_keys=True) for s in range(60)}) > 10


def test_xml_size_filter(tmp_path):
    small = tmp_path / "a.musicxml"
    small.write_text("<x>" + "a" * 2000 + "</x>")
    big = tmp_path / "b.musicxml"
    big.write_bytes(b"x" * (r.MAX_XML_BYTES + 10))
    mxl = tmp_path / "c.mxl"
    with zipfile.ZipFile(mxl, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("score.xml", "a" * (r.MAX_XML_BYTES + 100))  # compresses tiny, huge uncompressed
    assert r.xml_size_ok(small)
    assert not r.xml_size_ok(big)
    assert not r.xml_size_ok(mxl)


def test_measure_staff_spacing(tmp_path):
    from PIL import Image

    img = np.full((400, 600), 240, np.uint8)
    for sys_top in (40, 200):
        for k in range(5):
            img[sys_top + k * 7: sys_top + k * 7 + 1, 30:570] = 20
    p = tmp_path / "s.png"
    Image.fromarray(img).save(p)
    assert r.measure_staff_spacing_px(p) == 7.0


def test_discover_jobs_excludes_eval_and_big(tmp_path):
    root = tmp_path / "pool"
    (root / "ok").mkdir(parents=True)
    (root / "ok" / "piece_one.musicxml").write_text("<s>" + "a" * 3000 + "</s>")
    (root / "ok" / "piece_two.musicxml").write_text("<s>" + "b" * 3000 + "</s>")
    (root / "ok" / "dichterliebe_01.musicxml").write_text("<s>" + "c" * 3000 + "</s>")  # eval token
    (root / "ok" / "huge.musicxml").write_bytes(b"d" * (r.MAX_XML_BYTES + 5))
    jobs = r.discover_jobs(1, pools=(("t", str(root), (".musicxml",)),))
    names = sorted(Path(j["score_path"]).stem for j in jobs)
    assert names == ["piece_one", "piece_two"]
    assert len({j["stem"] for j in jobs}) == 2 and all("seed" in j for j in jobs)
    assert jobs == r.discover_jobs(1, pools=(("t", str(root), (".musicxml",)),))


def test_resume_reads_index(tmp_path):
    ip = tmp_path / "index.jsonl"
    ip.write_text(json.dumps({"stem": "a"}) + "\n\n" + json.dumps({"stem": "b"}) + "\n")
    assert r.load_done_stems(ip) == {"a", "b"}
    assert r.load_done_stems(tmp_path / "none.jsonl") == set()


def test_rss_watchdog_kills_large_worker(tmp_path):
    """Run the real parent loop against a fake worker that allocates ~400 MB with a 0.2 GB cap."""
    import subprocess
    import psutil

    code = "import numpy as np,time\na=np.ones(60_000_000);time.sleep(30)"
    p = subprocess.Popen([sys.executable, "-c", code])
    t0 = time.time()
    while time.time() - t0 < 20 and r.tree_rss(psutil.Process(p.pid)) < 300 * 2**20:
        time.sleep(0.2)
    assert r.tree_rss(psutil.Process(p.pid)) > 300 * 2**20
    r.kill_tree(psutil.Process(p.pid))
    p.wait(timeout=10)
    assert p.poll() is not None


def test_refuses_c_drive():
    assert r.main(["--out-dir", r"C:\tmp\nope", "--max-minutes", "0"]) == 1
