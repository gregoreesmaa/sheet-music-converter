from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_iter16_manifest as b  # noqa: E402


def _row(dom, grp, src="iter14_base", img=None):
    return {"domain": dom, "group": grp, "source": src, "image": img or f"{dom}_{grp}_{src}.jpg"}


def test_canon_text_idempotent_and_voice_order():
    t = "clef-G-2 key0 time-4-4 voice-1 quarter C 4 voice-2 quarter E 3 voice-1 quarter D 4 bar\n"
    c = b.canon_text(t)
    assert b.canon_text(c) == c
    assert c.endswith("\n")
    assert c.split().count('voice-1') == 1 and c.index('voice-1') < c.index('voice-2')
    assert sorted(x for x in c.split() if not x.startswith('voice-')) == sorted(x for x in t.split() if not x.startswith('voice-'))


def test_group_id_stable_and_whitespace_insensitive():
    assert b.group_id(["a  b", "c"]) == b.group_id(["a b", "c"])
    assert b.group_id(["a b"]) != b.group_id(["a c"])


def test_cap_groups_keeps_originals_first():
    rows = [_row("real_hw_archival", "g1", "photo_degrade_iter15") for _ in range(1)]
    rows += [_row("real_hw_archival", "g1", "iter14_base", f"x{i}.jpg") for i in range(2)]
    rows += [_row("real_hw_archival", "g1", "photo_degrade_iter15", f"y{i}.jpg") for i in range(3)]
    rows += [_row("legacy_printed", "p", img=f"p{i}.jpg") for i in range(5)]
    kept, dropped = b.cap_groups(rows, b.REAL_STRATA, 2)
    real = [r for r in kept if r["domain"] == "real_hw_archival"]
    assert len(real) == 2 and all(r["source"] == "iter14_base" for r in real)
    assert dropped == 4
    assert sum(r["domain"] == "legacy_printed" for r in kept) == 5  # printed untouched


def test_repeat_stats_and_proposed_weights_bounded():
    rows = [_row("real_hw_archival", f"a{i}") for i in range(300)]
    rows += [_row("real_hw_pseudo", f"s{i}") for i in range(500)]
    rows += [_row("synth_hw", f"h{i}") for i in range(20000)]
    for d in ("legacy_printed", "multi_renderer_printed", "rare_printed", "real_hw_stitched"):
        rows += [_row(d, f"{d}{i}") for i in range(100)]
    w = b.propose_weights(rows)
    assert abs(sum(w.values()) - 1.0) < 0.01
    st = b.repeat_stats(rows, w)
    assert st["real_hw_archival"]["repeats_per_distinct_page"] <= 81
    assert st["real_hw_pseudo"]["repeats_per_distinct_page"] <= 81
    old = b.repeat_stats(rows, b.ITER15_WEIGHTS)
    assert old["real_hw_archival"]["repeats_per_distinct_page"] > 81


def test_windows_content_overlap():
    ref = [f"t{i}" for i in range(200)]
    ew = b.windows(ref)
    assert b.content_overlap([" ".join(ref[:100])], ew) == 100 - b.WINDOW + 1
    assert b.content_overlap(["zz " * 100], ew) == 0


def test_hwsim_rows_dedupe_and_missing(tmp_path):
    import json
    img = tmp_path / "a.png"; img.write_bytes(b"x")
    lab = tmp_path / "a_s0.txt"; lab.write_text("clef-G-2 key0 time-4-4 voice-1 quarter C 4 bar\n")
    rows = [
        {"page": str(img), "label_paths": [str(lab)], "width": 10, "height": 5, "source_slug": "s", "sp_gt_mean": 7.0},
        {"page": str(img), "label_paths": [str(lab)], "width": 10, "height": 5},  # duplicate stem
        {"page": str(tmp_path / "missing.png"), "label_paths": [str(lab)]},
    ]
    idx = tmp_path / "i.jsonl"; idx.write_text("\n".join(json.dumps(r) for r in rows))
    out = b.hwsim_rows(idx)
    assert len(out) == 1 and out[0]["domain"] == "synth_hw" and out[0]["source"] == "hw_sim_v08_iter16"
