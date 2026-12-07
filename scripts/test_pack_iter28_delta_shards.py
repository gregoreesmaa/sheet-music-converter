#!/usr/bin/env python3
"""Unit tests for scripts/pack_iter28_delta_shards.py."""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pack_iter28_delta_shards as p28  # noqa: E402


def test_pack_iter28_delta_reuses_base_and_packs_new_rows(tmp_path: Path) -> None:
    img_old = tmp_path / "old_p0.jpg"
    img_new = tmp_path / "new_p1_photo.jpg"
    bk_old = tmp_path / "old_s00.txt"
    bk_new = tmp_path / "new_s00.txt"
    img_old.write_bytes(b"\xff\xd8\xff\xd9")
    img_new.write_bytes(b"\xff\xd8\xff\xd9")
    bk_old.write_text("<schema:full> bar\n", encoding="utf-8")
    bk_new.write_text("<schema:full> bar\n", encoding="utf-8")

    it27_loc = tmp_path / "it27_loc.jsonl"
    it27_col = tmp_path / "it27_col.jsonl"
    it27_loc.write_text(json.dumps({"image": str(img_old), "bekerns": [str(bk_old)], "domain": "printed"}) + "\n", encoding="utf-8")
    it27_col.write_text(
        json.dumps({"image": "/content/data/iter25/pages/s00/p_000000.jpg", "bekerns": ["/content/data/iter25/bekerns/s00/p_000000_s00.txt"], "domain": "printed"}) + "\n",
        encoding="utf-8",
    )

    it28 = tmp_path / "it28.jsonl"
    it28.write_text(
        "\n".join([
            json.dumps({"image": str(img_old), "bekerns": [str(bk_old)], "domain": "printed", "capture": "clean"}),
            json.dumps({"image": str(img_new), "bekerns": [str(bk_new)], "domain": "hw_sim", "capture": "photo", "bekern_paths": [str(bk_new)]}),
        ]) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "delta_out"
    summary = p28.pack_iter28_delta(
        iter28_manifest_path=it28,
        iter27_local_path=it27_loc,
        iter27_colab_path=it27_col,
        out_dir=out_dir,
        shard_size=1,
    )
    assert summary["total_rows"] == 2
    assert summary["reused_rows"] == 1
    assert summary["delta_rows"] == 1
    assert summary["n_shards"] == 1

    colab_rows = [json.loads(l) for l in (out_dir / "uni_fullpage_iter28_colab.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert colab_rows[0]["image"] == "/content/data/iter25/pages/s00/p_000000.jpg"
    assert colab_rows[1]["image"] == "/content/data/iter28_delta/pages/s00/p_000000_photo.jpg"
    assert colab_rows[1]["bekerns"] == ["/content/data/iter28_delta/bekerns/s00/p_000000_s00.txt"]
    assert "bekern_paths" not in colab_rows[1]

    with tarfile.open(out_dir / "shards" / "iter28_delta_shard_00.tar", "r") as tf:
        names = set(tf.getnames())
        assert "pages/s00/p_000000_photo.jpg" in names
        assert "bekerns/s00/p_000000_s00.txt" in names
