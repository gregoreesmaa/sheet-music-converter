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


def test_pack_iter28_delta_repacks_updated_gt_and_validates_empty_beks(tmp_path: Path) -> None:
    """Updated iter28 bekern path for same image MUST NOT reuse stale iter27 Colab bekerns; empty non-NC raises."""
    import pytest

    img_same = tmp_path / "same_p0.jpg"
    bk_v1 = tmp_path / "same_v1.txt"
    bk_v2 = tmp_path / "same_v2.txt"
    img_nc = tmp_path / "nc_p1.jpg"
    img_same.write_bytes(b"\xff\xd8\xff\xd9")
    img_nc.write_bytes(b"\xff\xd8\xff\xd9")
    bk_v1.write_text("<schema:full> bar\n", encoding="utf-8")
    bk_v2.write_text("<schema:full> quarter C 4 bar\n", encoding="utf-8")

    it27_loc = tmp_path / "it27_loc.jsonl"
    it27_col = tmp_path / "it27_col.jsonl"
    it27_loc.write_text(
        json.dumps({"image": str(img_same), "bekern_canon": str(bk_v1), "domain": "printed"}) + "\n",
        encoding="utf-8",
    )
    it27_col.write_text(
        json.dumps({"image": "/content/data/iter25/pages/s00/p_000000.jpg", "bekerns": ["/content/data/iter25/bekerns/s00/old.txt"], "domain": "printed"}) + "\n",
        encoding="utf-8",
    )

    # iter28 has same image but repaired bk_v2 + a neg_control row with empty bekerns
    it28 = tmp_path / "it28_updated.jsonl"
    it28.write_text(
        "\n".join([
            json.dumps({"image": str(img_same), "bekern_canon": str(bk_v2), "domain": "printed", "capture": "clean"}),
            json.dumps({"image": str(img_nc), "bekerns": [], "domain": "neg_control", "capture": "clean"}),
        ]) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "delta_repack"
    # Pre-seed stale .tar.tmp to verify startup cleanup
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    stale_tmp = out_dir / "shards" / "iter28_delta_shard_99.tar.tmp"
    stale_tmp.write_bytes(b"stale")

    summary = p28.pack_iter28_delta(
        iter28_manifest_path=it28,
        iter27_local_path=it27_loc,
        iter27_colab_path=it27_col,
        out_dir=out_dir,
        shard_size=10,
    )
    assert not stale_tmp.exists()
    assert summary["reused_rows"] == 0
    assert summary["delta_rows"] == 2
    colab_rows = [json.loads(l) for l in (out_dir / "uni_fullpage_iter28_colab.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert colab_rows[0]["bekerns"] == ["/content/data/iter28_delta/bekerns/s00/p_000000_s00.txt"]
    assert "bekern_canon" not in colab_rows[0]
    assert colab_rows[1]["bekerns"] == []

    # Empty bekerns on non-neg_control row MUST raise ValueError
    it28_bad = tmp_path / "it28_bad.jsonl"
    it28_bad.write_text(
        json.dumps({"image": str(img_same), "bekerns": [], "domain": "printed"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Empty bekerns"):
        p28.pack_iter28_delta(
            iter28_manifest_path=it28_bad,
            iter27_local_path=it27_loc,
            iter27_colab_path=it27_col,
            out_dir=tmp_path / "delta_bad",
        )


def test_iter27_alignment_mismatch_and_hf_upload_patterns(tmp_path: Path, monkeypatch) -> None:
    """Verify per-row (domain, len(beks)) alignment check and upload_folder ignore/delete patterns."""
    import pytest

    it27_loc = tmp_path / "loc.jsonl"
    it27_col = tmp_path / "col.jsonl"
    it27_loc.write_text(json.dumps({"image": "a.jpg", "bekerns": ["a.txt"], "domain": "printed"}) + "\n", encoding="utf-8")
    it27_col.write_text(json.dumps({"image": "/content/a.jpg", "bekerns": ["/content/a.txt"], "domain": "hw_sim"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="alignment mismatch"):
        p28.build_iter27_local_to_colab_map(it27_loc, it27_col)

    captured = {}

    class _FakeHfApi:
        def upload_folder(self, **kwargs):
            captured.update(kwargs)

    import types
    fake_mod = types.SimpleNamespace(HfApi=_FakeHfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    p28.upload_to_hf(tmp_path)
    assert captured["ignore_patterns"] == ["*.tmp"]
    assert captured["delete_patterns"] == ["shards/iter28_delta_shard_*.tar"]


def test_r2_sha256_mismatch_forces_repack_and_unlinks_stale_meta(tmp_path: Path):
    img = tmp_path / "same_path.jpg"
    img.write_bytes(b"new-img-bytes")
    bk = tmp_path / "same_bk.txt"
    bk.write_text("<schema:full> bar\n", encoding="utf-8")

    i27_loc = tmp_path / "i27_loc.jsonl"
    i27_col = tmp_path / "i27_col.jsonl"
    i28_loc = tmp_path / "i28_loc.jsonl"
    i27_loc.write_text(json.dumps({"image": str(img), "bekerns": [str(bk)], "domain": "printed", "sha256": "1" * 64}) + "\n", encoding="utf-8")
    i27_col.write_text(json.dumps({"image": "/content/data/iter25/old.jpg", "bekerns": ["/content/data/iter25/old.txt"], "domain": "printed", "sha256": "1" * 64}) + "\n", encoding="utf-8")
    i28_loc.write_text(json.dumps({"image": str(img), "bekerns": [str(bk)], "domain": "printed", "sha256": "2" * 64}) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale_j = out_dir / "uni_fullpage_iter28_colab.jsonl"
    stale_s = out_dir / "manifest_summary.json"
    stale_j.write_text("stale\n", encoding="utf-8")
    stale_s.write_text("stale\n", encoding="utf-8")

    summary = p28.pack_iter28_delta(
        iter28_manifest_path=i28_loc,
        iter27_local_path=i27_loc,
        iter27_colab_path=i27_col,
        out_dir=out_dir,
    )
    assert summary["reused_rows"] == 0
    assert summary["delta_rows"] == 1
    assert stale_j.is_file() and "stale" not in stale_j.read_text(encoding="utf-8")
    assert stale_s.is_file() and "stale" not in stale_s.read_text(encoding="utf-8")
