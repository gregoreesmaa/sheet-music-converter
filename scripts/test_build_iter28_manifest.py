#!/usr/bin/env python3
"""CPU unit tests for scripts/build_iter28_manifest.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_iter28_manifest as b28  # noqa: E402


def _make_bekern(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _make_dummy_img(path: Path) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


def test_build_iter28_dedup_quarantine_eval_and_gates(tmp_path: Path):
    bk_ok = _make_bekern(
        tmp_path / "ok_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 bar",
    )
    bk_bad_slash = _make_bekern(
        tmp_path / "bad_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 nh-slash bar",
    )

    # Base: 4 real_hw_gold rows (2 19c, 2 20c_21c; 3 photo, 1 clean -> 75% before wave) + 4 hw_sim
    base_rows = []
    for i, (era, cap) in enumerate([("19c", "photo"), ("19c", "photo"), ("20c_21c", "photo"), ("20c_21c", "clean")]):
        im = _make_dummy_img(tmp_path / f"base_rhw_{i}.png")
        base_rows.append({
            "image": str(im),
            "bekerns": [str(bk_ok)],
            "domain": "real_hw_gold",
            "era": era,
            "capture": cap,
            "license": "PDM-1.0",
            "source_id": f"base_rhw_{i}",
            "layer_mask": 14,
        })
    for i, era in enumerate(["<=18c", "19c", "20c_21c", "20c_21c"]):
        im = _make_dummy_img(tmp_path / f"base_shw_{i}.png")
        base_rows.append({
            "image": str(im),
            "bekerns": [str(bk_ok)],
            "domain": "hw_sim",
            "era": era,
            "capture": "photo",
            "license": "CC0-1.0",
            "source_id": f"base_shw_{i}",
            "layer_mask": 15,
        })
    im_base_pseudo = _make_dummy_img(tmp_path / "base_pseudo.png")
    base_rows.append({
        "image": str(im_base_pseudo),
        "bekerns": [str(bk_ok)],
        "domain": "real_hw_pseudo",
        "era": "19c",
        "capture": "photo",
        "license": "PDM-1.0",
        "source_id": "base_pseudo_0",
        "layer_mask": 14,
    })
    base_p = tmp_path / "base.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    # Wave with: 1 clean valid 19c GOLD, 1 duplicate image, 1 Gallica quarantine, 1 DCML quarantine,
    # 1 EvalBlocklist (mozart-k458), 1 pitched nh-slash leak
    im_good = _make_dummy_img(tmp_path / "wave_good.png")
    im_gal = _make_dummy_img(tmp_path / "wave_gallica.png")
    im_dcml = _make_dummy_img(tmp_path / "wave_dcml.png")
    im_ev = _make_dummy_img(tmp_path / "hw-mozart-k458-p1.png")
    im_sl = _make_dummy_img(tmp_path / "wave_slash.png")
    im_w_pseudo = _make_dummy_img(tmp_path / "wave_pseudo.png")
    wave_rows = [
        {"image": str(im_good), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "CC-BY-4.0", "source_id": "w_good"},
        {"image": str(tmp_path / "base_rhw_0.png"), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_dup"},
        {"image": str(im_gal), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_url": "https://gallica.bnf.fr/ark:/123", "source_id": "w_gal"},
        {"image": str(im_dcml), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "CC-BY-4.0", "xml_ref": {"digital_source": "dcml_bach_chorales"}, "source_id": "w_dcml"},
        {"image": str(im_ev), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_ev"},
        {"image": str(im_sl), "bekerns": [str(bk_bad_slash)], "domain": "real_hw_gold", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "w_sl"},
    ]
    wave_p = tmp_path / "wave.jsonl"
    wave_p.write_text("\n".join(json.dumps(r) for r in wave_rows) + "\n", encoding="utf-8")

    pseudo_wave_p = tmp_path / "wave15b.jsonl"
    pseudo_wave_p.write_text(
        json.dumps({"image": str(im_w_pseudo), "bekerns": [str(bk_ok)], "domain": "real_hw_pseudo", "era": "20c_21c", "capture": "photo", "license": "PDM-1.0", "source_id": "w_pseudo"}) + "\n",
        encoding="utf-8",
    )

    # Optional synth wave with 10 extra 20c_21c rows -> must be capped to <= 64.5% of hw_sim!
    synth_rows = []
    for i in range(10):
        im = _make_dummy_img(tmp_path / f"synth_20c_{i}.png")
        synth_rows.append({"image": str(im), "bekerns": [str(bk_ok)], "domain": "hw_sim", "era": "20c_21c", "capture": "photo", "license": "CC0-1.0", "source_id": f"s20_{i}"})
    synth_p = tmp_path / "synth.jsonl"
    synth_p.write_text("\n".join(json.dumps(r) for r in synth_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(
        base_manifest=base_p,
        wave_specs=[
            ("test_wave", wave_p, "real_hw_gold", None, False),
            ("wave15b", pseudo_wave_p, "real_hw_pseudo", 14, False),
            ("missing_opt", tmp_path / "does_not_exist.jsonl", "pre_engraved", None, False),
            ("test_synth", synth_p, "hw_sim", None, True),
        ],
        include_if_exists=True,
        validate_gt=True,
    )
    st = summary["stats"]
    assert st["real_hw_pseudo_dropped"] == 2
    assert all(r["domain"] != "real_hw_pseudo" for r in rows)
    assert st["dedup_image"] == 1
    assert st["quarantine_blocked"] == 2
    assert st["eval_blocklist_blocked"] == 1
    assert st["nh_slash_pitched_blocked"] == 1
    assert st["synth_20c_cap_trimmed"] >= 8
    assert len(st["missing_optional_waves"]) == 1
    assert summary["synth_hw_20c_21c_pct"] <= 65.0
    assert summary["real_hw_photo_pct"] == 60.0  # 3 photo / 5 real_hw
    assert summary["gates"]["all_gates_pass"] is True
    assert st["hw_sim_oldest_rotated_out"] == 1  # 25% of 4 base hw_sim rotated out
    assert len(rows) == 8 - st["hw_sim_oldest_rotated_out"] + 1 + (10 - st["synth_20c_cap_trimmed"])


def test_rotate_oldest_25pct_hw_sim_eviction_and_replacement(tmp_path: Path):
    """Verify standing 25% oldest-first hw_sim rotation evicts oldest waves first and stays VARIANCE.md v5 compliant."""
    bk_ok = _make_bekern(
        tmp_path / "ok_rot.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 bar",
    )
    # 20 base hw_sim rows across 4 ages: 5 iter20 (oldest), 5 exp_d11, 5 exp_d14, 5 exp_d16 (newest)
    # Era split per wave: 3 20c_21c + 2 19c (= 60% 20c_21c); capture: 65% photo
    base_rows = []
    for w_tag in ("iter20_prep", "exp_d11_unpacked", "exp_d14_unpacked", "exp_d16_unpacked"):
        wdir = tmp_path / w_tag
        wdir.mkdir(exist_ok=True)
        for j in range(5):
            era = "20c_21c" if j < 3 else "19c"
            cap = "photo" if j < 3 else "clean"
            im = _make_dummy_img(wdir / f"p_{j}.png")
            base_rows.append({
                "image": str(im),
                "bekerns": [str(bk_ok)],
                "domain": "hw_sim",
                "era": era,
                "capture": cap,
                "license": "CC0-1.0",
                "source_id": f"{w_tag}_{j}",
            })
    base_p = tmp_path / "base_rot.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    # New post-Round-45 EXP-D25 wave with 5 fresh VARIANCE v5 rows (3 20c_21c + 2 19c)
    d25_dir = tmp_path / "exp_d25_unpacked"
    d25_dir.mkdir(exist_ok=True)
    d25_rows = []
    for j in range(5):
        im = _make_dummy_img(d25_dir / f"d25_{j}.png")
        d25_rows.append({
            "image": str(im),
            "bekerns": [str(bk_ok)],
            "domain": "hw_sim",
            "era": "20c_21c" if j < 3 else "19c",
            "capture": "photo" if j < 3 else "clean",
            "license": "CC0-1.0",
            "source_id": f"exp_d25_{j}",
        })
    d25_p = tmp_path / "exp_d25.jsonl"
    d25_p.write_text("\n".join(json.dumps(r) for r in d25_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(
        base_manifest=base_p,
        wave_specs=[("exp_d25", d25_p, "hw_sim", None, True)],
        rotate_oldest_hw_sim_pct=0.25,
        validate_gt=True,
    )
    st = summary["stats"]
    assert st["hw_sim_oldest_rotated_out"] == 5  # 25% of 20 = 5
    # All 5 evicted rows MUST come from the oldest wave (iter20_prep)!
    assert st["hw_sim_rotated_out_by_wave"] == {"iter20": 5}
    assert all("iter20_prep" not in r["image"] for r in rows)
    assert sum(1 for r in rows if "exp_d25_unpacked" in r["image"]) == 5
    assert len(rows) == 20  # Size stayed constant (5 evicted, 5 fresh added)
    assert 50.0 <= summary["synth_hw_20c_21c_pct"] <= 65.0
    assert summary["gates"]["all_gates_pass"] is True


def test_build_iter28_bug_b_and_hwsplit_qa_quarantine(tmp_path: Path):
    """Ensure Bug-B EXP-D17..D24 AND 0%-PASS HWSplit-QA pixel-DP waves are hard-blocked while fixed_b passes."""
    bk_ok = _make_bekern(
        tmp_path / "q_ok_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar",
    )
    bad_d18_dir = tmp_path / "exp_d18_unpacked"
    bad_d18_dir.mkdir(exist_ok=True)
    im_d18 = _make_dummy_img(bad_d18_dir / "tab_0.png")
    im_u01 = _make_dummy_img(tmp_path / "u01.png")
    im_fa = _make_dummy_img(tmp_path / "fa.png")
    im_fb = _make_dummy_img(tmp_path / "fb_photo.jpg")
    im_fb2 = _make_dummy_img(tmp_path / "fb2_photo.jpg")
    im_fb3 = _make_dummy_img(tmp_path / "fb3.jpg")
    im_w4 = _make_dummy_img(tmp_path / "w4.png")

    base_rows = [
        {"image": str(im_d18), "bekerns": [str(bk_ok)], "domain": "hw_sim", "generator": "hw-score-sim@v4+7f25422f", "era": "20c_21c", "capture": "photo", "license": "CC0-1.0", "source_id": "d18_0"},
        {"image": str(im_u01), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "source": "exp_u01_interior_gold_promoted", "era": "19c", "capture": "photo", "license": "PDM-1.0", "source_id": "u01_0"},
        {"image": str(im_fa), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "neargold_merge_source": "fixed_a", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "fa_0"},
        {"image": str(im_w4), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "source": "nifc_wave4_partbooks", "era": "19c", "capture": "clean", "license": "CC-BY-4.0", "source_id": "w4_0"},
        # 3 clean fixed_b rows (66.7% photo, 2 20c_21c + 1 19c -> passes all gates)
        {"image": str(im_fb), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "neargold_merge_source": "fixed_b", "era": "20c_21c", "capture": "photo", "license": "PDM-1.0", "source_id": "fb_0"},
        {"image": str(im_fb2), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "neargold_merge_source": "fixed_b", "era": "20c_21c", "capture": "photo", "license": "PDM-1.0", "source_id": "fb_1"},
        {"image": str(im_fb3), "bekerns": [str(bk_ok)], "domain": "real_hw_gold", "neargold_merge_source": "fixed_b", "era": "19c", "capture": "clean", "license": "PDM-1.0", "source_id": "fb_2"},
    ]
    base_p = tmp_path / "base_q.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(base_manifest=base_p, wave_specs=[], validate_gt=True)
    st = summary["stats"]
    assert st["hw_sim_bug_b_quarantined"] == 1
    assert st["hwsplit_qa_quarantined"] == 3
    assert len(rows) == 3
    assert all(r["neargold_merge_source"] == "fixed_b" for r in rows)


def test_build_iter28_legacy_hwsim_poison_pruner(tmp_path: Path):
    """Verify Cat 1/2/3a/4 legacy hw_sim pruning, Cat 5 tablet_dark pass, and EXP-D25 certified bypass."""
    bk_cat1 = _make_bekern(
        tmp_path / "cat1.txt",
        "<schema:full> <part> <part_name> Tenor </text_span> <staff-def> clef-G-2-8va key+0 time-4-4 voice-1 quarter C 4 bar",
    )
    bk_cat2 = _make_bekern(
        tmp_path / "cat2.txt",
        "<schema:full> <part> <staff-def> lines-6 clef-T-6 key+0 time-4-4 voice-1 quarter C 4 bar",
    )
    bk_cat3a = _make_bekern(
        tmp_path / "cat3a.txt",
        "<schema:full> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 voice-1 <inst-change> breve C 4 bar",
    )
    bk_cat4 = _make_bekern(
        tmp_path / "cat4.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 half C 4 half D 4 half E 4 half F 4 bar",
    )
    # Clean legacy hw_sim with <part_name>, <chord> stacks, and 2/4 whole-measure rest -> MUST PASS!
    bk_clean = _make_bekern(
        tmp_path / "clean.txt",
        "<schema:full> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-2-4 voice-1 quarter C 4 <chord> quarter E 4 <chord> quarter G 4 quarter D 4 bar voice-1 rest whole bar",
    )

    def _row(name: str, bk: Path, gen: str = "hw-score-sim@0.10.19", era: str = "20c_21c", preset: str = "modern_clean", subdir: str = "legacy"):
        d = tmp_path / subdir
        d.mkdir(exist_ok=True)
        im = _make_dummy_img(d / f"{name}.jpg")
        return {
            "image": str(im),
            "bekerns": [str(bk)],
            "domain": "hw_sim",
            "generator": gen,
            "era": era,
            "capture": "photo",
            "license": "CC0-1.0",
            "source_id": name,
            "hw_meta": {"preset": preset},
        }

    base_rows = [
        _row("p_cat1", bk_cat1),
        _row("p_cat2", bk_cat2),
        _row("p_cat3a", bk_cat3a),
        _row("p_cat4", bk_cat4),
        # Clean legacy + tablet_dark / tablet_white (Cat 5: MUST PASS)
        _row("ok_clean_1", bk_clean, era="19c"),
        _row("ok_tablet_dark", bk_clean, era="20c_21c", preset="tablet_dark"),
        _row("ok_tablet_white", bk_clean, era="20c_21c", preset="tablet_white"),
        # Certified EXP-D25 row with clef-G-2-8va (post-a66d471 fix -> MUST BYPASS legacy-only pruning!)
        _row("cert_d25_8va", bk_cat1, gen="hw-score-sim@v5+a66d471", era="19c", subdir="exp_d25_unpacked"),
    ]
    base_p = tmp_path / "base_poison.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(base_manifest=base_p, wave_specs=[], validate_gt=True)
    st = summary["stats"]
    assert st["legacy_hwsim_poison_pruned"] == 4
    assert st["legacy_hwsim_poison_by_cat"] == {
        "cat1_clef_8va": 1,
        "cat2_even_lines_tab": 1,
        "cat3a_unrendered_tok": 1,
        "cat4_overstuffed_bar": 1,
    }
    kept_ids = {r["source_id"] for r in rows}
    assert kept_ids == {"ok_clean_1", "ok_tablet_dark", "ok_tablet_white", "cert_d25_8va"}


def test_build_iter28_multipage_work_source_id_not_deduped_on_hwsim(tmp_path: Path):
    """Multi-page EXP-D25 hw_sim rows sharing a work-level source_id with base printed rows must NOT be deduped."""
    bk_ok = _make_bekern(
        tmp_path / "mp_ok.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar",
    )
    im_base_p = _make_dummy_img(tmp_path / "base_printed_p1.jpg")
    base_p = tmp_path / "base_mp.jsonl"
    base_p.write_text(
        json.dumps({
            "image": str(im_base_p), "bekerns": [str(bk_ok)], "domain": "printed",
            "era": "19c", "capture": "photo", "license": "CC0-1.0", "source_id": "renders/QmSharedWork",
        }) + "\n",
        encoding="utf-8",
    )
    d25_dir = tmp_path / "exp_d25_unpacked"
    d25_dir.mkdir(exist_ok=True)
    d25_rows = []
    for pno, era in enumerate(["19c", "19c", "20c_21c", "20c_21c", "20c_21c"]):
        im = _make_dummy_img(d25_dir / f"shared_p{pno}.jpg")
        d25_rows.append({
            "image": str(im), "bekerns": [str(bk_ok)], "domain": "hw_sim",
            "generator": "hw-score-sim@v4+a66d471b", "era": era,
            "capture": "photo" if pno < 3 else "clean", "license": "CC0-1.0",
            "source_id": "renders/QmSharedWork",
        })
    d25_p = tmp_path / "exp_d25_mp.jsonl"
    d25_p.write_text("\n".join(json.dumps(r) for r in d25_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(
        base_manifest=base_p,
        wave_specs=[("exp_d25", d25_p, "hw_sim", None, True)],
        validate_gt=True,
    )
    assert summary["stats"]["sources"]["exp_d25"]["added"] == 5
    assert summary["stats"]["dedup_source_id"] == 0
    assert len(rows) == 6


def test_build_iter28_exp_d26_registered_and_certified_bypass(tmp_path: Path):
    """EXP-D26 is registered in DEFAULT_WAVES and bypasses legacy pre-a66d471 poison pruning."""
    tags = {w[0] for w in b28.DEFAULT_WAVES}
    assert "exp_d25" in tags and "exp_d26" in tags

    bk_8va = _make_bekern(
        tmp_path / "d26_8va.txt",
        "<schema:full> <part> <staff-def> clef-G-2-8va key+0 time-4-4 voice-1 quarter C 4 bar",
    )
    d26_dir = tmp_path / "exp_d26_unpacked"
    d26_dir.mkdir(exist_ok=True)
    d26_rows = []
    for i, era in enumerate(["19c", "19c", "20c_21c", "20c_21c", "20c_21c"]):
        im = _make_dummy_img(d26_dir / f"d26_{i}.jpg")
        d26_rows.append({
            "image": str(im),
            "bekerns": [str(bk_8va)],
            "domain": "hw_sim",
            "generator": "hw-score-sim@v4+a66d471b",
            "era": era,
            "capture": "photo" if i < 3 else "clean",
            "license": "CC0-1.0",
            "source_id": "renders/QmD26Shared",
        })
    d26_p = tmp_path / "exp_d26.jsonl"
    d26_p.write_text("\n".join(json.dumps(r) for r in d26_rows) + "\n", encoding="utf-8")

    rows, summary = b28.build_iter28_manifest(
        base_manifest=None,
        wave_specs=[("exp_d26", d26_p, "hw_sim", None, True)],
        validate_gt=True,
    )
    assert summary["stats"]["sources"]["exp_d26"]["added"] == 5
    assert summary["stats"]["legacy_hwsim_poison_pruned"] == 0
    assert summary["stats"]["hw_sim_bug_b_quarantined"] == 0
    assert len(rows) == 5
