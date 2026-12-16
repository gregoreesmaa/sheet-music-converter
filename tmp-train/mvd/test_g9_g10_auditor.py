"""Unit tests for G6/G7/G9/G10 Auditor CI Upgrades & Closed-Loop Deficit Controller.

Covers:
  1. `audit_hw_variance.py --stream`: Exit 0 on healthy stream vs Exit 2 on every
     `[P0-Stream CI]` violation (`jit_fallback > 15%`, `p_eff` outside `[0.55, 0.68]`,
     `repeat_cap > 4x`, and dead knob `H_norm < 0.25` over `>= 5000` rows).
  2. `audit_hw_variance.py --anti-fingerprint` (G9 + G6 FFT HF/MF IQR):
     - Real PNG 18-D visual + Patch-16 extraction on separable vs matched images
     - 5-fold linear probe AUC (printed generator, hw_sim vs real_hw, neg_control, layer_mask)
     - NMI(visual_18d; ...) <= 0.15 & NMI(generator; labels) <= 0.10
     - Patch-16 crop probe AUC <= 0.80 P0
     - G6 FFT HF/MF IQR >= 0.15
  3. G7 corpus-level `[P0-Manifest CI]` violations in `audit_micro_v6`:
     - `phys_v7.polarity == -1 > 4.0%` -> Exit 2
     - `phys_v7.phi_clean_anchor < 35%` -> Exit 2
     - Compliant `phys_v7` -> Exit 0
  4. `northstar_to_deficits.py` (G10): library + CLI conversion of NorthStar v0.3 eval JSON
     + user-bug tags into prioritized `deficits.json`.
  5. `deficit_jit_controller.py` (G10): `DeficitJitController` box-clamped simplex
     invariants, DoReMi projector reuse + fallback parity, and `AsyncJitRenderPool` kwargs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv
import deficit_jit_controller as djc
import northstar_to_deficits as n2d
import stream_variance_telemetry as svt


def _make_manifest_row(
    idx: int,
    *,
    domain: str = "printed",
    generator: str = "jit_verovio@1.0",
    capture: str | None = None,
    layer_mask: int = 15,
    era: str = "19c",
    tier: str = "T1_solo",
    style: str = "classical",
    purpose: str = "solo_piano",
    orientation: str = "portrait",
    image: str | None = None,
    phys_v7: Dict[str, Any] | None = None,
    visual_18d: List[float] | None = None,
    patch16_features: List[List[float]] | None = None,
) -> Dict[str, Any]:
    cap = capture if capture is not None else ("photo" if (idx % 5) < 3 else "clean")
    ext = "_photo.jpg" if cap == "photo" else ".png"
    row: Dict[str, Any] = {
        "image": image if image is not None else f"D:/tmp/g9_test/p_{idx:05d}{ext}",
        "bekerns": ["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar"],
        "layer_mask": layer_mask,
        "domain": domain,
        "license": "CC0 1.0",
        "source_id": f"src_{idx:05d}",
        "work_id": f"work_{idx:05d}",
        "composer": f"Composer_{idx:05d}",
        "xml_ref": {
            "sha256": f"{idx:064x}",
            "xml_entry": f"w{idx}.xml",
            "page": [1, 1],
            "measures": [[1, 4]],
        },
        "generator": generator,
        "capture": cap,
        "era": era,
        "style": style,
        "purpose": purpose,
        "tier": tier,
        "orientation": orientation,
        "width": 1600,
        "height": 2200,
    }
    if phys_v7 is not None:
        row["phys_v7"] = phys_v7
    if visual_18d is not None:
        row["visual_18d"] = visual_18d
    if patch16_features is not None:
        row["patch16_features"] = patch16_features
    return row


def _write_stream_jsonl(
    path: Path,
    n_rows: int,
    *,
    jit_fallback_frac: float = 0.05,
    photo_frac: float = 0.62,
    max_repeat: int = 2,
    dead_knob: bool = False,
) -> None:
    brackets = ("bare", "square", "curved_arc", "unbroken")
    slopes = ("gould", "steep", "shallow", "flat")
    with svt.StreamVarianceTelemetry(out_path=path, sample_rate=1.0, flush_every=1000) as telem:
        for i in range(n_rows):
            fb = (i / float(max(1, n_rows))) < jit_fallback_frac
            is_photo = ((i % 100) / 100.0) < photo_frac
            uid = f"uid_{i // max(1, max_repeat)}"
            mv6 = {
                "schema": "micro_v6",
                "m0_bracket": "square" if dead_knob else brackets[i % len(brackets)],
                "m1_beam_slope": slopes[i % len(slopes)],
            }
            telem.record(
                step=i,
                source="jit_pool",
                renderer="verovio",
                jit_fallback=fb,
                capture_profile="photo_v5" if is_photo else "clean",
                micro_v6=mv6,
                sample_uid=uid,
            )


# ---------------------------------------------------------------------------
# 1. --stream Exit 0 vs Exit 2 Tests (G10)
# ---------------------------------------------------------------------------


def test_stream_cli_exit_0_healthy_and_exit_2_on_all_p0_violations(tmp_path: Path) -> None:
    # (a) Healthy stream (5200 rows >= 5k dead-knob threshold): Exit 0
    ok_path = tmp_path / "stream_ok.jsonl"
    _write_stream_jsonl(ok_path, 5200, jit_fallback_frac=0.05, photo_frac=0.62, max_repeat=2, dead_knob=False)
    rc_ok = ahv.main(["--stream", str(ok_path)])
    assert rc_ok == 0

    # (b) jit_fallback > 15% -> Exit 2
    bad_fb = tmp_path / "stream_bad_fb.jsonl"
    _write_stream_jsonl(bad_fb, 200, jit_fallback_frac=0.25, photo_frac=0.62, max_repeat=1)
    aud_fb = ahv.audit_stream_telemetry(bad_fb, min_samples=5000)
    assert aud_fb["p0_pass"] is False
    assert any(v["code"] == "stream_jit_fallback_rate" for v in aud_fb["p0_violations"])
    assert ahv.main(["--stream", str(bad_fb)]) == 2

    # (c) p_eff outside [0.55, 0.68] -> Exit 2
    bad_peff = tmp_path / "stream_bad_peff.jsonl"
    _write_stream_jsonl(bad_peff, 200, jit_fallback_frac=0.02, photo_frac=0.20, max_repeat=1)
    aud_peff = ahv.audit_stream_telemetry(bad_peff, min_samples=5000)
    assert aud_peff["p0_pass"] is False
    assert any(v["code"] == "stream_p_eff_band" for v in aud_peff["p0_violations"])
    assert ahv.main(["--stream", str(bad_peff)]) == 2

    # (d) repeat_cap > 4x -> Exit 2
    bad_rep = tmp_path / "stream_bad_rep.jsonl"
    _write_stream_jsonl(bad_rep, 200, jit_fallback_frac=0.02, photo_frac=0.62, max_repeat=6)
    aud_rep = ahv.audit_stream_telemetry(bad_rep, min_samples=5000)
    assert aud_rep["p0_pass"] is False
    assert any(v["code"] == "stream_repeat_cap" for v in aud_rep["p0_violations"])
    assert ahv.main(["--stream", str(bad_rep)]) == 2

    # (e) Dead knob (H_norm < 0.25) over >= 5000 rows -> Exit 2
    bad_dead = tmp_path / "stream_bad_dead.jsonl"
    _write_stream_jsonl(bad_dead, 5200, jit_fallback_frac=0.02, photo_frac=0.62, max_repeat=2, dead_knob=True)
    aud_dead = ahv.audit_stream_telemetry(bad_dead, min_samples=5000)
    assert aud_dead["p0_pass"] is False
    assert any(v["code"] == "stream_dead_knob_entropy" for v in aud_dead["p0_violations"])
    assert ahv.main(["--stream", str(bad_dead)]) == 2


# ---------------------------------------------------------------------------
# 2. --anti-fingerprint (G9) & G6 FFT HF/MF IQR Tests
# ---------------------------------------------------------------------------


def _save_synth_png(path: Path, rng: np.random.Generator, *, bias: float, stripe_amp: float, hf_noise: float) -> None:
    h, w = 96, 96
    img = np.full((h, w), bias, dtype=np.float32)
    # Horizontal staff-like stripes
    for y in range(16, 80, 8):
        img[y : y + 2, 8:88] -= stripe_amp
    img += rng.normal(0.0, hf_noise, size=(h, w)).astype(np.float32)
    arr = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def test_anti_fingerprint_real_images_separable_vs_matched(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()

    # (a) Separable printed generators (verovio bright+smooth vs lilypond dark+noisy) -> Exit 2
    sep_rows: List[Dict[str, Any]] = []
    for i in range(40):
        is_vrv = i < 20
        p = img_dir / f"sep_{i:03d}.png"
        if is_vrv:
            _save_synth_png(p, rng, bias=0.96, stripe_amp=0.65, hf_noise=0.01)
        else:
            _save_synth_png(p, rng, bias=0.72, stripe_amp=0.35, hf_noise=0.14)
        sep_rows.append(
            _make_manifest_row(
                i,
                domain="printed",
                generator="verovio" if is_vrv else "lilypond",
                capture="clean",
                era="19c" if is_vrv else "20c_21c",  # also correlated generator <-> label
                image=str(p),
            )
        )

    sep_aud = ahv.audit_anti_fingerprint(sep_rows, sample_n=100, min_group=10, seed=42)
    assert sep_aud["enabled"] is True
    assert sep_aud["n_visual_extracted"] == 40
    assert sep_aud["p0_pass"] is False
    sep_codes = {v["code"] for v in sep_aud["p0_violations"]}
    assert "g9_printed_generator_auc_p0" in sep_codes
    assert "g9_patch16_auc_p0" in sep_codes
    assert "g9_nmi_visual_18d_generator_p0" in sep_codes
    assert "g9_nmi_generator_era_p0" in sep_codes

    sep_manifest = tmp_path / "sep.jsonl"
    sep_manifest.write_text("\n".join(json.dumps(r) for r in sep_rows) + "\n", encoding="utf-8")
    rc_sep = ahv.main([
        str(sep_manifest),
        "--anti-fingerprint",
        "--min-distribution-rows", "100",
        "--no-check-pixels",
    ])
    assert rc_sep == 2

    # (b) Matched distributions across generators + wide FFT HF/MF IQR -> Exit 0
    matched_rows: List[Dict[str, Any]] = []
    for i in range(60):
        gen = "verovio" if (i % 2 == 0) else "lilypond"
        # Identical visual distribution independent of generator, with wide HF/MF spread
        hf_spread = 0.01 if (i % 4 < 2) else 0.16
        p = img_dir / f"match_{i:03d}.png"
        _save_synth_png(p, rng, bias=0.88, stripe_amp=0.50, hf_noise=hf_spread)
        matched_rows.append(
            _make_manifest_row(
                i,
                domain="printed",
                generator=gen,
                capture="clean",
                era="19c" if (i % 4 < 2) else "20c_21c",  # balanced across both generators
                image=str(p),
            )
        )

    match_aud = ahv.audit_anti_fingerprint(matched_rows, sample_n=100, min_group=10, seed=42)
    assert match_aud["p0_pass"] is True
    assert match_aud["probes_18d"]["printed_generator"]["auc"] <= 0.75
    assert match_aud["patch16_probe"]["max_auc"] <= 0.80
    assert match_aud["g6_fft_hf_mf_iqr"]["evaluated"] is True
    assert match_aud["g6_fft_hf_mf_iqr"]["iqr"] >= 0.15

    match_manifest = tmp_path / "match.jsonl"
    match_manifest.write_text("\n".join(json.dumps(r) for r in matched_rows) + "\n", encoding="utf-8")
    rc_match = ahv.main([
        str(match_manifest),
        "--anti-fingerprint",
        "--min-distribution-rows", "100",
        "--no-check-pixels",
    ])
    assert rc_match == 0


def test_anti_fingerprint_hw_sim_neg_control_and_layer_mask_probes() -> None:
    rng = np.random.default_rng(99)
    rows: List[Dict[str, Any]] = []
    # Separable hw_sim vs real_hw, neg_control vs music, and layer_mask 14 vs 15
    for i in range(80):
        if i < 20:
            dom, lm, shift = "hw_sim", 15, 4.0
        elif i < 40:
            dom, lm, shift = "real_hw_gold", 15, -4.0
        elif i < 60:
            dom, lm, shift = "neg_control", 0, 8.0
        else:
            dom, lm, shift = "printed", 14, -8.0
        vec = (rng.normal(0.0, 0.3, size=18) + shift).tolist()
        vec[17] = 0.05 + 0.5 * (i % 2)  # wide HF/MF IQR
        rows.append(
            _make_manifest_row(
                i,
                domain=dom,
                generator="gen_a" if i % 2 == 0 else "gen_b",
                layer_mask=lm,
                visual_18d=vec,
            )
        )

    aud = ahv.audit_anti_fingerprint(rows, sample_n=200, min_group=10, seed=7)
    codes = {v["code"] for v in aud["p0_violations"]}
    assert aud["p0_pass"] is False
    assert "g9_hw_sim_vs_real_hw_auc_p0" in codes
    assert "g9_neg_control_auc_p0" in codes
    assert "g9_layer_mask_auc_p0" in codes
    assert aud["g6_fft_hf_mf_iqr"]["pass"] is True


# ---------------------------------------------------------------------------
# 3. G7 Corpus-Level Polarity & Clean-Anchor P0 Exit 2 Tests
# ---------------------------------------------------------------------------


def test_g7_corpus_polarity_and_clean_anchor_p0_exit_2(tmp_path: Path) -> None:
    # (a) polarity == -1 at 10% (> 4.0% cap) -> P0 Exit 2
    rows_pol = [
        _make_manifest_row(
            i,
            phys_v7={
                "double_transfer": False,
                "polarity": -1 if i < 2 else 1,  # 2/20 = 10% > 4.0%
                "phi_clean_anchor": i >= 10,     # 10/20 = 50% >= 35%
            },
        )
        for i in range(20)
    ]
    v6_pol = ahv.audit_micro_v6(rows_pol, mode="strict")
    assert v6_pol["p0_pass"] is False
    assert any(v["code"] == "micro_v6_phys_polarity_cap_exceeded" for v in v6_pol["p0_violations"])

    p_pol = tmp_path / "g7_pol.jsonl"
    p_pol.write_text("\n".join(json.dumps(r) for r in rows_pol) + "\n", encoding="utf-8")
    assert ahv.main([str(p_pol), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"]) == 2

    # (b) phi_clean_anchor at 20% (< 35% floor) -> P0 Exit 2
    rows_anc = [
        _make_manifest_row(
            i,
            phys_v7={
                "double_transfer": False,
                "polarity": 1,                   # 0% <= 4.0%
                "phi_clean_anchor": i < 4,       # 4/20 = 20% < 35%
            },
        )
        for i in range(20)
    ]
    v6_anc = ahv.audit_micro_v6(rows_anc, mode="strict")
    assert v6_anc["p0_pass"] is False
    assert any(v["code"] == "micro_v6_phys_clean_anchor_floor" for v in v6_anc["p0_violations"])

    p_anc = tmp_path / "g7_anc.jsonl"
    p_anc.write_text("\n".join(json.dumps(r) for r in rows_anc) + "\n", encoding="utf-8")
    assert ahv.main([str(p_anc), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"]) == 2

    # (c) Compliant G7: polarity==-1 at 2% (<= 4%) and phi_clean_anchor at 40% (>= 35%) -> Exit 0
    rows_ok = [
        _make_manifest_row(
            i,
            phys_v7={
                "double_transfer": False,
                "polarity": -1 if i == 0 else 1,  # 1/50 = 2.0% <= 4.0%
                "phi_clean_anchor": i < 20,       # 20/50 = 40.0% >= 35.0%
            },
        )
        for i in range(50)
    ]
    v6_ok = ahv.audit_micro_v6(rows_ok, mode="strict")
    assert v6_ok["p0_pass"] is True
    p_ok = tmp_path / "g7_ok.jsonl"
    p_ok.write_text("\n".join(json.dumps(r) for r in rows_ok) + "\n", encoding="utf-8")
    assert ahv.main([str(p_ok), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"]) == 0


# ---------------------------------------------------------------------------
# 4. northstar_to_deficits.py Tests (G10)
# ---------------------------------------------------------------------------


def test_northstar_to_deficits_library_and_cli(tmp_path: Path) -> None:
    eval_payload = {
        "schema_version": "1.0.0",
        "benchmark_version": "0.3.0",
        "split": "dev-v1",
        "system_name": "uni-omr-test",
        "layer1_headline": {
            "ns_score": 68.5,
            "worst_stratum_q": 41.0,
            "stratum_scores": {
                "CDR": 89.0,
                "RWP": 76.0,
                "ALS": 71.0,
                "HWM": 41.0,
            },
            "stratum_cfr": {
                "CDR": 0.02,
                "RWP": 0.08,
                "ALS": 0.10,
                "HWM": 0.35,
            },
            "axes_macro": {
                "s_note": 0.82,
                "s_struct": 0.85,
                "s_expr": 0.54,
                "s_play": 0.79,
            },
        },
        "layer3_error_taxonomy": {
            "rhythm_meter_pct": 18.0,
            "engraving_expressive_pct": 24.0,
            "pitch_accidental_pct": 12.0,
        },
        "sub_metrics": {
            "tuplets": 0.52,
            "dynamics": 0.48,
            "slurs": 0.58,
        },
    }
    user_bugs_payload = {
        "tags": {
            "tuplets": {"count": 14, "severity": 0.9},
            "slurs": {"count": 7, "severity": 0.75},
        }
    }

    deficits = n2d.build_deficits_from_northstar(eval_payload, user_bugs=user_bugs_payload, top_k=20)
    assert deficits["schema_version"] == "g10_deficits_v1"
    assert deficits["deficit_count"] > 0

    ids = [d["id"] for d in deficits["prioritized_deficits"]]
    # HWM is the worst stratum and should outrank ALS, RWP, and CDR
    assert ids.index("stratum:HWM") < ids.index("stratum:ALS") < ids.index("stratum:RWP") < ids.index("stratum:CDR")
    assert "user_bug:tuplets" in ids
    assert "primitive:dynamics" in ids

    # Aggregated weights should sum to ~1.0 and boost hw_sim + tuplet/slur/dynamic knobs
    assert abs(sum(deficits["renderer_weights"].values()) - 1.0) < 1e-4
    assert abs(sum(deficits["printed_renderer_weights"].values()) - 1.0) < 1e-4
    assert deficits["renderer_weights"]["hw_sim"] > 0.15
    assert "m0_bracket" in deficits["micro_v6_weights"]
    assert "m3_dyn_style" in deficits["micro_v6_weights"]
    assert "m2_slur_curve" in deficits["micro_v6_weights"]
    assert "domain:hw_sim" in deficits["var10_weights"]

    # End-to-end check: feed NorthStar deficits into DeficitJitController
    jit_out = djc.deficits_to_jit_weights(deficits)
    assert math.isclose(sum(jit_out["renderer_weights"].values()), 1.0, abs_tol=1e-9)
    assert math.isclose(sum(jit_out["printed_weights"].values()), 1.0, abs_tol=1e-9)

    # CLI round-trip
    eval_p = tmp_path / "ns_eval.json"
    bugs_p = tmp_path / "user_bugs.json"
    out_p = tmp_path / "deficits.json"
    eval_p.write_text(json.dumps(eval_payload), encoding="utf-8")
    bugs_p.write_text(json.dumps(user_bugs_payload), encoding="utf-8")
    rc = n2d.main(["--eval", str(eval_p), "--user-bugs", str(bugs_p), "--out", str(out_p), "--top-k", "20"])
    assert rc == 0
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "g10_deficits_v1"
    assert loaded["deficit_count"] == deficits["deficit_count"]


# ---------------------------------------------------------------------------
# 5. DeficitJitController Box-Simplex Invariant Tests (G10)
# ---------------------------------------------------------------------------


def test_deficit_jit_controller_box_simplex_invariants_and_fallback_parity(tmp_path: Path) -> None:
    # Verify DoReMi projector is active and matches local fallback
    assert djc.USING_DOREMI_PROJECTOR is True
    raw_test = {"verovio": 100.0, "lilypond": 0.0001, "musescore": 0.0001, "hw_sim": 1e6}
    w_doremi = djc.project_box_simplex(raw_test, djc.DEFAULT_RENDERER_BOUNDS, target_sum=1.0)
    w_fallback = djc._fallback_project_box_simplex(raw_test, djc.DEFAULT_RENDERER_BOUNDS, target_sum=1.0)
    for k in djc.DEFAULT_RENDERER_BOUNDS:
        assert math.isclose(w_doremi[k], w_fallback[k], abs_tol=1e-9)

    ctrl = djc.DeficitJitController(eta=2.5)

    # Extreme adversarial deficit pushing 100% weight onto hw_sim and 0 onto others
    extreme_deficits = {
        "renderer_signals": {
            "verovio": 0.0,
            "lilypond": 0.0,
            "musescore": 0.0,
            "hw_sim": 1e9,
        },
        "micro_v6_signals": {
            "m0_bracket": 1000.0,
            "m1_beam_slope": 0.0,
            "m2_slur_curve": 0.0,
            "m3_dyn_style": 0.0,
        },
        "var10_signals": {
            "domain:hw_sim": 500.0,
            "capture:photo": 1.0,
            "era:19c": 0.0,
        },
    }
    res = ctrl.update_from_deficits(extreme_deficits)

    rw = res["renderer_weights"]
    pw = res["printed_weights"]
    assert math.isclose(sum(rw.values()), 1.0, abs_tol=1e-9)
    assert math.isclose(sum(pw.values()), 1.0, abs_tol=1e-9)

    # Every floor and cap MUST be strictly respected
    for k, (lo, hi) in ctrl.renderer_bounds.items():
        assert lo - 1e-9 <= rw[k] <= hi + 1e-9, f"{k}={rw[k]} outside [{lo}, {hi}]"
    for k, (lo, hi) in ctrl.printed_bounds.items():
        assert lo - 1e-9 <= pw[k] <= hi + 1e-9, f"{k}={pw[k]} outside [{lo}, {hi}]"

    # hw_sim should hit its upper cap (0.60) but never exceed it
    assert math.isclose(rw["hw_sim"], 0.60, abs_tol=1e-6)
    assert math.isclose(res["hw_sim_prob"], 0.60, abs_tol=1e-6)

    # Auxiliary micro_v6 & var10 maps stay strictly positive (no dead knobs) and sum to 1.0
    assert math.isclose(sum(res["micro_v6_weights"].values()), 1.0, abs_tol=1e-9)
    assert all(v > 0.0 for v in res["micro_v6_weights"].values())
    assert math.isclose(sum(res["var10_weights"].values()), 1.0, abs_tol=1e-9)
    assert all(v > 0.0 for v in res["var10_weights"].values())

    # pool_kwargs matches AsyncJitRenderPool signature
    pk = ctrl.get_pool_kwargs()
    assert set(pk.keys()) == {"printed_weights", "hw_sim_prob", "micro_v6_weights", "var10_weights"}
    assert set(pk["printed_weights"].keys()) == {"verovio", "lilypond", "musescore"}

    # File update & state_dict round-trip
    dp = tmp_path / "deficits.json"
    dp.write_text(json.dumps(extreme_deficits), encoding="utf-8")
    ctrl2 = djc.DeficitJitController()
    ctrl2.load_state_dict(ctrl.state_dict())
    assert ctrl2.step == ctrl.step
    assert math.isclose(ctrl2.hw_sim_prob, ctrl.hw_sim_prob, abs_tol=1e-9)
    res_file = ctrl2.update_from_file(dp)
    assert math.isclose(sum(res_file["renderer_weights"].values()), 1.0, abs_tol=1e-9)
