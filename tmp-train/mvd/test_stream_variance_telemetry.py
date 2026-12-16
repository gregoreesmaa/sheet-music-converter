"""Unit tests for G10 StreamVarianceTelemetry (VARIANCE.md v6.3)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stream_variance_telemetry import (
    StreamVarianceTelemetry,
    audit_stream_telemetry_jsonl,
    compute_normalized_entropy,
)

REQUIRED_JSONL_FIELDS = {
    "step",
    "source",
    "renderer",
    "jit_fallback",
    "var10",
    "micro_v6",
    "capture_profile",
    "jpeg_q",
    "staff_space_px",
    "sample_uid",
}


def test_jsonl_emission_rate_and_schema(tmp_path: Path) -> None:
    out_file = tmp_path / "telemetry" / "stream_telemetry.jsonl"
    with StreamVarianceTelemetry(out_file, sample_rate=0.10) as telem:
        for i in range(100):
            telem.record(
                step=i,
                source="pdmx_curated",
                renderer="jit_verovio",
                jit_fallback=(i % 20 == 0),
                var10={"genre": "classical", "capture": "photo" if i % 2 == 0 else "clean"},
                micro_v6={
                    "schema": "micro_v6",
                    "gt_invariance_ok": True,
                    "hide_empty_staves": False,
                    "m0_bracket": ["bare", "square", "slur_arc"][i % 3],
                },
                capture_profile="phone_photo" if i % 2 == 0 else "clean",
                jpeg_q=82 if i % 2 == 0 else None,
                staff_space_px=7.25,
                sample_uid=f"uid_{i}",
            )
        snap = telem.summary()

    assert snap["total_samples"] == 100
    assert snap["emitted_samples"] == 10

    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10
    for line in lines:
        rec = json.loads(line)
        assert REQUIRED_JSONL_FIELDS.issubset(rec.keys())
        assert rec["source"] == "pdmx_curated"
        assert rec["renderer"] == "jit_verovio"
        assert isinstance(rec["var10"], dict)
        assert isinstance(rec["micro_v6"], dict)
        assert rec["staff_space_px"] == pytest.approx(7.25)


def test_jit_fallback_rate_and_rolling_window() -> None:
    telem = StreamVarianceTelemetry(out_path=None, sample_rate=0.0, window_size=100)
    # First 50 samples: 40% fallback (20/50) -> fails <= 0.15 gate.
    for i in range(50):
        telem.record(
            step=i,
            jit_fallback=(i < 20),
            capture_profile="variance_v5" if i % 10 < 6 else "clean",
            sample_uid=f"a_{i}",
        )
    s1 = telem.summary()
    assert s1["jit_fallback_rate"] == pytest.approx(0.40)
    assert s1["gates"]["jit_fallback_ok"] is False

    # Next 100 samples: 5% fallback -> evicts all earlier 50 samples.
    for i in range(100):
        telem.record(
            step=50 + i,
            jit_fallback=(i < 5),
            capture_profile="variance_v5" if i % 10 < 6 else "clean",
            sample_uid=f"b_{i}",
        )
    s2 = telem.summary()
    assert s2["window_samples"] == 100
    assert s2["jit_fallback_rate"] == pytest.approx(0.05)
    assert s2["p_eff"] == pytest.approx(0.60)
    assert s2["gates"]["jit_fallback_ok"] is True
    assert s2["gates"]["p_eff_ok"] is True


def test_h_norm_dead_knob_detection_vs_diverse_pass() -> None:
    # Sanity check compute_normalized_entropy directly.
    h_unif, min_r, tot = compute_normalized_entropy({"a": 50, "b": 50})
    assert h_unif == pytest.approx(1.0)
    assert min_r == pytest.approx(0.5)
    assert tot == 100

    h_const, _, _ = compute_normalized_entropy({"a": 100})
    assert h_const == pytest.approx(0.0)

    # Stream test with min_samples=100:
    # - m0_bracket: balanced 4-way -> diverse PASS (H_norm = 1.0)
    # - m1_flag_style: stuck on single variant -> DEAD (H_norm = 0.0)
    # - m2_slur_curve: 98% / 2% skew -> DEAD (H_norm ~ 0.141 < 0.25)
    # - m3_meter_style: 2 of 3 expected variants observed -> DEAD (min_variant_rate == 0.0)
    telem = StreamVarianceTelemetry(
        out_path=None,
        sample_rate=0.0,
        min_samples=100,
        entropy_threshold=0.25,
        expected_variants={"m3_meter_style": ("standard", "cut_c", "large_sans")},
    )
    brackets = ("bare", "square", "slur_arc", "unbroken")

    # Below min_samples (50 < 100): dead_knobs must stay empty.
    for i in range(50):
        telem.record(
            step=i,
            capture_profile="phone_photo" if i % 10 < 6 else "clean",
            micro_v6={
                "schema": "micro_v6",
                "gt_invariance_ok": True,
                "hide_empty_staves": False,
                "m0_bracket": brackets[i % 4],
                "m1_flag_style": "straight",
                "m2_slur_curve": "flat" if i == 0 else "normal",
                "m3_meter_style": "standard" if i % 2 == 0 else "cut_c",
            },
            sample_uid=f"s_{i}",
        )
    s_early = telem.summary()
    assert s_early["dead_knobs"] == []
    assert "schema" not in s_early["knob_entropy"]
    assert "gt_invariance_ok" not in s_early["knob_entropy"]
    assert "hide_empty_staves" not in s_early["knob_entropy"]

    # Reach 100 samples: dead knobs must now trigger.
    for i in range(50, 100):
        telem.record(
            step=i,
            capture_profile="phone_photo" if i % 10 < 6 else "clean",
            micro_v6={
                "schema": "micro_v6",
                "gt_invariance_ok": True,
                "hide_empty_staves": False,
                "m0_bracket": brackets[i % 4],
                "m1_flag_style": "straight",
                "m2_slur_curve": "flat" if i == 50 else "normal",
                "m3_meter_style": "standard" if i % 2 == 0 else "cut_c",
            },
            sample_uid=f"s_{i}",
        )
    s_full = telem.summary()
    assert s_full["knob_entropy"]["m0_bracket"] == pytest.approx(1.0)
    assert s_full["knob_entropy"]["m1_flag_style"] == pytest.approx(0.0)
    assert s_full["knob_entropy"]["m2_slur_curve"] < 0.25
    assert s_full["knob_min_variant_rate"]["m3_meter_style"] == pytest.approx(0.0)
    assert s_full["dead_knobs"] == ["m1_flag_style", "m2_slur_curve", "m3_meter_style"]
    assert s_full["gates"]["dead_knobs_ok"] is False
    assert s_full["gates"]["g10_pass"] is False

    # Purely diverse stream passes all G10 gates.
    telem_ok = StreamVarianceTelemetry(
        out_path=None,
        sample_rate=0.0,
        min_samples=100,
        expected_variants={"m0_bracket": brackets},
    )
    for i in range(120):
        telem_ok.record(
            step=i,
            jit_fallback=(i % 20 == 0),  # 5% <= 15%
            capture_profile="phone_photo" if i % 10 < 6 else "clean",  # 60% in [55%, 68%]
            micro_v6={
                "m0_bracket": brackets[i % 4],
                "m1_french_beaming": (i % 2 == 0),
            },
            sample_uid=f"ok_{i}",
        )
    s_ok = telem_ok.summary()
    assert s_ok["dead_knobs"] == []
    assert s_ok["gates"]["g10_pass"] is True


def test_repeat_cap_tracking_and_epoch_reset() -> None:
    telem = StreamVarianceTelemetry(out_path=None, sample_rate=0.0, repeat_cap=4)
    for i in range(4):
        telem.record(step=i, capture_profile="phone_photo", sample_uid="page_A")
    assert telem.summary()["max_repeat_count"] == 4
    assert telem.summary()["repeat_cap_violations"] == 0
    assert telem.summary()["gates"]["repeat_cap_ok"] is True

    # 5th occurrence violates repeat_cap=4.
    telem.record(step=4, capture_profile="phone_photo", sample_uid="page_A")
    telem.record(step=5, capture_profile="phone_photo", sample_uid="page_A")
    s_viol = telem.summary()
    assert s_viol["max_repeat_count"] == 6
    assert s_viol["repeat_cap_violations"] == 1
    assert s_viol["gates"]["repeat_cap_ok"] is False

    # Resetting epoch clears repeat counts but keeps rolling window metrics.
    telem.reset_epoch()
    s_reset = telem.summary()
    assert s_reset["max_repeat_count"] == 0
    assert s_reset["repeat_cap_violations"] == 0
    assert s_reset["window_samples"] == 6


def test_thread_safety_replay_and_latency(tmp_path: Path) -> None:
    out_file = tmp_path / "mt_stream.jsonl"
    n_threads = 4
    per_thread = 500

    with StreamVarianceTelemetry(out_file, sample_rate=1.0, min_samples=100) as telem:
        t0 = time.perf_counter()

        def worker(tid: int) -> None:
            for j in range(per_thread):
                telem.record(
                    step=tid * per_thread + j,
                    source="jit_pool",
                    renderer="jit_verovio",
                    jit_fallback=(j % 25 == 0),
                    var10={"capture": "photo" if j % 10 < 6 else "clean"},
                    micro_v6={"m0_bracket": "bare" if j % 2 == 0 else "square"},
                    capture_profile="variance_v5" if j % 10 < 6 else "clean",
                    jpeg_q=85,
                    staff_space_px=6.5,
                    sample_uid=f"t{tid}_u{j}",
                )

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        live = telem.summary()

    total = n_threads * per_thread
    assert live["total_samples"] == total
    assert live["emitted_samples"] == total
    assert live["gates"]["g10_pass"] is True

    # Offline JSONL replay must match live summary.
    replayed = audit_stream_telemetry_jsonl(out_file, min_samples=100)
    assert replayed["total_samples"] == total
    assert replayed["jit_fallback_rate"] == pytest.approx(live["jit_fallback_rate"])
    assert replayed["p_eff"] == pytest.approx(live["p_eff"])
    assert replayed["knob_entropy"] == live["knob_entropy"]
    assert replayed["dead_knobs"] == []

    # Per-sample overhead at 10% sample_rate must be well under 0.1 ms.
    bench_file = tmp_path / "bench_stream.jsonl"
    n_bench = 5000
    with StreamVarianceTelemetry(bench_file, sample_rate=0.10) as bench:
        tb0 = time.perf_counter()
        for i in range(n_bench):
            bench.record(
                step=i,
                source="pdmx",
                renderer="jit_verovio",
                jit_fallback=False,
                var10={"genre": "classical"},
                micro_v6={"m0_bracket": "bare" if i % 2 == 0 else "square"},
                capture_profile="variance_v5" if i % 10 < 6 else "clean",
                jpeg_q=80,
                staff_space_px=7.0,
                sample_uid=f"b_{i}",
            )
        per_sample_ms = ((time.perf_counter() - tb0) * 1000.0) / n_bench
    assert per_sample_ms < 0.1, f"Telemetry too slow: {per_sample_ms:.4f} ms/sample"


def test_train_uni_v2_cli_and_path_resolution(tmp_path: Path) -> None:
    import train_uni_v2 as tv2

    parser = tv2.build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.stream_telemetry_path is None
    assert args_default.stream_telemetry_interval == 500

    # Default when --out-dir is set (non-dry-run) -> <out_dir>/stream_variance_telemetry.jsonl
    resolved = tv2.resolve_stream_telemetry_path(None, tmp_path, dry_run=False)
    assert resolved == tmp_path / "stream_variance_telemetry.jsonl"

    # Dry-run without explicit path -> disabled
    assert tv2.resolve_stream_telemetry_path(None, tmp_path, dry_run=True) is None

    # Explicit "none" or "" disables telemetry even when --out-dir is set
    assert tv2.resolve_stream_telemetry_path("none", tmp_path, dry_run=False) is None
    assert tv2.resolve_stream_telemetry_path("NONE", tmp_path, dry_run=False) is None
    assert tv2.resolve_stream_telemetry_path("", tmp_path, dry_run=False) is None

    # Explicit custom path overrides out_dir and dry_run
    custom = tmp_path / "custom" / "g10.jsonl"
    args_custom = parser.parse_args(
        ["--stream-telemetry-path", str(custom), "--stream-telemetry-interval", "250"]
    )
    assert args_custom.stream_telemetry_interval == 250
    assert tv2.resolve_stream_telemetry_path(args_custom.stream_telemetry_path, None, dry_run=True) == custom


def test_dataset_collate_and_record_batch_stream_telemetry(tmp_path: Path) -> None:
    from PIL import Image
    import train_uni_v2 as tv2
    from uni_omr import UniFullPageDataset, collate_uni_batch

    # Create a tiny disk PNG + bekern pair and a separate JIT clean PNG.
    disk_png = tmp_path / "disk_piece_p01.png"
    jit_png = tmp_path / "jit_verovio_piece.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(disk_png)
    Image.new("RGB", (64, 64), (255, 255, 255)).save(jit_png)
    bekern_path = tmp_path / "disk_piece_p01.bekern"
    bekern_path.write_text("<schema:full> clef-G-2 quarter C 4 bar\n", encoding="utf-8")

    class _SpyJitPool:
        def __init__(self) -> None:
            self.calls = 0

        def try_pop(self, bucket: str):
            self.calls += 1
            if self.calls == 1:
                return {
                    "image_path": str(jit_png),
                    "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                    "bekern_version": "full",
                    "renderer": "verovio",
                    "work_id": "work_jit_001",
                    "source": "pdmx_jit",
                    "micro_v6": {
                        "schema": "micro_v6",
                        "gt_invariance_ok": True,
                        "hide_empty_staves": False,
                        "m0_bracket": "square",
                    },
                    "meta": {"renderer": "verovio", "work_id": "work_jit_001"},
                }
            return None  # Simulate queue-empty JIT fallback on 2nd call

        def release_item(self, item) -> None:
            pass

    ds = UniFullPageDataset(
        [
            {
                "image": disk_png,
                "bekerns": [bekern_path],
                "domain": "printed",
                "bekern_version": "full",
                "work_id": "work_disk_002",
                "source": "openscore_disk",
                "micro_v6": {
                    "schema": "micro_v6",
                    "gt_invariance_ok": True,
                    "hide_empty_staves": False,
                    "m0_bracket": "bare",
                },
            }
        ],
        fullpage_max_dim=64,
        max_seq_len=64,
        augment=False,
        return_uint8=True,
        bekern_full=True,
        online_jit_render_pool=_SpyJitPool(),
        online_jit_render_prob=1.0,
    )

    s_jit = ds[0]
    s_fb = ds[0]
    assert s_jit["stream_telemetry"]["jit_engine"] == "verovio"
    assert s_jit["stream_telemetry"]["jit_fallback"] is False
    assert s_jit["stream_telemetry"]["work_id"] == "work_jit_001"
    assert s_jit["stream_telemetry"]["micro_v6"]["m0_bracket"] == "square"
    assert s_jit["stream_telemetry"]["degrade_applied"] is False

    assert s_fb["stream_telemetry"]["jit_engine"] == "disk"
    assert s_fb["stream_telemetry"]["jit_fallback"] is True
    assert s_fb["stream_telemetry"]["work_id"] == "work_disk_002"
    assert s_fb["stream_telemetry"]["micro_v6"]["m0_bracket"] == "bare"

    batch = collate_uni_batch([s_jit, s_fb])
    assert "stream_telemetry" in batch
    assert len(batch["stream_telemetry"]) == 2

    out_jsonl = tmp_path / "batch_telem.jsonl"
    with StreamVarianceTelemetry(out_jsonl, sample_rate=1.0, min_samples=2) as telem:
        n_rec = tv2.record_batch_stream_telemetry(
            telem,
            step=7,
            sample_ids=batch["sample_ids"],
            domains=batch["domains"],
            batch_meta=batch["stream_telemetry"],
        )
        assert n_rec == 2
        snap = telem.summary()

    assert snap["total_samples"] == 2
    assert snap["jit_fallback_rate"] == pytest.approx(0.5)
    assert snap["p_eff"] == pytest.approx(0.0)
    assert snap["knob_entropy"]["m0_bracket"] == pytest.approx(1.0)

    replayed = audit_stream_telemetry_jsonl(out_jsonl, min_samples=2)
    assert replayed["total_samples"] == 2
    assert replayed["jit_fallback_rate"] == pytest.approx(0.5)
    assert replayed["knob_entropy"]["m0_bracket"] == pytest.approx(1.0)


def test_periodic_summary_emission_and_dead_knob_logging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import train_uni_v2 as tv2

    out_jsonl = tmp_path / "periodic_telem.jsonl"
    with StreamVarianceTelemetry(
        out_jsonl,
        sample_rate=1.0,
        min_samples=20,
        repeat_cap=2,
        flush_every=4096,
    ) as telem:
        for i in range(24):
            tv2.record_batch_stream_telemetry(
                telem,
                step=i + 1,
                sample_ids=["dup_sid" if i < 4 else f"sid_{i}"],
                domains=["printed"],
                batch_meta=[
                    {
                        "source": "pdmx",
                        "jit_engine": "verovio" if i % 4 != 0 else "disk",
                        "jit_fallback": (i % 4 == 0),
                        "work_id": "dup_work" if i < 4 else f"work_{i}",
                        "degrade_applied": (i % 2 == 0),
                        "micro_v6": {
                            "schema": "micro_v6",
                            "m0_bracket": "bare" if i % 2 == 0 else "square",
                            "m1_stuck_knob": "only_val",
                        },
                    }
                ],
            )

        # Non-interval step must not emit log
        assert tv2.maybe_log_stream_telemetry(telem, step=499, interval=500) is None
        assert capsys.readouterr().out == ""

        # Interval step flushes JSONL and prints summary with all required G10 diagnostics
        snap = tv2.maybe_log_stream_telemetry(telem, step=500, interval=500)
        assert snap is not None
        out_txt = capsys.readouterr().out
        assert "[UniOMRv2 stream-telemetry @ step 500]" in out_txt
        assert "jit_fallback_rate=0.2500" in out_txt
        assert "p_eff=0.5000" in out_txt
        assert "repeat_cap_violations=1" in out_txt
        assert "m1_stuck_knob(H=0.000)" in out_txt
        assert out_jsonl.exists() and len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 24


def test_run_train_v2_dry_run_emits_stream_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import train_uni_v2 as tv2

    telem_file = tmp_path / "dry_run_telemetry.jsonl"
    parser = tv2.build_arg_parser()
    args = parser.parse_args(
        [
            "--preset",
            "tiny",
            "--dry-run",
            "--device",
            "cpu",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "16",
            "--log-every",
            "1",
            "--stream-telemetry-path",
            str(telem_file),
            "--stream-telemetry-interval",
            "1",
            "--no-auto-post-sft-rlvr",
        ]
    )
    res = tv2.run_train_v2(args)
    out_txt = capsys.readouterr().out

    assert res["stream_telemetry"] is not None
    assert res["stream_telemetry"]["total_samples"] == 4
    assert "[UniOMRv2 stream-telemetry @ step 1]" in out_txt
    assert "[UniOMRv2 stream-telemetry @ step 2]" in out_txt
    assert telem_file.exists()
