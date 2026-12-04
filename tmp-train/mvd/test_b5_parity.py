"""Unit tests for Silent Bug B5 parity fixes:
1. InkTokenRouterV2 respects configured saliency_thr (no silent max(..., 0.15) clamp),
   supports explicit eval_saliency_thr / --router-eval-thr override, and exposes active
   eval threshold + train-vs-eval keep ratio in info/attributes.
2. --raw-decode disables EVERY heuristic across eval_uni_suite31.py,
   eval_uni_northstar_infer.py, and uni_omr_v2._decode_utf8_text_span (including
   DecodeGuardConfig, truncate_duplicate_trailing_systems, oemer dewarp, min_max_dim,
   struct_mbr, mode_gate_conf_thresh=0.0, measure_beam_size=1, and UTF-8 byte-cycle /
   'Son nen'x3 word-cycle breakers).
3. CLI --raw-decode and --router-eval-thr flags parse cleanly on both eval runners.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full  # noqa: E402
import eval_uni_northstar_infer as nsi  # noqa: E402
import eval_uni_suite31 as ev  # noqa: E402
import uni_omr_v2  # noqa: E402


def test_router_v2_no_silent_015_override_and_explicit_override() -> None:
    """InkTokenRouterV2 must respect saliency_thr=0.05 (no silent 0.15 clamp) and expose keep-ratio telemetry."""
    torch.manual_seed(42)
    router = uni_omr_v2.InkTokenRouterV2(
        d_model=16,
        dynamic_routing=True,
        min_keep_ratio=0.10,
        max_keep_ratio=0.90,
        saliency_thr=0.05,
        use_ink_prior=False,
        vrfm_band_alpha=0.0,
        max_mem_tokens=1024,
    ).eval()

    # Construct saliency_logits so sigmoid(score) has 10% at ~0.50 (p10=0.50),
    # 40% at ~0.60 (delta = +0.10: ABOVE 0.05, BELOW 0.15!), and 50% at ~0.50.
    H_p, W_p = 10, 10  # N = 100
    raw_logits = torch.zeros(1, 1, H_p, W_p, dtype=torch.float32)  # sigmoid(0) = 0.50
    raw_logits[:, :, :4, :] = 0.4055  # sigmoid(0.4055) ~= 0.60 -> delta = +0.10

    class _ConstSaliency(torch.nn.Module):
        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            return raw_logits

    router.saliency_net = _ConstSaliency()
    feat = torch.zeros(1, 16, H_p, W_p)

    # 1. With saliency_thr=0.05 and no override: delta=+0.10 > 0.05 -> keeps all 40 patches!
    with torch.no_grad():
        _, _, info_005 = router(feat, images=None)
    assert abs(router.active_eval_saliency_thr - 0.05) < 1e-9
    assert abs(info_005["active_eval_saliency_thr"] - 0.05) < 1e-9
    assert abs(info_005["configured_saliency_thr"] - 0.05) < 1e-9
    assert info_005["eval_saliency_thr_override"] is None
    assert abs(info_005["train_keep_ratio"] - 0.90) < 1e-9
    assert info_005["k_kept"] == 40, (
        f"Expected k_kept=40 at saliency_thr=0.05 (delta=+0.10), got {info_005['k_kept']} "
        "(silent 0.15 override would have dropped to k_min=10!)"
    )
    assert abs(info_005["eval_keep_ratio"] - 0.40) < 1e-6
    assert abs(router.last_eval_keep_ratio - 0.40) < 1e-6

    # 2. Explicit eval_saliency_thr=0.15 via override_router_eval_thr -> delta=+0.10 < 0.15 -> k_min=10!
    dummy_model = SimpleNamespace(encoder=SimpleNamespace(router=router))
    with ev.override_router_eval_thr(dummy_model, 0.15):
        with torch.no_grad():
            _, _, info_015 = router(feat, images=None)
        assert abs(router.active_eval_saliency_thr - 0.15) < 1e-9
        assert abs(info_015["active_eval_saliency_thr"] - 0.15) < 1e-9
        assert info_015["eval_saliency_thr_override"] == 0.15
        assert info_015["k_kept"] == 10, f"Expected k_min=10 at explicit thr=0.15, got {info_015['k_kept']}"

    # Restored cleanly after context exit
    assert router.eval_saliency_thr is None
    assert abs(router.active_eval_saliency_thr - 0.05) < 1e-9


def test_raw_decode_bypasses_utf8_word_and_byte_cycle_breakers() -> None:
    """--raw-decode must bypass BOTH the byte-cycle guard and 'Son nen'x3 word-cycle breaker in _decode_utf8_text_span."""
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=32,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        n_heads=2,
        n_kv_heads=2,
        ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 16, 32, 32),
        backbone_blocks=(1, 1, 1, 1),
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        mtp_k=1,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()

    # Scripted byte sequence: "Son nen Son nen Son nen" followed by TEXT_EOS_ID
    scripted: List[int] = list(b"Son nen Son nen Son nen ") + [bekern_full.TEXT_EOS_ID]
    step_idx = {"i": 0}

    def _fake_decode_tokens_impl(*_args: Any, **_kwargs: Any):
        idx = min(step_idx["i"], len(scripted) - 1)
        tok = scripted[idx]
        step_idx["i"] += 1
        logits = torch.full((1, 1, bekern_full.TEXT_VOCAB_SIZE), -10.0)
        logits[0, 0, tok] = 10.0
        return None, None, None, logits, None

    model._decode_tokens_impl = _fake_decode_tokens_impl  # type: ignore[method-assign]
    dummy_mem = torch.zeros(1, 4, 32)

    # 1. Default (guarded): 'Son nen' x 3 triggers the word repetition breaker and trims to "Son nen"
    step_idx["i"] = 0
    guarded = model._decode_utf8_text_span(dummy_mem, None, max_len=64, past_kvs_b=())
    guarded_str = bytes(b for b in guarded[1:-1] if 0 <= b < 256).decode("utf-8")
    assert guarded_str == "Son nen", f"Expected guarded breaker to trim 'Son nen'x3 -> 'Son nen', got {guarded_str!r}"

    # 2. Under --raw-decode (via apply_raw_decode_overrides(args, model=model)): full unclipped output preserved!
    args = SimpleNamespace(raw_decode=True, struct_mbr=True, measure_beam_size=4)
    assert ev.apply_raw_decode_overrides(args, model=model) is True
    assert model._raw_decode_bypass_text_cycle_guard is True
    assert model.cfg.mode_gate_conf_thresh == 0.0
    assert args.struct_mbr is False
    assert args.measure_beam_size == 1
    assert args.oemer_dewarp is False
    assert args.min_max_dim == 0
    assert args.skip_dup_sys_trunc is True
    assert ev._build_decode_guard_cfg(args) is None

    step_idx["i"] = 0
    raw_out = model._decode_utf8_text_span(dummy_mem, None, max_len=64, past_kvs_b=())
    raw_str = bytes(b for b in raw_out[1:-1] if 0 <= b < 256).decode("utf-8")
    assert raw_str == "Son nen Son nen Son nen ", (
        f"Expected --raw-decode to bypass UTF-8 cycle breaker completely, got {raw_str!r}"
    )


def test_raw_decode_cli_flags_and_northstar_dewarp_guard() -> None:
    """Verify --raw-decode and --router-eval-thr CLI parsing on both eval_uni_suite31 and eval_uni_northstar_infer."""
    # 1. eval_uni_suite31 parser
    p = ev.build_arg_parser()
    a_s31 = p.parse_args(["--ckpt", "dummy.pt", "--raw-decode", "--router-eval-thr", "0.12", "--oemer-dewarp"])
    assert a_s31.raw_decode is True
    assert abs(a_s31.router_eval_thr - 0.12) < 1e-9
    ev.apply_raw_decode_overrides(a_s31)
    assert a_s31.oemer_dewarp is False
    assert a_s31.min_max_dim == 0
    assert a_s31.mode_gate_thresh == 0.0
    assert a_s31.skip_dup_sys_trunc is True
    assert ev._build_decode_guard_cfg(a_s31) is None

    # 2. eval_uni_northstar_infer parser
    a_ns = nsi.build_args([
        "--ckpt", "dummy.pt",
        "--manifest", "m.json",
        "--pred-dir", "out",
        "--raw-decode",
        "--router-eval-thr", "0.08",
        "--struct-mbr",
    ])
    assert a_ns.raw_decode is True
    assert abs(a_ns.router_eval_thr - 0.08) < 1e-9
    ev.apply_raw_decode_overrides(a_ns)
    assert a_ns.struct_mbr is False
    assert a_ns.oemer_dewarp is False
    assert a_ns.min_max_dim == 0
    assert a_ns.mode_gate_thresh == 0.0

    # 3. Verify eval_uni_northstar_infer.py gates oemer_staffline_vertical_dewarp under --raw-decode
    ns_src = (MVD_DIR / "eval_uni_northstar_infer.py").read_text(encoding="utf-8")
    assert 'if not bool(getattr(args, "raw_decode", False)):' in ns_src
    assert "oemer_staffline_vertical_dewarp" in ns_src

    # 4. Dry-run --help on eval_uni_suite31.py
    proc = subprocess.run(
        [sys.executable, str(MVD_DIR / "eval_uni_suite31.py"), "--raw-decode", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--raw-decode" in proc.stdout
    assert "--router-eval-thr" in proc.stdout


if __name__ == "__main__":
    test_router_v2_no_silent_015_override_and_explicit_override()
    print("[PASS] test_router_v2_no_silent_015_override_and_explicit_override")
    test_raw_decode_bypasses_utf8_word_and_byte_cycle_breakers()
    print("[PASS] test_raw_decode_bypasses_utf8_word_and_byte_cycle_breakers")
    test_raw_decode_cli_flags_and_northstar_dewarp_guard()
    print("[PASS] test_raw_decode_cli_flags_and_northstar_dewarp_guard")
    print("ALL B5 PARITY TESTS PASSED")
