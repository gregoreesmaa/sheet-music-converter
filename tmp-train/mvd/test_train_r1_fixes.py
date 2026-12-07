"""Unit tests for Training Logic Round 1 fixes in train_uni_v2.py and uni_omr.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr as uo  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _tiny_cfg(**overrides: Any) -> UniOMRv2Config:
    kw: Dict[str, Any] = dict(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        backbone_channels=(16, 24, 32, 32),
        backbone_blocks=(1, 1, 1, 1),
        mtp_k=2,
        grad_checkpoint=False,
        tok_dropout=0.0,
        use_sys_y_aux=True,
        use_sys_count_aux=True,
        use_staff_seg_aux=True,
        use_stroke_hog_head=True,
        sys_staff_bar_head=True,
        max_keep_ratio=0.5,
    )
    kw.update(overrides)
    return UniOMRv2Config(**kw)


def test_skip_dead_aux_heads_preserves_staff_seg_for_geom_and_vprofile() -> None:
    # Default: skip_staff_seg=True bypasses staff_seg_head
    m_plain = UniOMRv2Net(_tiny_cfg(staff_geometry_field=False, enable_vprofile_struct_head=False))
    assert m_plain.staff_seg_head is not None
    with tv2._skip_dead_aux_heads(m_plain, skip_staff_seg=True):
        assert m_plain.staff_seg_head is None
    assert m_plain.staff_seg_head is not None

    # StaffGeometryField enabled: NEVER bypass staff_seg_head
    m_geom = UniOMRv2Net(_tiny_cfg(staff_geometry_field=True, enable_vprofile_struct_head=False))
    assert m_geom.staff_seg_head is not None
    with tv2._skip_dead_aux_heads(m_geom, skip_staff_seg=True):
        assert m_geom.staff_seg_head is not None

    # StructureVerifyHead enabled: NEVER bypass staff_seg_head
    m_vp = UniOMRv2Net(_tiny_cfg(staff_geometry_field=False, enable_vprofile_struct_head=True))
    assert m_vp.staff_seg_head is not None
    with tv2._skip_dead_aux_heads(m_vp, skip_staff_seg=True):
        assert m_vp.staff_seg_head is not None


def test_generate_mtp_speculative_routes_bekern_full_to_model_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_cfg(bekern_full=True, vocab_size=bekern_full.FULL_VOCAB_SIZE, mtp_k=3)
    model = UniOMRv2Net(cfg).eval()
    called: List[bool] = []
    orig_gen = model.generate

    def _spy_generate(*args: Any, **kwargs: Any) -> Any:
        called.append(True)
        return orig_gen(*args, **kwargs)

    monkeypatch.setattr(model, "generate", _spy_generate)
    imgs = torch.rand(1, 3, 64, 64)
    seq, info = tv2.generate_mtp_speculative_v2(model, imgs, max_len=6, return_info=True)
    assert called == [True]
    assert seq.shape[0] == 1
    assert "n_in" in info


def test_cass_path_parity_and_excludes_mode_switch_tokens() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        enable_staff_rectifier=True,
        enable_vprofile_struct_head=True,
        soft_band_cross_attn=True,
        sys_staff_bar_head=True,
        mtp_k=2,
    )
    model = UniOMRv2Net(cfg).train()
    imgs = torch.rand(1, 3, 64, 64)
    open_tid = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]
    close_tid = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    seq = torch.tensor(
        [[bekern_full.BOS_ID, bekern_full.FULL_TOKEN_TO_ID["<schema:full>"], open_tid, close_tid, 10, 11, bekern_full.EOS_ID]],
        dtype=torch.long,
    )
    seen_out_keys: List[set[str]] = []
    orig_cl = model.compute_loss

    def _spy_cl(out_arg: Dict[str, Any], *a: Any, **kw: Any) -> Dict[str, torch.Tensor]:
        seen_out_keys.append({k for k, v in out_arg.items() if v is not None})
        return orig_cl(out_arg, *a, **kw)

    model.compute_loss = _spy_cl  # type: ignore[method-assign]
    losses, out = tv2.forward_and_loss_v2(
        model,
        imgs,
        seq,
        cass_prob=1.0,
        cass_batch_prob=1.0,
        kind="fullpage",
    )
    assert torch.isfinite(losses["loss"])
    assert len(seen_out_keys) == 1
    for key in (
        "tgt_ids",
        "music_past_kvs",
        "mtp_logits_stacked",
        "rect_dy",
        "vprofile_sys_pred",
        "vprofile_staves_pred",
        "sys_staff_bar_pred",
    ):
        assert key in seen_out_keys[0], f"Missing {key} in CASS out dict passed to compute_loss"
    # Mode-switch tokens must NEVER be replaced by CASS even at cass_prob=1.0
    dec_in = out["tgt_ids"][0].tolist()
    assert dec_in[2] == open_tid
    assert dec_in[3] == close_tid


def test_build_sys_staff_bar_targets_vectorized_and_excludes_bar_rest() -> None:
    tok_map = bekern_full.FULL_TOKEN_TO_ID
    bos = bekern_full.BOS_ID
    eos = bekern_full.EOS_ID
    pad = bekern_full.PAD_ID
    sys_id = bekern_full.SYS_ID
    staff_id = tok_map["<staff>"]
    bar_id = tok_map["bar"]
    bar_rest_id = tok_map.get("bar-rest")
    note_id = tok_map["clef-G-2"]

    bar_tids = [
        int(tid)
        for tok, tid in tok_map.items()
        if (tok == "bar" or tok.startswith("bar-")) and tok != "bar-rest"
    ]
    if bar_rest_id is not None:
        assert int(bar_rest_id) not in bar_tids

    # Row 0: sys0 has 2 staves (1 <staff> transition), 2 bars (plus 1 bar-rest which must NOT count as a bar!)
    #        sys1 has 3 staves (2 <staff> transitions in bar 0), 1 bar
    # Row 1: empty (<bos> <eos> <pad>...) -> mask all False
    r0 = [bos, note_id, staff_id, note_id, bar_id, bar_rest_id or note_id, bar_id, sys_id, note_id, staff_id, staff_id, bar_id, eos, pad]
    r1 = [bos, eos] + [pad] * (len(r0) - 2)
    seq_in = torch.tensor([r0[:-1], r1[:-1]], dtype=torch.long)

    tgts, mask = tv2.build_sys_staff_bar_targets(
        seq_in,
        sys_token_id=sys_id,
        staff_token_id=staff_id,
        bar_token_ids=bar_tids,
        pad_token_id=pad,
        eos_token_id=eos,
    )
    assert mask[0, 0].item() is True
    assert mask[0, 7].item() is True
    assert int(mask[0].sum().item()) == 2
    assert int(mask[1].sum().item()) == 0
    assert tgts[0, 0].tolist() == pytest.approx([2.0, 2.0])
    assert tgts[0, 7].tolist() == pytest.approx([3.0, 1.0])


def test_manifest_rows_engraver_broadening_and_trust_mask_preserved(tmp_path: Path) -> None:
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_p)
    bek_p = tmp_path / "p1.bekern"
    bek_p.write_text("clef-G-2 bar clef-G-2 bar\n", encoding="utf-8")

    manifest = tmp_path / "m.jsonl"
    recs = [
        {
            "image": str(img_p),
            "bekerns": [str(bek_p)],
            "domain": "legacy_printed",
            "engraver": "lilypond",
            "bekern_version": "v2a",
            "trusted_measures": [0],
        },
        {
            "image": str(img_p),
            "bekerns": [str(bek_p)],
            "domain": "rare_printed",
            "engraver": "verovio",
            "bekern_version": "v2a",
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    rows = tv2.load_fullpage_manifest_rows(manifest)
    assert len(rows) == 2
    assert rows[0][2] == "non_musescore_engraved"
    assert rows[1][2] == "non_musescore_engraved"
    assert len(rows[0]) == 6 and rows[0][5] == {"trusted_measures": [0]}
    assert len(rows[1]) == 4

    ds = uo.UniFullPageDataset(rows, fullpage_max_dim=128, augment=False, multi_scale=False)
    # Shared-memory int64 fullpage_max_dim check
    assert ds._fullpage_max_dim_shared.dtype == torch.int64
    assert ds.fullpage_max_dim == 128
    ds.fullpage_max_dim = 256
    assert int(ds._fullpage_max_dim_shared[0].item()) == 256
    assert ds.fullpage_max_dim == 256

    sample0 = ds[0]
    assert "trust_mask" in sample0
    assert sample0["trust_mask"].dtype == torch.bool
    sample1 = ds[1]
    assert "trust_mask" not in sample1


def test_cross_style_kl_empty_mask_branchless_and_cli_fail_fast() -> None:
    la = torch.randn(2, 4, 10, requires_grad=True)
    lb = torch.randn(2, 4, 10)
    zero_mask = torch.zeros(2, 4, dtype=torch.bool)
    kl = tv2.compute_cross_style_logit_kl(la, lb, mask=zero_mask)
    assert float(kl.item()) == 0.0
    kl.backward()
    assert la.grad is not None and torch.all(la.grad == 0.0)

    args = tv2.build_arg_parser().parse_args(["--dry-run", "--steps", "1", "--device", "cpu", "--cross-style-kl-weight", "0.1"])
    with pytest.raises(ValueError, match="cross-style-kl-weight"):
        tv2.run_train_v2(args)


def test_windows_dl_kwargs_snapshot_to_cpu_and_no_dup_specular_glare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tv2.sys, "platform", "win32")
    kw = tv2._linux_dl_kwargs(num_workers=2, device=torch.device("cuda", 0), base_seed=123)
    assert kw["pin_memory"] is False
    assert kw["num_workers"] == 2
    assert "worker_init_fn" in kw and callable(kw["worker_init_fn"])

    t = torch.randn(4, 4)
    snap = tv2._snapshot_to_cpu({"w": t})
    assert snap["w"].device.type == "cpu"
    assert not snap["w"].is_pinned()
    assert snap["w"].data_ptr() != t.data_ptr()

    # Verify duplicate shadowed _apply_specular_glare was removed from uni_omr.py
    src = (MVD_DIR / "uni_omr.py").read_text(encoding="utf-8")
    assert src.count("def _apply_specular_glare(") == 1
