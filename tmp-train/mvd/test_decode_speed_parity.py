"""CPU-only bit-exact parity tests for Fix #1 decode speed optimizations.

Covers:
  1. ``_slice_past_kvs_batch`` zero-copy safety (both YOCO dict and non-YOCO list,
     B=1 and B=2): ``cross_banks`` and ``self_banks`` are never cloned, and running
     ``_decode_utf8_text_span`` never mutates the caller's live KV cache.
  2. ``_decode_utf8_text_span`` exact bit-for-bit parity against the reference
     ``utf8_valid_next_byte_mask`` + masked-argmax logic (including multi-byte UTF-8
     continuation states, tie-breaking, anti-loop trimming, and ``disable_utf8_mask``).
  3. ``generate_mtp_spec`` bit-exact parity on a tiny CPU ``UniOMRv2Net`` across
     B=1 & B=2, ``use_mtp=True`` vs ``use_mtp=False``, ``use_grammar=True/False``,
     and with ``eos_progress_gate`` / ``band_bias_alpha`` (``gen_extra``) active.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pytest  # noqa: E402
import torch  # noqa: E402

import bekern_full  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import text_decode_guards  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


def _make_tiny_model(
    *,
    use_yoco_cla: bool = True,
    bekern_full_mode: bool = True,
    mtp_k: int = 4,
    use_eos_progress_gate: bool = False,
    seed: int = 123,
) -> v2.UniOMRv2Net:
    torch.manual_seed(seed)
    kw: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=128,
        mtp_k=mtp_k,
        aniso_patch_merger=True,
        use_yoco_cla=use_yoco_cla,
        yoco_cross_banks=(0, 1),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=use_yoco_cla,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        mode_gate_layers=1,
        mode_gate_rank=8,
        use_chained_mtp=True,
        use_quantvla_head_temp=True,
        use_bd3_repair_head=False,
        enable_vprofile_struct_head=use_eos_progress_gate,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
    )
    if bekern_full_mode:
        kw.update(
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )
    else:
        kw.update(bekern_full=False, vocab_size=265)
    return v2.UniOMRv2Net(v2.UniOMRv2Config(**kw)).eval()


def _snapshot_kvs(past_kvs: Any) -> Any:
    if isinstance(past_kvs, dict):
        return {
            "self_banks": [
                (kv[0].clone(), kv[1].clone()) if kv is not None else None
                for kv in past_kvs["self_banks"]
            ],
            "cross_banks": [
                (kv[0].clone(), kv[1].clone()) if kv is not None else None
                for kv in past_kvs["cross_banks"]
            ],
        }
    out = []
    for entry in past_kvs:
        if entry is None:
            out.append(None)
        else:
            skv, ckv = entry
            s_out = (skv[0].clone(), skv[1].clone()) if skv is not None else None
            c_out = (ckv[0].clone(), ckv[1].clone()) if ckv is not None else None
            out.append((s_out, c_out))
    return out


def _assert_kvs_equal(a: Any, b: Any) -> None:
    if isinstance(a, dict):
        for key in ("self_banks", "cross_banks"):
            assert len(a[key]) == len(b[key])
            for x, y in zip(a[key], b[key]):
                if x is None:
                    assert y is None
                else:
                    assert torch.equal(x[0], y[0])
                    assert torch.equal(x[1], y[1])
    else:
        assert len(a) == len(b)
        for ea, eb in zip(a, b):
            if ea is None:
                assert eb is None
            else:
                for sub_a, sub_b in zip(ea, eb):
                    if sub_a is None:
                        assert sub_b is None
                    else:
                        assert torch.equal(sub_a[0], sub_b[0])
                        assert torch.equal(sub_a[1], sub_b[1])


# ---------------------------------------------------------------------------
# 1. _slice_past_kvs_batch zero-copy & non-mutation safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_yoco_cla", [True, False])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_slice_past_kvs_batch_zero_copy_and_no_mutation(use_yoco_cla: bool, batch_size: int):
    model = _make_tiny_model(use_yoco_cla=use_yoco_cla, bekern_full_mode=True, seed=11)
    torch.manual_seed(7)
    imgs = torch.randn(batch_size, 3, 64, 64)
    with torch.no_grad():
        mem, _, router_info = model.encode_image(imgs, return_aux=False)
        coord_feat = router_info.get("coord_feat")
        init_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat)
        bos = torch.full((batch_size, 1), model.cfg.resolved_bos_id(), dtype=torch.long)
        _, _, _, _, past_kvs = model._decode_tokens_impl(
            bos,
            memory=None,
            return_mtp=False,
            return_aux=False,
            past_kvs=init_kvs,
            use_cache=True,
            apply_tok_dropout=False,
        )

        snap = _snapshot_kvs(past_kvs)
        b_idx = 0 if batch_size == 1 else 1
        sliced = model._slice_past_kvs_batch(past_kvs, b_idx)

        # Verify zero-copy: tensors share underlying storage (no .clone())
        if use_yoco_cla:
            if batch_size == 1:
                assert sliced["cross_banks"] is past_kvs["cross_banks"]
            for s_kv, orig_kv in zip(sliced["cross_banks"], past_kvs["cross_banks"]):
                if orig_kv is not None:
                    assert s_kv[0].untyped_storage().data_ptr() == orig_kv[0].untyped_storage().data_ptr()
                    assert s_kv[1].untyped_storage().data_ptr() == orig_kv[1].untyped_storage().data_ptr()
            for s_kv, orig_kv in zip(sliced["self_banks"], past_kvs["self_banks"]):
                if orig_kv is not None:
                    assert s_kv[0].untyped_storage().data_ptr() == orig_kv[0].untyped_storage().data_ptr()
                    assert s_kv[1].untyped_storage().data_ptr() == orig_kv[1].untyped_storage().data_ptr()
        else:
            for (s_skv, s_ckv), (o_skv, o_ckv) in zip(sliced, past_kvs):
                if o_ckv is not None:
                    assert s_ckv[0].untyped_storage().data_ptr() == o_ckv[0].untyped_storage().data_ptr()
                    assert s_ckv[1].untyped_storage().data_ptr() == o_ckv[1].untyped_storage().data_ptr()
                if o_skv is not None:
                    assert s_skv[0].untyped_storage().data_ptr() == o_skv[0].untyped_storage().data_ptr()
                    assert s_skv[1].untyped_storage().data_ptr() == o_skv[1].untyped_storage().data_ptr()

        # Running _decode_utf8_text_span on sliced must NOT mutate original past_kvs!
        mem_b = model._slice_mem_batch(mem, b_idx)
        coord_b = coord_feat[b_idx : b_idx + 1] if coord_feat is not None else None
        open_id = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]
        span = model._decode_utf8_text_span(
            mem_b,
            coord_b,
            max_len=12,
            past_kvs_b=sliced,
            open_tok_id=open_id,
        )
        assert span[0] == bekern_full.TEXT_BOS_ID
        assert span[-1] == bekern_full.TEXT_EOS_ID
        _assert_kvs_equal(past_kvs, snap)


# ---------------------------------------------------------------------------
# 2. _decode_utf8_text_span bit-exact parity vs reference mask + argmax
# ---------------------------------------------------------------------------


def _reference_decode_utf8_text_span(
    model: v2.UniOMRv2Net,
    mem_b: Any,
    coord_b: Optional[torch.Tensor],
    max_len: int,
    past_kvs_b: Any,
    open_tok_id: Optional[int],
    disable_cycle_guard: bool = False,
    disable_utf8_mask: bool = False,
) -> List[int]:
    """Unoptimized reference implementation matching original _decode_utf8_text_span."""
    ref_t = mem_b[-1] if isinstance(mem_b, (tuple, list)) else mem_b
    device = ref_t.device
    if past_kvs_b is not None:
        text_kvs = past_kvs_b
        if open_tok_id is not None:
            open_t = torch.tensor([[int(open_tok_id)]], dtype=torch.long, device=device)
            _, _, _, _, text_kvs = model._decode_tokens_impl(
                open_t,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=text_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                use_text_emb=False,
            )
    else:
        text_kvs = model.precompute_cross_kv(mem_b, coord_feat=coord_b)
    cur = torch.full((1, 1), bekern_full.TEXT_BOS_ID, dtype=torch.long, device=device)
    out_bytes: List[int] = [bekern_full.TEXT_BOS_ID]
    for _ in range(max(1, max_len)):
        _, _, _, txt_logits, text_kvs = model._decode_tokens_impl(
            cur,
            memory=None,
            return_mtp=False,
            return_aux=False,
            past_kvs=text_kvs,
            use_cache=True,
            apply_tok_dropout=False,
            use_text_emb=True,
        )
        assert txt_logits is not None
        step_logits = txt_logits[0, -1, :].clone()
        sys_lyr_open_id = bekern_full.FULL_TOKEN_TO_ID.get("<sys_lyr>")
        use_sys_lyr_struct = (
            open_tok_id is not None
            and sys_lyr_open_id is not None
            and int(open_tok_id) == int(sys_lyr_open_id)
        )
        if use_sys_lyr_struct:
            utf8_mask = text_decode_guards.sys_lyr_structural_next_byte_mask(
                out_bytes,
                vocab_size=int(step_logits.shape[0]),
                eos_id=bekern_full.TEXT_EOS_ID,
            )
            mask_t = torch.tensor(utf8_mask, dtype=torch.bool, device=step_logits.device)
            step_logits.masked_fill_(~mask_t, float("-inf"))
        elif not disable_utf8_mask:
            utf8_mask = text_decode_guards.utf8_valid_next_byte_mask(
                out_bytes,
                vocab_size=int(step_logits.shape[0]),
                eos_id=bekern_full.TEXT_EOS_ID,
            )
            mask_t = torch.tensor(utf8_mask, dtype=torch.bool, device=step_logits.device)
            step_logits.masked_fill_(~mask_t, float("-inf"))
        else:
            if bekern_full.TEXT_BOS_ID < step_logits.shape[0]:
                step_logits[bekern_full.TEXT_BOS_ID] = float("-inf")
            if bekern_full.TEXT_PAD_ID < step_logits.shape[0]:
                step_logits[bekern_full.TEXT_PAD_ID] = float("-inf")
        nxt = int(step_logits.argmax(dim=-1).item())
        out_bytes.append(nxt)
        if nxt == bekern_full.TEXT_EOS_ID:
            break
        if not disable_cycle_guard:
            broke, trimmed_body = text_decode_guards.detect_and_trim_text_loop(out_bytes)
            if broke:
                out_bytes = [bekern_full.TEXT_BOS_ID] + trimmed_body
                break
        cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
    if out_bytes[-1] != bekern_full.TEXT_EOS_ID:
        if not disable_utf8_mask:
            clean_body = text_decode_guards.strip_incomplete_utf8_tail(out_bytes[1:])
            out_bytes = [bekern_full.TEXT_BOS_ID] + clean_body
        out_bytes.append(bekern_full.TEXT_EOS_ID)
    return out_bytes


@pytest.mark.parametrize("disable_utf8_mask", [False, True])
@pytest.mark.parametrize("disable_cycle_guard", [False, True])
def test_decode_utf8_text_span_bit_exact_parity_tiny_net(
    disable_utf8_mask: bool, disable_cycle_guard: bool
):
    model = _make_tiny_model(use_yoco_cla=True, bekern_full_mode=True, seed=29)
    model._raw_decode_bypass_utf8_mask = disable_utf8_mask
    torch.manual_seed(31)
    imgs = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        mem, _, router_info = model.encode_image(imgs, return_aux=False)
        coord_feat = router_info.get("coord_feat")
        init_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat)
        open_id = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]

        got = model._decode_utf8_text_span(
            mem,
            coord_feat,
            max_len=32,
            past_kvs_b=model._slice_past_kvs_batch(init_kvs, 0),
            open_tok_id=open_id,
            disable_cycle_guard=disable_cycle_guard,
        )
        ref = _reference_decode_utf8_text_span(
            model,
            mem,
            coord_feat,
            max_len=32,
            past_kvs_b=model._slice_past_kvs_batch(init_kvs, 0),
            open_tok_id=open_id,
            disable_cycle_guard=disable_cycle_guard,
            disable_utf8_mask=disable_utf8_mask,
        )
        assert got == ref
        if not disable_utf8_mask:
            # Must decode as strictly valid UTF-8 with zero replacement chars
            body = bytes(b for b in got[1:-1] if 0 <= b < 256)
            body.decode("utf-8", errors="strict")


def test_decode_utf8_text_span_multibyte_and_loop_trim_parity():
    """Verify multi-byte UTF-8 continuation states (2/3/4-byte, E0/ED/F0/F4) & loop trim."""
    model = _make_tiny_model(use_yoco_cla=True, bekern_full_mode=True, seed=41)
    v_text = bekern_full.TEXT_VOCAB_SIZE
    # Script logits that exercise:
    # - 2-byte UTF-8 'ä' (0xC3, 0xA4),
    # - 3-byte UTF-8 U+0800 lead 0xE0 (restricted cont 0xA0..0xBF, must reject 0x80),
    # - 4-byte UTF-8 U+10000 lead 0xF0 (restricted cont 0x90..0xBF),
    # - tie-breaking on equal max logits,
    # - EOS.
    target_steps = [
        # Step 0: prefer 0xC3 (lead for 2-byte)
        {0xC3: 10.0, 0x80: 20.0},  # 0x80 is invalid at boundary -> must pick 0xC3
        # Step 1: inside 2-byte -> EOS has higher logit but is forbidden; tie between 0xA4 and 0xA5 -> must pick 0xA4
        {bekern_full.TEXT_EOS_ID: 50.0, 0xA4: 10.0, 0xA5: 10.0},
        # Step 2: 0xE0 lead (next byte must be in 0xA0..0xBF)
        {0xE0: 10.0},
        # Step 3: 0x85 is out of [0xA0, 0xBF] -> must pick 0xA0
        {0x85: 50.0, 0xA0: 10.0},
        # Step 4: second continuation byte in [0x80, 0xBF]
        {0x80: 10.0},
        # Step 5: 0xF0 lead (next byte must be in 0x90..0xBF)
        {0xF0: 10.0},
        # Step 6: 0x8F out of [0x90, 0xBF] -> must pick 0x90
        {0x8F: 50.0, 0x90: 10.0},
        # Step 7..8: two continuation bytes
        {0x80: 10.0},
        {0x80: 10.0},
        # Step 9: EOS
        {bekern_full.TEXT_EOS_ID: 10.0},
    ]

    step_idx = [0]

    def _fake_decode_tokens_impl(token_ids, **kwargs):
        if not kwargs.get("use_text_emb", False):
            return None, None, None, None, kwargs.get("past_kvs")
        idx = min(step_idx[0], len(target_steps) - 1)
        step_idx[0] += 1
        logits = torch.full((1, 1, v_text), -5.0, dtype=torch.float32)
        for k, val in target_steps[idx].items():
            logits[0, 0, k] = val
        return None, None, None, logits, kwargs.get("past_kvs")

    orig_impl = model._decode_tokens_impl
    model._decode_tokens_impl = _fake_decode_tokens_impl  # type: ignore[assignment]
    try:
        dummy_mem = torch.zeros(1, 4, 64)
        step_idx[0] = 0
        got = model._decode_utf8_text_span(dummy_mem, None, max_len=20, past_kvs_b={"self_banks": [], "cross_banks": []})
        step_idx[0] = 0
        ref = _reference_decode_utf8_text_span(
            model,
            dummy_mem,
            None,
            max_len=20,
            past_kvs_b={"self_banks": [], "cross_banks": []},
            open_tok_id=None,
        )
        assert got == ref
        expected = [
            bekern_full.TEXT_BOS_ID,
            0xC3, 0xA4,
            0xE0, 0xA0, 0x80,
            0xF0, 0x90, 0x80, 0x80,
            bekern_full.TEXT_EOS_ID,
        ]
        assert got == expected
        bytes(got[1:-1]).decode("utf-8", errors="strict")

        # Also verify periodic byte-loop trimming parity (repeating "ab" 6+ times).
        loop_bytes = [ord("a"), ord("b")]
        loop_step = [0]

        def _fake_loop_impl(token_ids, **kwargs):
            if not kwargs.get("use_text_emb", False):
                return None, None, None, None, kwargs.get("past_kvs")
            b_val = loop_bytes[loop_step[0] % 2]
            loop_step[0] += 1
            logits = torch.full((1, 1, v_text), -5.0, dtype=torch.float32)
            logits[0, 0, b_val] = 10.0
            return None, None, None, logits, kwargs.get("past_kvs")

        model._decode_tokens_impl = _fake_loop_impl  # type: ignore[assignment]
        loop_step[0] = 0
        got_loop = model._decode_utf8_text_span(
            dummy_mem, None, max_len=30, past_kvs_b={"self_banks": [], "cross_banks": []}
        )
        loop_step[0] = 0
        ref_loop = _reference_decode_utf8_text_span(
            model,
            dummy_mem,
            None,
            max_len=30,
            past_kvs_b={"self_banks": [], "cross_banks": []},
            open_tok_id=None,
        )
        assert got_loop == ref_loop
        assert got_loop == [bekern_full.TEXT_BOS_ID, ord("a"), ord("b"), bekern_full.TEXT_EOS_ID]
    finally:
        model._decode_tokens_impl = orig_impl  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 3. generate_mtp_spec bit-exact parity (B=1, B=2, use_mtp=True/False, gen_extra)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("use_grammar", [False, True])
@pytest.mark.parametrize("use_eos_progress_gate", [False, True])
def test_generate_mtp_spec_bit_exact_parity(
    batch_size: int,
    use_grammar: bool,
    use_eos_progress_gate: bool,
):
    model = _make_tiny_model(
        use_yoco_cla=True,
        bekern_full_mode=True,
        mtp_k=4,
        use_eos_progress_gate=use_eos_progress_gate,
        seed=77,
    )
    torch.manual_seed(99)
    imgs = torch.randn(batch_size, 3, 64, 64)

    seq_no_mtp, stats_no_mtp = E.generate_mtp_spec(
        model,
        imgs,
        max_len=24,
        use_grammar=use_grammar,
        use_mtp=False,
        return_stats=True,
    )
    seq_mtp, stats_mtp = E.generate_mtp_spec(
        model,
        imgs,
        max_len=24,
        use_grammar=use_grammar,
        use_mtp=True,
        return_stats=True,
    )

    assert seq_no_mtp.shape == seq_mtp.shape
    assert torch.equal(seq_no_mtp, seq_mtp), (
        f"MTP vs non-MTP mismatch (B={batch_size}, grammar={use_grammar}, "
        f"eos_gate={use_eos_progress_gate}):\nno_mtp={seq_no_mtp.tolist()}\nmtp={seq_mtp.tolist()}"
    )
    assert stats_no_mtp["tokens_generated"] == stats_mtp["tokens_generated"]
    assert stats_no_mtp["router_info"].get("text_spans") == stats_mtp["router_info"].get("text_spans")
    assert stats_mtp["mtp_k"] == 4
    assert stats_no_mtp["mtp_k"] == 1


# ---------------------------------------------------------------------------
# 4. StaticSelfKVCache bit-exact parity (music MTP + UTF-8 text spans + truncate)
# ---------------------------------------------------------------------------


def test_static_self_kv_cache_unit_in_place_grow_and_truncate():
    cache = v2.StaticSelfKVCache(
        batch_size=2, n_kv_heads=2, capacity=4, head_dim=8, device=torch.device("cpu"), dtype=torch.float32
    )
    orig_k_ptr = cache.k_buf.untyped_storage().data_ptr()
    orig_v_ptr = cache.v_buf.untyped_storage().data_ptr()

    k1 = torch.randn(2, 2, 2, 8)
    v1 = torch.randn(2, 2, 2, 8)
    kv_k, kv_v = cache.append(k1, v1)
    assert cache.seq_len == 2
    assert kv_k.untyped_storage().data_ptr() == orig_k_ptr
    assert kv_v.untyped_storage().data_ptr() == orig_v_ptr
    assert torch.equal(kv_k, k1)
    assert torch.equal(kv_v, v1)

    k2 = torch.randn(2, 2, 2, 8)
    v2_t = torch.randn(2, 2, 2, 8)
    kv_k, kv_v = cache.append(k2, v2_t)
    assert cache.seq_len == 4
    assert kv_k.untyped_storage().data_ptr() == orig_k_ptr
    assert torch.equal(kv_k, torch.cat([k1, k2], dim=2))
    assert torch.equal(kv_v, torch.cat([v1, v2_t], dim=2))

    # O(1) truncate: zero reallocation, exact prefix view
    cache.truncate(3)
    assert cache.seq_len == 3
    tk, tv = cache.view()
    assert tk.untyped_storage().data_ptr() == orig_k_ptr
    assert torch.equal(tk, torch.cat([k1, k2], dim=2)[:, :, :3, :])
    assert torch.equal(tv, torch.cat([v1, v2_t], dim=2)[:, :, :3, :])

    # Auto-grow beyond initial capacity=4 preserves active prefix bit-exactly
    k3 = torch.randn(2, 2, 3, 8)
    v3 = torch.randn(2, 2, 3, 8)
    kv_k, kv_v = cache.append(k3, v3)
    assert cache.seq_len == 6
    assert cache.capacity >= 6
    assert torch.equal(kv_k, torch.cat([k1, k2[:, :, :1, :], k3], dim=2))
    assert torch.equal(kv_v, torch.cat([v1, v2_t[:, :, :1, :], v3], dim=2))

    with pytest.raises(ValueError):
        cache.truncate(-1)
    with pytest.raises(ValueError):
        cache.truncate(7)


@pytest.mark.parametrize("use_yoco_cla", [True, False])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_static_kv_decode_step_truncate_and_text_span_bit_exact(
    use_yoco_cla: bool,
    batch_size: int,
):
    """Verify bit-exact logits, KV truncation, and _decode_utf8_text_span rewind."""
    model = _make_tiny_model(use_yoco_cla=use_yoco_cla, bekern_full_mode=True, seed=53)
    torch.manual_seed(61)
    imgs = torch.randn(batch_size, 3, 64, 64)
    bos_id = model.cfg.resolved_bos_id()
    open_id = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]

    with torch.no_grad():
        mem, _, router_info = model.encode_image(imgs, return_aux=False)
        coord_feat = router_info.get("coord_feat")

        dyn_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat)
        sta_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat, static_self_kv_capacity=64)

        # Record initial buffer pointers for static KV
        if use_yoco_cla:
            assert all(isinstance(sb, v2.StaticSelfKVCache) for sb in sta_kvs["self_banks"])
            k_ptrs = [sb.k_buf.untyped_storage().data_ptr() for sb in sta_kvs["self_banks"]]
        else:
            assert all(isinstance(e[0], v2.StaticSelfKVCache) for e in sta_kvs)
            k_ptrs = [e[0].k_buf.untyped_storage().data_ptr() for e in sta_kvs]

        # Step 0: BOS prefill (T=1)
        bos = torch.full((batch_size, 1), bos_id, dtype=torch.long)
        l0_d, m0_d, _, _, dyn_kvs = model._decode_tokens_impl(
            bos, memory=None, return_mtp=True, return_aux=False, past_kvs=dyn_kvs, use_cache=True, apply_tok_dropout=False
        )
        l0_s, m0_s, _, _, sta_kvs = model._decode_tokens_impl(
            bos, memory=None, return_mtp=True, return_aux=False, past_kvs=sta_kvs, use_cache=True, apply_tok_dropout=False
        )
        assert torch.equal(l0_d, l0_s)
        for md, ms in zip(m0_d, m0_s):
            assert torch.equal(md, ms)

        # Step 1: Multi-token MTP verify pass (T=4)
        toks1 = torch.randint(4, 50, (batch_size, 4), dtype=torch.long)
        l1_d, m1_d, _, _, dyn_kvs = model._decode_tokens_impl(
            toks1, memory=None, return_mtp=True, return_aux=False, past_kvs=dyn_kvs, use_cache=True, apply_tok_dropout=False
        )
        l1_s, m1_s, _, _, sta_kvs = model._decode_tokens_impl(
            toks1, memory=None, return_mtp=True, return_aux=False, past_kvs=sta_kvs, use_cache=True, apply_tok_dropout=False
        )
        assert torch.equal(l1_d, l1_s)
        for md, ms in zip(m1_d, m1_s):
            assert torch.equal(md, ms)
        assert E._past_kv_len(dyn_kvs) == 5
        assert E._past_kv_len(sta_kvs) == 5

        # Partial MTP rejection -> truncate KV from 5 down to 3 (O(1) in-place for static)
        dyn_kvs = E._truncate_past_kvs(dyn_kvs, 3)
        sta_kvs = E._truncate_past_kvs(sta_kvs, 3)
        assert E._past_kv_len(sta_kvs) == 3

        # Run _decode_utf8_text_span on each batch row and verify bit-exact parity + non-mutation
        for b_idx in range(batch_size):
            mem_b = model._slice_mem_batch(mem, b_idx)
            coord_b = coord_feat[b_idx : b_idx + 1] if coord_feat is not None else None
            span_d = model._decode_utf8_text_span(
                mem_b, coord_b, max_len=16,
                past_kvs_b=model._slice_past_kvs_batch(dyn_kvs, b_idx),
                open_tok_id=open_id,
            )
            span_s = model._decode_utf8_text_span(
                mem_b, coord_b, max_len=16,
                past_kvs_b=model._slice_past_kvs_batch(sta_kvs, b_idx),
                open_tok_id=open_id,
            )
            assert span_s == span_d
            # Static music seq_len MUST be restored to 3!
            assert E._past_kv_len(sta_kvs) == 3

        # Step 2: Resume music decode after truncation + text span -> still 100% bit-exact!
        toks2 = torch.randint(4, 50, (batch_size, 3), dtype=torch.long)
        l2_d, m2_d, _, _, dyn_kvs = model._decode_tokens_impl(
            toks2, memory=None, return_mtp=True, return_aux=False, past_kvs=dyn_kvs, use_cache=True, apply_tok_dropout=False
        )
        l2_s, m2_s, _, _, sta_kvs = model._decode_tokens_impl(
            toks2, memory=None, return_mtp=True, return_aux=False, past_kvs=sta_kvs, use_cache=True, apply_tok_dropout=False
        )
        assert torch.equal(l2_d, l2_s)
        for md, ms in zip(m2_d, m2_s):
            assert torch.equal(md, ms)
        assert E._past_kv_len(sta_kvs) == 6

        # Verify zero buffer reallocation across the entire lifecycle!
        if use_yoco_cla:
            assert [sb.k_buf.untyped_storage().data_ptr() for sb in sta_kvs["self_banks"]] == k_ptrs
        else:
            assert [e[0].k_buf.untyped_storage().data_ptr() for e in sta_kvs] == k_ptrs


@pytest.mark.parametrize("use_yoco_cla", [True, False])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("use_mtp", [False, True])
@pytest.mark.parametrize("force_text_span", [False, True])
def test_generate_mtp_spec_static_kv_bit_exact_parity(
    use_yoco_cla: bool,
    batch_size: int,
    use_mtp: bool,
    force_text_span: bool,
):
    """Compare generate_mtp_spec(..., use_static_kv=False) vs True: 100% bit-exact tokens & text spans."""
    model = _make_tiny_model(
        use_yoco_cla=use_yoco_cla,
        bekern_full_mode=True,
        mtp_k=4,
        seed=83,
    )
    if force_text_span:
        # Bias lm_head and lower text-mode gate threshold so a TEXT_SPAN_OPEN token is
        # guaranteed to fire during decoding, exercising _decode_utf8_text_span +
        # StaticSelfKVCache rewind inside generate_mtp_spec.
        open_id = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]
        model.cfg.mode_gate_conf_thresh = 0.0
        with torch.no_grad():
            if model.lm_head.bias is None:
                model.lm_head.bias = torch.nn.Parameter(
                    torch.zeros(model.lm_head.out_features, dtype=model.lm_head.weight.dtype)
                )
            model.lm_head.bias[open_id] = 25.0

    torch.manual_seed(101)
    imgs = torch.randn(batch_size, 3, 64, 64)

    seq_dyn, stats_dyn = E.generate_mtp_spec(
        model,
        imgs,
        max_len=20,
        use_grammar=False,
        use_mtp=use_mtp,
        use_static_kv=False,
        return_stats=True,
    )
    seq_sta, stats_sta = E.generate_mtp_spec(
        model,
        imgs,
        max_len=20,
        use_grammar=False,
        use_mtp=use_mtp,
        use_static_kv=True,
        return_stats=True,
    )

    assert seq_dyn.shape == seq_sta.shape
    assert torch.equal(seq_dyn, seq_sta), (
        f"Static vs dynamic KV mismatch (yoco={use_yoco_cla}, B={batch_size}, "
        f"mtp={use_mtp}, text={force_text_span}):\ndyn={seq_dyn.tolist()}\nsta={seq_sta.tolist()}"
    )
    assert stats_dyn["tokens_generated"] == stats_sta["tokens_generated"]
    assert stats_dyn["draft_proposed"] == stats_sta["draft_proposed"]
    assert stats_dyn["draft_accepted"] == stats_sta["draft_accepted"]
    assert stats_dyn["verify_passes"] == stats_sta["verify_passes"]
    spans_dyn = stats_dyn["router_info"].get("text_spans")
    spans_sta = stats_sta["router_info"].get("text_spans")
    assert spans_dyn == spans_sta
    if force_text_span:
        if batch_size == 1:
            assert isinstance(spans_sta, list) and len(spans_sta) >= 1
        else:
            assert isinstance(spans_sta, list) and all(len(s) >= 1 for s in spans_sta)


# ---------------------------------------------------------------------------
# 5. A1 #1, #2, #6 regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_band_bias", [False, True])
def test_enc_valid_mask_blocks_padded_tokens_in_decoder_cross_attn(use_band_bias: bool):
    """A1 #1 regression: padded encoder tokens with enc_valid_mask=False have zero effect on logits."""
    torch.manual_seed(42)
    kw: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        mtp_k=2,
        aniso_patch_merger=True,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=False,
        soft_band_cross_attn=use_band_bias,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
        bekern_full=False,
        vocab_size=265,
    )
    model = v2.UniOMRv2Net(v2.UniOMRv2Config(**kw)).eval()
    B, Lk, D, T = 2, 12, 64, 5
    mem_a = torch.randn(B, Lk, D)
    mem_b = mem_a.clone()
    # Corrupt padded tail of sample 0 with huge values
    mem_b[0, 6:, :] = 1e5
    enc_valid_mask = torch.ones((B, Lk), dtype=torch.bool)
    enc_valid_mask[0, 6:] = False
    tgt_ids = torch.randint(1, 50, (B, T), dtype=torch.long)
    out_extra: dict[str, Any] = {
        "enc_valid_mask": enc_valid_mask,
        "mem_y_norm": torch.linspace(0.0, 1.0, Lk).unsqueeze(0).expand(B, Lk),
    }
    with torch.no_grad():
        logits_a, _, _, _, _ = model._decode_tokens_impl(
            tgt_ids, mem_a, return_mtp=False, return_aux=False, apply_tok_dropout=False, out_extra=out_extra
        )
        logits_b, _, _, _, _ = model._decode_tokens_impl(
            tgt_ids, mem_b, return_mtp=False, return_aux=False, apply_tok_dropout=False, out_extra=out_extra
        )
    assert torch.allclose(logits_a[0], logits_b[0], atol=1e-4), (
        f"Padded encoder tokens leaked into decoder logits (use_band_bias={use_band_bias}): "
        f"max_diff={(logits_a[0] - logits_b[0]).abs().max().item()}"
    )
    assert torch.allclose(logits_a[1], logits_b[1], atol=1e-6)


def test_scale_id_and_y_range_forwarded_and_ckpt_autodetected(tmp_path: Path):
    """A1 #2 regression: load_uni_checkpoint auto-detects use_scale_id_emb & decode forwards scale_id/y_range_norm."""
    torch.manual_seed(17)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        mtp_k=2,
        aniso_patch_merger=True,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_scale_id_emb=True,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
        bekern_full=False,
        vocab_size=265,
    )
    model = v2.UniOMRv2Net(cfg).eval()
    with torch.no_grad():
        assert model.encoder.scale_id_emb is not None
        model.encoder.scale_id_emb.weight[1].fill_(0.5)

    # Save checkpoint with use_scale_id_emb omitted from config dict to test auto-detection
    ckpt_path = tmp_path / "scale_id_ckpt.pt"
    cfg_dict = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "use_scale_id_emb"}
    torch.save({"arch": "uni_omr_v2", "config": cfg_dict, "model": model.state_dict()}, ckpt_path)
    loaded_model, loaded_cfg, _ = E.load_uni_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded_cfg.use_scale_id_emb is True
    assert loaded_model.encoder.scale_id_emb is not None

    # Verify generate_mtp_spec forwards scale_id=1 and y_range_norm into encode_image
    seen_calls: list[tuple[Any, Any]] = []
    orig_encode = loaded_model.encode_image

    def _spy_encode(images: torch.Tensor, **kwargs: Any):
        seen_calls.append((kwargs.get("scale_id"), kwargs.get("y_range_norm")))
        return orig_encode(images, **kwargs)

    loaded_model.encode_image = _spy_encode  # type: ignore[method-assign]
    imgs = torch.randn(1, 3, 64, 64)
    _, st = E.generate_mtp_spec(
        loaded_model,
        imgs,
        max_len=4,
        use_grammar=False,
        use_mtp=False,
        return_stats=True,
        scale_id=1,
        y_range_norm=[0.25, 0.75],
    )
    assert len(seen_calls) == 1
    sid_arg, yr_arg = seen_calls[0]
    assert isinstance(sid_arg, torch.Tensor) and int(sid_arg.item()) == 1
    assert isinstance(yr_arg, torch.Tensor) and torch.allclose(yr_arg, torch.tensor([0.25, 0.75]))
    assert "scale_id" in st["router_info"] and int(st["router_info"]["scale_id"].item()) == 1


def test_compute_loss_skips_mtp_ce_when_weight_zero():
    """A1 #6 regression: compute_loss skips MTP CE entirely when mtp_loss_weight == 0.0."""
    model = _make_tiny_model(use_yoco_cla=True, bekern_full_mode=False, mtp_k=2, seed=99)
    B, T, V = 1, 6, int(model.cfg.vocab_size)
    logits = torch.randn(B, T, V)
    # Inject NaNs into mtp_logits_stacked: if MTP CE ran, mtp_loss would become NaN.
    nan_mtp = torch.full((2, B, T, V), float("nan"))
    out = {
        "logits": logits,
        "mtp_logits": list(nan_mtp.unbind(0)),
        "mtp_logits_stacked": nan_mtp,
        "router_info": {},
    }
    targets = torch.randint(1, 40, (B, T), dtype=torch.long)
    losses = model.compute_loss(out, targets, mtp_loss_weight=0.0, saliency_loss_weight=0.0)
    assert torch.isfinite(losses["loss"])
    assert float(losses["mtp_loss"].item()) == 0.0


def test_learnable_task_weights_tight_clamp_and_l2_prior():
    """LearnableTaskWeights clamps s_i to [-0.5, 1.5] and adds 1e-3 * s_i**2 prior."""
    import math
    import uni_omr_v2

    ltw = uni_omr_v2.LearnableTaskWeights()
    assert ltw.log_var_min == pytest.approx(-0.5)
    assert ltw.log_var_max == pytest.approx(1.5)
    assert ltw.prior_weight == pytest.approx(1e-3)

    # Step-0 parity: s_i == 0 -> exact bw * loss
    base_loss = torch.tensor(2.0)
    assert float(ltw.weight_loss("mtp", base_loss, base_weight=0.25).item()) == pytest.approx(0.5)

    # Extreme values clamp tightly to [-0.5, 1.5]
    with torch.no_grad():
        ltw.task_log_vars[ltw._name_to_idx["mtp"]] = -10.0
        ltw.task_log_vars[ltw._name_to_idx["sys_y"]] = 10.0
    assert ltw.weight_for("mtp") == pytest.approx(math.exp(0.5), rel=1e-5)
    assert ltw.weight_for("sys_y") == pytest.approx(math.exp(-1.5), rel=1e-5)
    # Fixed unit tasks stay 1.0
    assert ltw.weight_for("text_aux") == pytest.approx(1.0)
    assert ltw.weight_for("mode_gate") == pytest.approx(1.0)

    # L2 prior 1e-3 * s_i^2 is included
    s_hi = 1.5
    bw = 0.2
    expected = math.exp(-s_hi) * (bw * 2.0) + 0.5 * bw * s_hi + 1e-3 * (s_hi ** 2)
    actual = float(ltw.weight_loss("sys_y", base_loss, base_weight=bw).item())
    assert actual == pytest.approx(expected, rel=1e-5)


def test_learnable_router_blend_gradients_and_parity():
    """InkTokenRouterV2 learnable_router_blend=True is opt-in, init-exact, and flows gradients."""
    import uni_omr_v2

    torch.manual_seed(17)
    r_fixed = uni_omr_v2.InkTokenRouterV2(
        d_model=32, vrfm_band_alpha=0.30, ink_max_weight=0.60, learnable_router_blend=False
    )
    r_learn = uni_omr_v2.InkTokenRouterV2(
        d_model=32, vrfm_band_alpha=0.30, ink_max_weight=0.60, learnable_router_blend=True
    )
    assert "vrfm_band_alpha_logit" not in r_fixed.state_dict()
    assert "ink_max_weight_logit" not in r_fixed.state_dict()
    assert "vrfm_band_alpha_logit" in r_learn.state_dict()
    assert "ink_max_weight_logit" in r_learn.state_dict()

    # Copy shared weights from r_fixed into r_learn
    missing, unexpected = r_learn.load_state_dict(r_fixed.state_dict(), strict=False)
    assert set(missing) == {"vrfm_band_alpha_logit", "ink_max_weight_logit"}
    assert unexpected == []
    assert r_learn.effective_vrfm_band_alpha() == pytest.approx(0.30, abs=1e-5)
    assert r_learn.effective_ink_max_weight() == pytest.approx(0.60, abs=1e-5)

    feat = torch.randn(1, 32, 4, 4)
    img = torch.rand(1, 3, 64, 64)
    r_fixed.eval()
    r_learn.eval()
    with torch.no_grad():
        tok_f, _, info_f = r_fixed(feat, images=img)
        tok_l, _, info_l = r_learn(feat, images=img)
    assert torch.allclose(tok_f, tok_l, atol=1e-5)
    assert torch.allclose(info_f["saliency_logits"], info_l["saliency_logits"], atol=1e-5)

    # Training backward flows non-zero finite gradients to both blend parameters
    r_learn.train()
    tok_tr, _, info_tr = r_learn(feat, images=img)
    loss = tok_tr.pow(2).mean() + info_tr["saliency_logits"].pow(2).mean()
    loss.backward()
    assert r_learn.vrfm_band_alpha_logit is not None and r_learn.vrfm_band_alpha_logit.grad is not None
    assert r_learn.ink_max_weight_logit is not None and r_learn.ink_max_weight_logit.grad is not None
    assert torch.isfinite(r_learn.vrfm_band_alpha_logit.grad)
    assert torch.isfinite(r_learn.ink_max_weight_logit.grad)
    assert float(r_learn.vrfm_band_alpha_logit.grad.abs().item()) > 0.0
    assert float(r_learn.ink_max_weight_logit.grad.abs().item()) > 0.0


def test_part_name_drop_prob_masks_only_part_name_payload():
    """part_name_drop_prob masks only <part_name> ... </text_span> payload tokens during training."""
    import bekern_full

    model = _make_tiny_model(use_yoco_cla=False, bekern_full_mode=True, mtp_k=1, seed=23)
    model.cfg.tok_dropout = 0.0
    model.cfg.part_name_drop_prob = 1.0
    model.train()

    pad_id = model.cfg.resolved_pad_id()
    bos_id = model.cfg.resolved_bos_id()
    pn_id = bekern_full.FULL_TOKEN_TO_ID["<part_name>"]
    tempo_id = bekern_full.FULL_TOKEN_TO_ID["<tempo>"]
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
    clef_id = bekern_full.FULL_TOKEN_TO_ID["clef-G-2"]
    b_c = 100
    b_l = 101
    b_a = 102

    seq = torch.tensor([[bos_id, pn_id, b_c, b_l, close_id, clef_id, tempo_id, b_a, close_id]], dtype=torch.long)

    captured: list[torch.Tensor] = []
    orig_emb = model.tok_emb.forward

    def _spy_emb(ids: torch.Tensor) -> torch.Tensor:
        captured.append(ids.detach().clone())
        return orig_emb(ids)

    model.tok_emb.forward = _spy_emb  # type: ignore[method-assign]
    mem = torch.randn(1, 8, model.cfg.d_model)
    cf = torch.randn(1, 8, int(model.cfg.coord_mlp_hidden)) if getattr(model.cfg, "use_coordkey_ca", False) else None
    with torch.no_grad():
        model.decode_tokens(seq, mem, apply_tok_dropout=True, coord_feat=cf)
    assert len(captured) == 1
    seen = captured[0][0].tolist()
    assert seen == [bos_id, pn_id, pad_id, pad_id, close_id, clef_id, tempo_id, b_a, close_id]

    # Eval mode must not mask
    captured.clear()
    model.eval()
    with torch.no_grad():
        model.decode_tokens(seq, mem, apply_tok_dropout=True, coord_feat=cf)
    assert captured[0][0].tolist() == seq[0].tolist()


