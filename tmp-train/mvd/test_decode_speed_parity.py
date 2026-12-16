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
        if not disable_utf8_mask:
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
