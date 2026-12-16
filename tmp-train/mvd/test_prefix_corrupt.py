"""CPU-only unit tests for `prefix_corrupt.py` and Visual-Only `<transpose>` canon."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
import bekern_full as bf  # noqa: E402
import prefix_corrupt as pc  # noqa: E402


def _toks_to_ids(toks: List[str]) -> List[int]:
    return [bf.FULL_TOKEN_TO_ID[t] for t in toks]


def _make_multi_system_page(with_l3: bool = False) -> List[int]:
    """Build a realistic multi-system `<schema:full>` token-ID sequence."""
    bar_m1 = [
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4",
        "voice-2", "half", "G", "3", "half", "A", "3",
        "bar",
    ]
    bar_m2 = [
        "voice-1", "eighth", "G", "4", "eighth", "A", "4", "quarter", "B", "4", "half", "C", "5",
        "bar",
    ]
    bar_m3 = [
        "quarter", "D", "5", "quarter", "C", "5", "quarter", "B", "4", "quarter", "A", "4",
        "bar",
    ]
    sys1 = (
        ["<part>", "<staff-def>", "lines-5", "clef-G-2", "key+1", "time-4-4"]
        + bar_m1
        + bar_m2
        + bar_m3
    )
    if with_l3:
        sys1 += ["<dir>", "</text_span>", "<sys_lyr>", "v=1", "@0", "@1", "</text_span>"]
    sys2 = (
        ["clef-G-2", "key+1", "time-4-4"]
        + bar_m2
        + bar_m1
        + bar_m3
    )
    if with_l3:
        sys2 += ["<harm>", "@0", "</text_span>", "<tempo>", "</text_span>"]
    sys3 = ["clef-G-2", "key+1", "time-4-4"] + bar_m1 + bar_m3
    seq = ["<bos>", "<schema:full>"] + sys1 + ["<sys>"] + sys2 + ["<sys>"] + sys3 + ["<eos>"]
    return _toks_to_ids(seq)


def _l3_span_positions(toks: List[int]) -> List[Tuple[int, int, int]]:
    """Return list of `(open_idx, close_idx, open_tok_id)` for all Layer-3 spans."""
    spans: List[Tuple[int, int, int]] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i] in bf.TEXT_SPAN_OPEN_TOKEN_IDS:
            start = i
            open_id = toks[i]
            i += 1
            while i < n and toks[i] != bf.TEXT_SPAN_CLOSE_TOKEN_ID:
                i += 1
            end = i if i < n else n - 1
            spans.append((start, end, open_id))
            i = end + 1
        else:
            i += 1
    return spans


def _assert_common_invariants(
    orig: List[int],
    new_toks: List[int],
    mask: List[bool],
    max_seq_len: int,
) -> None:
    assert len(new_toks) == len(mask)
    assert len(new_toks) <= max_seq_len
    # <bos>, <schema:full>, <eos> strictly preserved
    assert new_toks[0] == bf.BOS_ID
    assert new_toks[1] == bf.FULL_TOKEN_TO_ID["<schema:full>"]
    assert new_toks[-1] == bf.EOS_ID

    # Mask must be monotonic False* followed by True+
    assert any(mask), "Clean GT recovery suffix must be non-empty"
    first_true = mask.index(True)
    assert all(not m for m in mask[:first_true])
    assert all(m for m in mask[first_true:])

    # Clean GT recovery suffix must be bit-identical to the exact suffix of `orig`
    suffix = new_toks[first_true:]
    assert suffix == orig[-len(suffix) :]


# ---------------------------------------------------------------------------
# 1. Individual tests for all 5 corruption operators
# ---------------------------------------------------------------------------


def test_op1_barline_drift_delete_and_insert() -> None:
    orig = _make_multi_system_page(with_l3=False)
    bar_id = bf.FULL_TOKEN_TO_ID["bar"]
    saw_del = False
    saw_ins = False
    for seed in range(40):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig) + 64, force_op=1
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig) + 64)
        assert not mask[0]
        if len(new_toks) < len(orig):
            saw_del = True
            assert new_toks.count(bar_id) < orig.count(bar_id)
        elif len(new_toks) > len(orig):
            saw_ins = True
            assert new_toks.count(bar_id) == orig.count(bar_id) + 1
    assert saw_del and saw_ins


def test_op2_repeated_bar_stutter_loop() -> None:
    orig = _make_multi_system_page(with_l3=False)
    for seed in range(20):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig) + 64, force_op=2
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig) + 64)
        delta = len(new_toks) - len(orig)
        assert 8 <= delta <= 48
        assert not mask[0]


def test_op3_dropped_staff_or_truncated_prev_system() -> None:
    orig = _make_multi_system_page(with_l3=False)
    for seed in range(30):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig) + 64, force_op=3
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig) + 64)
        assert len(new_toks) < len(orig)
        assert not mask[0]


def test_op4_corrupted_musical_state() -> None:
    orig = _make_multi_system_page(with_l3=False)
    vi = pc.build_default_vocab_info()
    state_ids = set(vi["clef_ids"]) | set(vi["key_ids"]) | set(vi["time_ids"])
    for seed in range(20):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig), force_op=4
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig))
        assert len(new_toks) == len(orig)
        diffs = [i for i in range(len(orig)) if orig[i] != new_toks[i]]
        assert len(diffs) == 1
        d = diffs[0]
        assert not mask[d]
        assert orig[d] in state_ids and new_toks[d] in state_ids


def test_op5_local_garbage_burst() -> None:
    orig = _make_multi_system_page(with_l3=False)
    vi = pc.build_default_vocab_info()
    body_set = set(vi["music_body_ids"])
    for seed in range(20):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig), force_op=5
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig))
        assert len(new_toks) == len(orig)
        diffs = [i for i in range(len(orig)) if orig[i] != new_toks[i]]
        assert 6 <= len(diffs) <= 20
        for d in diffs:
            assert not mask[d]
            assert new_toks[d] in body_set


# ---------------------------------------------------------------------------
# 2. Layer-3 span preservation, has_l3_spans=True, max_seq_len, and RNG types
# ---------------------------------------------------------------------------


def test_has_l3_spans_preserves_exact_l3_indices() -> None:
    orig = _make_multi_system_page(with_l3=True)
    orig_l3 = _l3_span_positions(orig)
    assert len(orig_l3) >= 4

    for seed in range(40):
        rng = np.random.default_rng(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig) + 32, has_l3_spans=True
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig) + 32)
        assert len(new_toks) == len(orig)
        # Every single L3 span stays at its exact original indices and exact tokens!
        assert _l3_span_positions(new_toks) == orig_l3
        for s, e, _ in orig_l3:
            assert new_toks[s : e + 1] == orig[s : e + 1]

    # Disallowed force_op when has_l3_spans=True
    for bad_op in (1, 2, 3):
        with pytest.raises(ValueError):
            pc.corrupt_bekern_prefix(
                orig, rng=random.Random(0), max_seq_len=len(orig) + 32, has_l3_spans=True, force_op=bad_op
            )


def test_never_cuts_inside_l3_spans_even_when_has_l3_spans_false() -> None:
    orig = _make_multi_system_page(with_l3=True)
    orig_l3_slices = [orig[s : e + 1] for s, e, _ in _l3_span_positions(orig)]

    for seed in range(60):
        rng = random.Random(seed)
        new_toks, mask = pc.corrupt_bekern_prefix(
            orig, rng=rng, max_seq_len=len(orig) + 64, has_l3_spans=False
        )
        _assert_common_invariants(orig, new_toks, mask, len(orig) + 64)
        new_l3_slices = [new_toks[s : e + 1] for s, e, _ in _l3_span_positions(new_toks)]
        # Every L3 span remains completely intact and uncut
        assert new_l3_slices == orig_l3_slices


def test_max_seq_len_cap_and_numpy_rng_compat() -> None:
    orig = _make_multi_system_page(with_l3=False)

    # Tight cap equal to len(orig): length-increasing ops must never exceed max_seq_len
    for seed in range(30):
        for rng in (random.Random(seed), np.random.default_rng(seed), np.random.RandomState(seed)):
            new_toks, mask = pc.corrupt_bekern_prefix(orig, rng=rng, max_seq_len=len(orig))
            _assert_common_invariants(orig, new_toks, mask, len(orig))

    # Tighter cap than len(orig): truncates cleanly while keeping <bos>, <schema:full>, <eos>
    tight = len(orig) - 20
    new_toks, mask = pc.corrupt_bekern_prefix(orig, rng=random.Random(7), max_seq_len=tight)
    assert len(new_toks) <= tight
    assert len(new_toks) == len(mask)
    assert new_toks[0] == bf.BOS_ID
    assert new_toks[1] == bf.FULL_TOKEN_TO_ID["<schema:full>"]
    assert new_toks[-1] == bf.EOS_ID


# ---------------------------------------------------------------------------
# 3. Visual-Only <transpose> Evidence Contract (bekern_canon)
# ---------------------------------------------------------------------------


def test_strip_unobservable_transpose_strips_ambiguous_and_concert_pitch() -> None:
    for part_name_toks in (
        ["Clarinet"],
        ["Basso", "Continuo"],
        ["Piano"],
        ["Violin", "I"],
    ):
        seq = (
            ["<schema:full>", "<part>", "<part_name>"]
            + part_name_toks
            + [
                "</text_span>",
                "<staff-def>",
                "lines-5",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "<transpose>",
                "-1",
                "-2",
                "quarter",
                "C",
                "4",
                "bar",
            ]
        )
        out = bekern_canon.strip_unobservable_transpose_tokens(seq)
        assert "<transpose>" not in out, f"Should strip <transpose> for {part_name_toks}"
        assert "-1" not in out and "-2" not in out
        assert out[-4:] == ["quarter", "C", "4", "bar"]
        # Idempotence
        assert bekern_canon.strip_unobservable_transpose_tokens(out) == out


def test_strip_unobservable_transpose_preserves_explicit_transposing_part_names() -> None:
    explicit_names = [
        ["Clarinet", "in", "Bb"],
        ["Clarinet", "in", "B-flat"],
        ["Clarinet", "in", "A"],
        ["Trumpet", "in", "Bb"],
        ["Trumpet", "in", "C"],
        ["Horn", "in", "F"],
        ["Horn"],
        ["Piccolo"],
        ["Contrabass"],
        ["Double", "Bass"],
        ["Alto", "Sax"],
        ["Tenor", "Sax"],
        ["Baritone", "Sax"],
        ["English", "Horn"],
        ["Cor", "Anglais"],
        ["Saxophone", "in", "Eb"],
        ["Trumpet", "in", "D"],
        ["Alto", "Flute", "in", "G"],
    ]
    for part_name_toks in explicit_names:
        seq = (
            ["<schema:full>", "<part>", "<part_name>"]
            + part_name_toks
            + [
                "</text_span>",
                "clef-G-2",
                "key+2",
                "time-4-4",
                "<transpose>",
                "-1",
                "-2",
                "quarter",
                "D",
                "4",
                "bar",
            ]
        )
        out = bekern_canon.strip_unobservable_transpose_tokens(seq)
        assert out == seq, f"Should preserve <transpose> for {part_name_toks}"


def test_strip_unobservable_transpose_preserves_when_sibling_staves_differ_in_key() -> None:
    # Ambiguous "Clarinet" + "Piano", but Clarinet shows key+2 while Piano shows key+0 -> visible transposition!
    seq = [
        "<schema:full>",
        "<part>",
        "<part_name>", "Clarinet", "</text_span>",
        "clef-G-2", "key+2", "time-4-4", "<transpose>", "-1", "-2",
        "<part>",
        "<part_name>", "Piano", "</text_span>",
        "clef-G-2", "key+0", "time-4-4",
        "clef-F-4", "key+0", "time-4-4",
        "quarter", "D", "4", "<staff>", "quarter", "C", "4", "<staff>", "quarter", "C", "3", "bar",
    ]
    out = bekern_canon.strip_unobservable_transpose_tokens(seq)
    assert out == seq


def test_strip_unobservable_transpose_per_part_selectivity_with_same_keys() -> None:
    # Sibling staves share key+0 -> Clarinet in Bb keeps <transpose>, Piano drops spurious <transpose> 0 0
    seq = [
        "<schema:full>",
        "<part>",
        "<part_name>", "Clarinet", "in", "Bb", "</text_span>",
        "clef-G-2", "key+0", "time-4-4", "<transpose>", "-1", "-2",
        "<part>",
        "<part_name>", "Piano", "</text_span>",
        "clef-G-2", "key+0", "time-4-4", "<transpose>", "0", "0",
        "quarter", "C", "4", "<staff>", "quarter", "C", "4", "bar",
    ]
    out = bekern_canon.strip_unobservable_transpose_tokens(seq)
    assert out.count("<transpose>") == 1
    tr_idx = out.index("<transpose>")
    assert out[tr_idx : tr_idx + 3] == ["<transpose>", "-1", "-2"]
    # Piano's <transpose> 0 0 was stripped
    piano_idx = out.index("Piano")
    assert "<transpose>" not in out[piano_idx:]
