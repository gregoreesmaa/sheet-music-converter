"""Unit & integration tests for Arch-V3-4 (text_decode_guards + UniOMRv2Net._decode_utf8_text_span)."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List

import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import text_decode_guards  # noqa: E402
from text_decode_guards import (  # noqa: E402
    DEFAULT_TEXT_BOS_ID,
    DEFAULT_TEXT_EOS_ID,
    DEFAULT_TEXT_PAD_ID,
    DEFAULT_TEXT_VOCAB_SIZE,
    detect_and_trim_text_loop,
    should_break_text_loop,
    strip_incomplete_utf8_tail,
    sys_lyr_structural_next_byte_mask,
    utf8_valid_next_byte_mask,
)
import eval_uni_suite31  # noqa: E402
import uni_omr_v2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. UTF-8 Automaton Mask Tests
# ---------------------------------------------------------------------------


def test_utf8_boundary_mask_rules() -> None:
    mask = utf8_valid_next_byte_mask([], vocab_size=DEFAULT_TEXT_VOCAB_SIZE, eos_id=DEFAULT_TEXT_EOS_ID)
    assert len(mask) == DEFAULT_TEXT_VOCAB_SIZE
    # ASCII 0x00..0x7F allowed
    assert all(mask[b] for b in range(0x00, 0x80))
    # Stray continuation bytes 0x80..0xBF and overlong leads 0xC0..0xC1 forbidden
    assert not any(mask[b] for b in range(0x80, 0xC2))
    # Valid multi-byte lead bytes 0xC2..0xF4 allowed
    assert all(mask[b] for b in range(0xC2, 0xF5))
    # Invalid leads 0xF5..0xFF forbidden
    assert not any(mask[b] for b in range(0xF5, 0x100))
    # BOS and PAD forbidden; EOS allowed at boundary
    assert mask[DEFAULT_TEXT_BOS_ID] is False
    assert mask[DEFAULT_TEXT_EOS_ID] is True
    assert mask[DEFAULT_TEXT_PAD_ID] is False


@pytest.mark.parametrize(
    "lang,sample",
    [
        ("estonian", "Õhtune äike öösel üle jõe — õäöü ÕÄÖÜ"),
        ("german", "Über allen Gipfeln ist Ruh, süße Träume — ßüöä"),
        ("french", "Déjà l'été s'achève, où êtes-vous, garçon? — éèêç"),
        ("nordic", "Våren kommer över fjorden — åøæ ÅØÆ"),
        ("polish", "Zażółć gęślą jaźń — ąćęłńóśźż"),
        ("cyrillic", "Я помню чудное мгновенье, передо мной явилась ты"),
        ("3byte_and_4byte", "Allegro € 音楽 𝄞"),
    ],
)
def test_utf8_automaton_permits_multilingual_strings_and_forbids_eos_mid_char(
    lang: str, sample: str
) -> None:
    raw = list(sample.encode("utf-8"))
    emitted: List[int] = [DEFAULT_TEXT_BOS_ID]
    saw_multibyte = False
    for b in raw:
        mask = utf8_valid_next_byte_mask(emitted)
        assert mask[b] is True, f"[{lang}] valid UTF-8 byte 0x{b:02X} rejected after {emitted[-4:]}"
        emitted.append(b)
        # Check whether we are currently mid-character by testing if prefix decodes strictly
        try:
            bytes(emitted[1:]).decode("utf-8", errors="strict")
            at_boundary = True
        except UnicodeDecodeError:
            at_boundary = False
        next_mask = utf8_valid_next_byte_mask(emitted)
        if not at_boundary:
            saw_multibyte = True
            # Mid-character: EOS, ASCII, BOS, PAD, and non-continuation bytes MUST be forbidden
            assert next_mask[DEFAULT_TEXT_EOS_ID] is False
            assert next_mask[DEFAULT_TEXT_BOS_ID] is False
            assert next_mask[DEFAULT_TEXT_PAD_ID] is False
            assert not any(next_mask[x] for x in range(0x00, 0x80))
            assert not any(next_mask[x] for x in range(0xC0, 0x100))
            assert any(next_mask[x] for x in range(0x80, 0xC0))
        else:
            assert next_mask[DEFAULT_TEXT_EOS_ID] is True
    assert saw_multibyte, f"[{lang}] expected at least one multi-byte character"
    # Final decode is exact with zero U+FFFD
    decoded = bekern_full.decode_text_span_utf8(emitted + [DEFAULT_TEXT_EOS_ID])
    assert "\ufffd" not in decoded
    assert decoded == sample


def test_utf8_rfc3629_special_continuation_bounds() -> None:
    # 0xE0 -> only 0xA0..0xBF allowed (blocks overlong 3-byte)
    m_e0 = utf8_valid_next_byte_mask([0xE0])
    assert not any(m_e0[b] for b in range(0x80, 0xA0))
    assert all(m_e0[b] for b in range(0xA0, 0xC0))
    assert m_e0[DEFAULT_TEXT_EOS_ID] is False

    # 0xED -> only 0x80..0x9F allowed (blocks UTF-16 surrogates)
    m_ed = utf8_valid_next_byte_mask([0xED])
    assert all(m_ed[b] for b in range(0x80, 0xA0))
    assert not any(m_ed[b] for b in range(0xA0, 0xC0))
    assert m_ed[DEFAULT_TEXT_EOS_ID] is False

    # 0xF0 -> only 0x90..0xBF allowed (blocks overlong 4-byte)
    m_f0 = utf8_valid_next_byte_mask([0xF0])
    assert not any(m_f0[b] for b in range(0x80, 0x90))
    assert all(m_f0[b] for b in range(0x90, 0xC0))

    # 0xF4 -> only 0x80..0x8F allowed (blocks > U+10FFFF)
    m_f4 = utf8_valid_next_byte_mask([0xF4])
    assert all(m_f4[b] for b in range(0x80, 0x90))
    assert not any(m_f4[b] for b in range(0x90, 0xC0))


def test_utf8_mask_random_decoding_never_produces_ufffd() -> None:
    rng = random.Random(42)
    for _ in range(50):
        emitted: List[int] = [DEFAULT_TEXT_BOS_ID]
        for _step in range(40):
            mask = utf8_valid_next_byte_mask(emitted)
            allowed = [i for i, ok in enumerate(mask) if ok]
            assert allowed, "mask must never be empty"
            nxt = rng.choice(allowed)
            emitted.append(nxt)
            if nxt == DEFAULT_TEXT_EOS_ID:
                break
        if emitted[-1] != DEFAULT_TEXT_EOS_ID:
            emitted = [DEFAULT_TEXT_BOS_ID] + strip_incomplete_utf8_tail(emitted[1:]) + [DEFAULT_TEXT_EOS_ID]
        raw = bytes(b for b in emitted if 0 <= b < 256)
        # Must decode strictly without error or U+FFFD
        decoded = raw.decode("utf-8", errors="strict")
        assert "\ufffd" not in decoded


def test_strip_incomplete_utf8_tail() -> None:
    # Truncated Estonian 'õ' (0xC3 0xB5) after 'a'
    assert strip_incomplete_utf8_tail([0x61, 0xC3]) == [0x61]
    # Truncated 3-byte '€' (0xE2 0x82 0xAC)
    assert strip_incomplete_utf8_tail([0x61, 0xE2, 0x82]) == [0x61]
    # Complete 'õ' stays intact
    assert strip_incomplete_utf8_tail([0x61, 0xC3, 0xB5]) == [0x61, 0xC3, 0xB5]


# ---------------------------------------------------------------------------
# 2. Hard Anti-Loop Guard Tests
# ---------------------------------------------------------------------------


def test_byte_period_loops_1_to_8() -> None:
    # 1-byte period x6
    assert should_break_text_loop(list(b"aaaaaa")) is True
    broke, trimmed = detect_and_trim_text_loop(list(b"hi aaaaaa"))
    assert broke is True
    assert bytes(trimmed) == b"hi a"

    # 2-byte period x6
    assert should_break_text_loop(list(b" @ @ @ @ @ @")) is True
    broke2, trimmed2 = detect_and_trim_text_loop(list(b" @ @ @ @ @ @"))
    assert broke2 is True
    assert bytes(trimmed2) == b" @"

    # 4-byte period x4
    assert should_break_text_loop(list(b"la- la- la- la- ")) is True
    broke4, trimmed4 = detect_and_trim_text_loop(list(b"la- la- la- la- "))
    assert broke4 is True
    assert bytes(trimmed4) == b"la- "


@pytest.mark.parametrize(
    "phrase",
    [
        "in the beams",  # 3-word loop
        "in the beams of",  # 4-word loop
        "in the beams of light",  # 5-word loop
        "shine in the beams of light",  # 6-word loop
        "softly shine in the beams of morning light",  # 8-word loop
    ],
)
def test_word_ngram_lyric_loops_3_to_8_words(phrase: str) -> None:
    looped = f"O {phrase} {phrase} {phrase}"
    raw = list(looped.encode("utf-8"))
    assert should_break_text_loop(raw) is True
    broke, trimmed = detect_and_trim_text_loop(raw)
    assert broke is True
    assert bytes(trimmed).decode("utf-8") == f"O {phrase}"


def test_repeated_onset_chord_and_lyric_spam() -> None:
    # Exact duplicate @10 Bb @10 Bb
    spam1 = list(b"@0 C @4 F @10 Bb @10 Bb")
    assert should_break_text_loop(spam1) is True
    broke1, trimmed1 = detect_and_trim_text_loop(spam1)
    assert broke1 is True
    assert bytes(trimmed1).decode("utf-8") == "@0 C @4 F @10 Bb"

    # Bare @10 Bb @10 Bb at start
    spam2 = list(b"@10 Bb @10 Bb")
    assert should_break_text_loop(spam2) is True
    broke2, trimmed2 = detect_and_trim_text_loop(spam2)
    assert broke2 is True
    assert bytes(trimmed2).decode("utf-8") == "@10 Bb"

    # 2-onset cyclic spam: @10 Bb @12 C @10 Bb @12 C
    spam3 = list(b"@0 G @10 Bb @12 C @10 Bb @12 C")
    assert should_break_text_loop(spam3) is True
    broke3, trimmed3 = detect_and_trim_text_loop(spam3)
    assert broke3 is True
    assert bytes(trimmed3).decode("utf-8") == "@0 G @10 Bb @12 C"

    # 3x consecutive same @onset with varying payload
    spam4 = list(b"@10 Bb @10 C @10 D")
    assert should_break_text_loop(spam4) is True


@pytest.mark.parametrize(
    "clean_text",
    [
        "Õhtune äike öösel üle jõe",
        "Über allen Gipfeln ist Ruh, süße Träume",
        "Déjà l'été s'achève, où êtes-vous, garçon?",
        "Я помню чудное мгновенье, передо мной явилась ты",
        "Silent night, holy night, all is calm, all is bright",
        "Kyrie eleison Kyrie eleison",
        "Glory to God, glory to God",
        "@0 C @4 Am @8 F @12 G @16 C",
        "@0 C @4 C @8 G @12 G",
        "v=1 @0 La @2 la v=2 @0 La @2 la",
    ],
)
def test_clean_valid_lyrics_and_chords_do_not_break(clean_text: str) -> None:
    raw = [DEFAULT_TEXT_BOS_ID] + list(clean_text.encode("utf-8"))
    assert should_break_text_loop(raw) is False


# ---------------------------------------------------------------------------
# 3. End-to-End Integration with UniOMRv2Net._decode_utf8_text_span
# ---------------------------------------------------------------------------


class _ScriptedTextDecoderHost:
    """Minimal host reusing UniOMRv2Net._decode_utf8_text_span with scripted step logits."""

    def __init__(self, scripted_logits: List[torch.Tensor]) -> None:
        self.tok_emb_text = object()
        self.lm_head_text = object()
        self._scripted = scripted_logits
        self._step = 0

    def resolve_text_span_max_len(self, open_tok_id=None) -> int:
        return 128

    def precompute_cross_kv(self, mem_b, coord_feat=None):
        return None

    def _decode_tokens_impl(self, cur, **kwargs):
        idx = min(self._step, len(self._scripted) - 1)
        self._step += 1
        logits = self._scripted[idx].view(1, 1, -1)
        return None, None, None, logits, None


def _make_logits(top_pairs: List[tuple[int, float]]) -> torch.Tensor:
    t = torch.full((DEFAULT_TEXT_VOCAB_SIZE,), -10.0, dtype=torch.float32)
    for tok_id, val in top_pairs:
        t[tok_id] = val
    return t


def test_uni_omr_v2_decode_utf8_span_enforces_utf8_mask() -> None:
    # Model outputs 0xC3 (lead byte of Estonian 'õ'), then tries to emit EOS (+10)
    # or ASCII 'a' (+8) ahead of valid continuation 0xB5 (+5), then EOS (+10).
    scripted = [
        _make_logits([(0xC3, 10.0)]),
        _make_logits([(DEFAULT_TEXT_EOS_ID, 10.0), (ord("a"), 8.0), (0xB5, 5.0)]),
        _make_logits([(DEFAULT_TEXT_EOS_ID, 10.0)]),
    ]
    host = _ScriptedTextDecoderHost(scripted)
    dummy_mem = torch.zeros((1, 1, 4))
    out_ids = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(host, dummy_mem, None, max_len=16)
    assert out_ids == [DEFAULT_TEXT_BOS_ID, 0xC3, 0xB5, DEFAULT_TEXT_EOS_ID]
    assert bekern_full.decode_text_span_utf8(out_ids) == "õ"


def test_uni_omr_v2_decode_utf8_span_breaks_chord_and_phrase_loops() -> None:
    # 1. Scripted "@10 Bb @10 Bb @10 Bb"
    spam_bytes = list(b"@10 Bb @10 Bb @10 Bb")
    scripted_spam = [_make_logits([(b, 10.0)]) for b in spam_bytes] + [
        _make_logits([(DEFAULT_TEXT_EOS_ID, 10.0)])
    ]
    host_spam = _ScriptedTextDecoderHost(scripted_spam)
    out_spam = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(
        host_spam, torch.zeros((1, 1, 4)), None, max_len=64
    )
    assert bekern_full.decode_text_span_utf8(out_spam) == "@10 Bb"
    assert host_spam._step < len(spam_bytes), "should break early before emitting 3rd copy"

    # 2. Scripted 3-word lyric loop "in the beams " x 4
    phrase_bytes = list(b"in the beams in the beams in the beams in the beams")
    scripted_phrase = [_make_logits([(b, 10.0)]) for b in phrase_bytes] + [
        _make_logits([(DEFAULT_TEXT_EOS_ID, 10.0)])
    ]
    host_phrase = _ScriptedTextDecoderHost(scripted_phrase)
    out_phrase = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(
        host_phrase, torch.zeros((1, 1, 4)), None, max_len=128
    )
    assert bekern_full.decode_text_span_utf8(out_phrase) == "in the beams"
    assert host_phrase._step < len(phrase_bytes), "should break early on 3rd repetition"


# ---------------------------------------------------------------------------
# 4. Lyrics-Free OMR (`Always-OCR`) <sys_lyr> Structural Byte-Level FSA Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_span",
    [
        "v=1 @0 lyr-beg @1 lyr-end @2 lyr-ext",
        "v=1 @0 lyr-beg @1 lyr-mid @2 lyr-end v=2 @0 @10 lyr-ext",
        "v1 @0 lyr-beg @12 lyr-end",
        "@0 @1 @2",
    ],
)
def test_sys_lyr_structural_next_byte_mask_valid_sequences_and_blocks_lyrics(
    valid_span: str,
) -> None:
    emitted: List[int] = [DEFAULT_TEXT_BOS_ID]
    forbidden_sample = [ord("C"), ord("o"), ord("m"), ord("e"), 0xC3, 0xA4, DEFAULT_TEXT_BOS_ID, DEFAULT_TEXT_PAD_ID]
    for b in valid_span.encode("utf-8"):
        mask = sys_lyr_structural_next_byte_mask(emitted)
        assert mask[b] is True, f"expected byte {chr(b)!r} allowed after {bytes(emitted[1:])!r}"
        # 'C', 'o', and UTF-8 multi-byte bytes ('ä' = 0xC3 0xA4) are NEVER allowed anywhere.
        assert mask[ord("C")] is False
        assert mask[ord("o")] is False
        assert mask[0xC3] is False
        assert mask[0xA4] is False
        assert mask[DEFAULT_TEXT_BOS_ID] is False
        assert mask[DEFAULT_TEXT_PAD_ID] is False
        emitted.append(b)
    end_mask = sys_lyr_structural_next_byte_mask(emitted)
    assert end_mask[DEFAULT_TEXT_EOS_ID] is True
    for bad in forbidden_sample:
        assert end_mask[bad] is False


def test_sys_lyr_structural_next_byte_mask_onset_gate_and_eos_rules() -> None:
    # Empty: allow 'v', '@', EOS; forbid 'l', ' ', lyric letters.
    m0 = sys_lyr_structural_next_byte_mask([DEFAULT_TEXT_BOS_ID])
    assert m0[ord("v")] is True
    assert m0[ord("@")] is True
    assert m0[DEFAULT_TEXT_EOS_ID] is True
    assert m0[ord("l")] is False
    assert m0[ord(" ")] is False
    assert m0[ord("C")] is False

    # After "v=1 ": no @<digits> yet -> 'l' still False, EOS False (trailing space).
    m_v1_sp = sys_lyr_structural_next_byte_mask([DEFAULT_TEXT_BOS_ID, *b"v=1 "])
    assert m_v1_sp[ord("v")] is True
    assert m_v1_sp[ord("@")] is True
    assert m_v1_sp[ord("l")] is False
    assert m_v1_sp[DEFAULT_TEXT_EOS_ID] is False

    # After "v=1 @0 ": @0 emitted -> 'l' is now True, EOS still False (trailing space).
    m_after_onset = sys_lyr_structural_next_byte_mask([DEFAULT_TEXT_BOS_ID, *b"v=1 @0 "])
    assert m_after_onset[ord("l")] is True
    assert m_after_onset[ord("@")] is True
    assert m_after_onset[ord("v")] is True
    assert m_after_onset[DEFAULT_TEXT_EOS_ID] is False
    assert m_after_onset[ord("C")] is False

    # Mid-token prefixes forbid EOS and space.
    for prefix, expected_next in [
        (b"v", {ord("="), *(ord(str(d)) for d in range(10))}),
        (b"v=", {*(ord(str(d)) for d in range(10))}),
        (b"v=1 @", {*(ord(str(d)) for d in range(10))}),
        (b"v=1 @0 l", {ord("y")}),
        (b"v=1 @0 ly", {ord("r")}),
        (b"v=1 @0 lyr", {ord("-")}),
        (b"v=1 @0 lyr-", {ord("b"), ord("m"), ord("e")}),
        (b"v=1 @0 lyr-e", {ord("n"), ord("x")}),
    ]:
        m = sys_lyr_structural_next_byte_mask([DEFAULT_TEXT_BOS_ID, *prefix])
        allowed = {i for i, ok in enumerate(m) if ok}
        assert allowed == expected_next, f"mismatch for prefix {prefix!r}: {allowed} != {expected_next}"


def test_uni_omr_v2_decode_utf8_span_sys_lyr_structural_mask_unconditional() -> None:
    sys_lyr_id = bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"]
    dir_id = bekern_full.FULL_TOKEN_TO_ID["<dir>"]
    dummy_mem = torch.zeros((1, 1, 4))

    # Model strongly prefers lyric letters 'C','o','m','e' (+100) over structural bytes (+5),
    # yet <sys_lyr> MUST unconditionally mask them out and emit "v=1 @0 lyr-beg".
    target = b"v=1 @0 lyr-beg"
    scripted = [
        _make_logits([(ord("C"), 100.0), (ord("o"), 90.0), (0xC3, 80.0), (b, 5.0)])
        for b in target
    ] + [_make_logits([(ord("C"), 100.0), (DEFAULT_TEXT_EOS_ID, 5.0)])]
    host = _ScriptedTextDecoderHost(scripted)
    out_ids = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(
        host, dummy_mem, None, max_len=32, open_tok_id=sys_lyr_id
    )
    assert bekern_full.decode_text_span_utf8(out_ids) == "v=1 @0 lyr-beg"

    # Even with _raw_decode_bypass_utf8_mask=True (and stale _lyrics_free_sys_lyr=False),
    # <sys_lyr> MUST NEVER bypass sys_lyr_structural_next_byte_mask!
    host_bypass = _ScriptedTextDecoderHost(scripted)
    host_bypass._raw_decode_bypass_utf8_mask = True
    host_bypass._lyrics_free_sys_lyr = False
    out_bypass = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(
        host_bypass, dummy_mem, None, max_len=32, open_tok_id=sys_lyr_id
    )
    assert bekern_full.decode_text_span_utf8(out_bypass) == "v=1 @0 lyr-beg"

    # Non-<sys_lyr> spans (e.g. <dir>) MUST keep normal UTF-8 mask by default.
    scripted_dir = [_make_logits([(b, 10.0)]) for b in "Über".encode("utf-8")] + [
        _make_logits([(DEFAULT_TEXT_EOS_ID, 10.0)])
    ]
    host_dir = _ScriptedTextDecoderHost(scripted_dir)
    out_dir = uni_omr_v2.UniOMRv2Net._decode_utf8_text_span(
        host_dir, dummy_mem, None, max_len=32, open_tok_id=dir_id
    )
    assert bekern_full.decode_text_span_utf8(out_dir) == "Über"


def test_eval_uni_suite31_decode_uni_compat_strips_sys_lyr_text() -> None:
    ids = [
        bekern_full.BOS_ID,
        bekern_full.FULL_TOKEN_TO_ID["<schema:full>"],
        bekern_full.FULL_TOKEN_TO_ID["<part>"],
        bekern_full.FULL_TOKEN_TO_ID["clef-G-2"],
        bekern_full.FULL_TOKEN_TO_ID["<dir>"],
        bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID,
        bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"],
        bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID,
        bekern_full.FULL_TOKEN_TO_ID["<harm>"],
        bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID,
        bekern_full.FULL_TOKEN_TO_ID["bar"],
        bekern_full.EOS_ID,
    ]
    text_spans = [
        bekern_full.encode_text_span_utf8("Allegro", add_bos_eos=True),
        bekern_full.encode_text_span_utf8("v=1 @0 Come lyr-beg @1 all lyr-end @2 ä lyr-ext", add_bos_eos=True),
        bekern_full.encode_text_span_utf8("@0 Cmaj7", add_bos_eos=True),
    ]
    assert not hasattr(eval_uni_suite31, "_strip_sys_lyr_tokens_inline")
    stripped = eval_uni_suite31.decode_uni_compat(
        ids, vocab_size=bekern_full.FULL_VOCAB_SIZE, text_spans=text_spans
    )
    assert stripped == [
        "<schema:full>",
        "<part>",
        "clef-G-2",
        "<dir>",
        "Allegro",
        "</text_span>",
        "<sys_lyr>",
        "v=1",
        "@0",
        "lyr-beg",
        "@1",
        "lyr-end",
        "@2",
        "lyr-ext",
        "</text_span>",
        "<harm>",
        "@0",
        "Cmaj7",
        "</text_span>",
        "bar",
    ]


def test_python_js_sys_lyr_fsa_exact_parity() -> None:
    import json
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not found on PATH")

    prefixes = [
        b"",
        b"v",
        b"v=",
        b"v=1",
        b"v=1 ",
        b"v1",
        b"v1 ",
        b"@",
        b"@0",
        b"@0 ",
        b"v=1 @",
        b"v=1 @0",
        b"v=1 @0 ",
        b"v=1 @0 l",
        b"v=1 @0 ly",
        b"v=1 @0 lyr",
        b"v=1 @0 lyr-",
        b"v=1 @0 lyr-b",
        b"v=1 @0 lyr-be",
        b"v=1 @0 lyr-beg",
        b"v=1 @0 lyr-beg ",
        b"v=1 @0 lyr-m",
        b"v=1 @0 lyr-mi",
        b"v=1 @0 lyr-mid",
        b"v=1 @0 lyr-e",
        b"v=1 @0 lyr-en",
        b"v=1 @0 lyr-end",
        b"v=1 @0 lyr-ex",
        b"v=1 @0 lyr-ext",
        b"Come",
    ]
    repo_root = _THIS_DIR.parent.parent
    js_path = (repo_root / "web" / "text_decoder_runtime.js").as_uri()
    payload = [[int(b) for b in p] for p in prefixes]
    js_script = (
        f"import {{ SysLyrStructuralFsm }} from {json.dumps(js_path)};\n"
        f"const prefixes = {json.dumps(payload)};\n"
        "const out = prefixes.map((seq) => {\n"
        "  const fsm = new SysLyrStructuralFsm();\n"
        "  for (const b of seq) fsm.step(b);\n"
        "  return Array.from(fsm.allowedMask());\n"
        "});\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_script],
        capture_output=True,
        text=True,
        check=True,
    )
    js_masks = json.loads(proc.stdout)
    assert len(js_masks) == len(prefixes)
    for pref, js_mask in zip(prefixes, js_masks):
        py_mask = [1 if ok else 0 for ok in sys_lyr_structural_next_byte_mask(pref)]
        assert py_mask == js_mask, f"Python/JS FSA mismatch for prefix {pref!r}"
