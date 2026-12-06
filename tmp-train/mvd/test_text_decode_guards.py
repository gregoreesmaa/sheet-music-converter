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
    utf8_valid_next_byte_mask,
)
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
