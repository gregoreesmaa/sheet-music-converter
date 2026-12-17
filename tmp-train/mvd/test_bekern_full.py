"""CPU unit tests for `bekern_full.py` Unicode NFC normalization & Non-Latin UTF-8 round-trips."""

from __future__ import annotations

import os
import sys
import unicodedata
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

import bekern_full as bf  # noqa: E402


NONLATIN_SAMPLES = [
    ("russian", "Спокойно и выразительно: тихий вечер, звёзды над рекой"),
    ("ukrainian", "Ніжна пісня: Київська весна, їжак і єдність"),
    ("bulgarian", "Тържествено: българска песен в планината"),
    ("greek_modern", "Ευφρόσυνη μελωδία: αγάπη και ειρήνη"),
    ("greek_classical", "Ἄνδρα μοι ἔννεπε, Μοῦσα, πολύτροπον"),
    ("japanese", "静かな春の風、桜の花びらが舞う"),
    ("chinese", "清风拂过山岗，明月照亮溪水"),
    ("korean", "맑은 하늘 아래 노래가 울려 퍼진다"),
    ("hebrew", "שִׁיר שָׁלוֹם וְשִׂמְחָה בְּלֵב טוֹב"),
    ("arabic", "أُغْنِيَةُ السَّلَامِ وَالنُّورِ فِي الصَّبَاحِ"),
]


@pytest.mark.parametrize("lang,nfc_text", NONLATIN_SAMPLES)
def test_nfd_to_nfc_normalization_and_utf8_roundtrip(lang: str, nfc_text: str) -> None:
    expected_nfc = unicodedata.normalize("NFC", nfc_text)
    nfd_text = unicodedata.normalize("NFD", expected_nfc)

    # normalize_text_span always produces NFC
    normed = bf.normalize_text_span(nfd_text)
    assert unicodedata.is_normalized("NFC", normed), f"{lang}: normalize_text_span emitted non-NFC"
    assert normed == expected_nfc

    # encode_text_span_utf8 encodes NFC bytes even from NFD input
    ids_from_nfd = bf.encode_text_span_utf8(nfd_text, add_bos_eos=True)
    ids_from_nfc = bf.encode_text_span_utf8(expected_nfc, add_bos_eos=True)
    assert ids_from_nfd == ids_from_nfc, f"{lang}: NFD and NFC inputs produced different UTF-8 bytes"

    # decode_text_span_utf8 round-trips losslessly in NFC
    decoded = bf.decode_text_span_utf8(ids_from_nfd)
    assert unicodedata.is_normalized("NFC", decoded)
    assert decoded == expected_nfc

    # Even if raw NFD UTF-8 bytes are passed directly to decode_text_span_utf8, output is NFC
    raw_nfd_ids = [bf.TEXT_BOS_ID] + list(nfd_text.encode("utf-8")) + [bf.TEXT_EOS_ID]
    decoded_from_raw_nfd = bf.decode_text_span_utf8(raw_nfd_ids)
    assert unicodedata.is_normalized("NFC", decoded_from_raw_nfd)
    assert decoded_from_raw_nfd == expected_nfc


def test_macos_nfd_combining_marks_compose_to_nfc() -> None:
    # Explicitly constructed NFD sequences (macOS HFS+/APFS style)
    cases = [
        ("e\u0301", "\u00e9"),                  # Latin e + combining acute -> é
        ("и\u0306", "й"),                       # Cyrillic и + breve -> й
        ("е\u0308", "ё"),                       # Cyrillic е + diaeresis -> ё
        ("α\u0313\u0301", "\u1f04"),            # Polytonic Greek α + smooth + acute -> ἄ
        ("\u304b\u3099", "\u304c"),             # Japanese か + combining dakuten -> が
        ("\u1100\u1161", "\uac00"),             # Korean Hangul Jamo ᄀ + ᅡ -> 가
    ]
    for nfd_s, expected_nfc in cases:
        assert not unicodedata.is_normalized("NFC", nfd_s)
        assert bf.normalize_text_span(nfd_s) == expected_nfc
        assert bf.sanitize_decoded_text_span(nfd_s) == expected_nfc
        ids = bf.encode_text_span_utf8(nfd_s)
        assert bf.decode_text_span_utf8(ids) == expected_nfc


@pytest.mark.parametrize(
    "tag",
    ["<sys_lyr>", "<dir>", "<tempo>", "<part_name>", "<harm>", "<reh>", "<fb>"],
)
def test_bekern_full_sequence_roundtrip_all_span_tags_and_scripts(tag: str) -> None:
    # Mix NFD-decomposed Cyrillic, Greek, CJK, and RTL inside a full bekern-full sequence
    nfd_payload = unicodedata.normalize(
        "NFD",
        "v=1 @0 тихий ἄνδρα 桜の花 맑은 שָׁלוֹם السَّلَامِ",
    )
    expected_nfc_payload = unicodedata.normalize("NFC", nfd_payload)
    seq = f"<schema:full> clef-G-2 key-2 time-4-4 voice-1 quarter C 5 quarter D 5 bar {tag} {nfd_payload} </text_span>"

    enc = bf.encode_bekern_full_sequence(seq, add_bos_eos=True)
    assert len(enc["text_spans"]) == 1
    assert len(enc["text_span_meta"]) == 1
    assert enc["text_span_meta"][0]["tag"] == tag
    assert unicodedata.is_normalized("NFC", enc["text_span_meta"][0]["text"])
    assert enc["text_span_meta"][0]["text"] == expected_nfc_payload

    # Round-trip decode via byte IDs
    dec = bf.decode_bekern_full_sequence(enc["music_ids"], enc["text_spans"])
    assert unicodedata.is_normalized("NFC", dec)
    assert expected_nfc_payload in dec
    assert f"{tag} {expected_nfc_payload} </text_span>" in dec

    # Round-trip decode when raw NFD string is supplied directly as text_spans
    dec_str = bf.decode_bekern_full_sequence(enc["music_ids"], [nfd_payload])
    assert unicodedata.is_normalized("NFC", dec_str)
    assert f"{tag} {expected_nfc_payload} </text_span>" in dec_str


def test_normalize_text_span_html_unescape_and_inline_tag_stripping() -> None:
    """normalize_text_span strips inline formatting tags (<b>, <i>, <u>, <font>, <span>) and unescapes HTML entities."""
    assert bf.normalize_text_span("Tom &amp; Jerry") == "Tom & Jerry"
    assert bf.normalize_text_span("&quot;Allegro&quot; &lt;con fuoco&gt;") == '"Allegro" <con fuoco>'
    assert bf.normalize_text_span('<font face="Times New Roman"><b>Andante</b> <i>cantabile</i></font>') == "Andante cantabile"
    assert bf.normalize_text_span('<span style="x"><u>molto</u></span> <font size="20"/>') == "molto"
    assert bf.normalize_text_span("<b> </b>") == ""


def test_encode_bekern_full_drops_empty_non_lyr_spans_and_strips_unobservable_transpose() -> None:
    """encode_bekern_full_sequence strips unobservable <transpose> and drops empty/anchor-only non-sys_lyr spans."""
    seq = (
        "<schema:full> <part> <part_name> \u26a0 </text_span> "
        "<staff-def> lines-5 clef-G-2 key+0 time-4-4 <transpose> 0 0 "
        "quarter C 4 bar "
        "<dir> @0 \u26a0 </text_span> "
        '<tempo> <font face="Times New Roman"> Allegro &amp; vivo </font> </text_span> '
        "<harm> </text_span> "
        "<reh> @2 <b></b> </text_span> "
        "<sys_lyr> v=1 @0 Hello </text_span>"
    )
    enc = bf.encode_bekern_full_sequence(seq, add_bos_eos=True)
    dec = bf.decode_bekern_full_sequence(enc["music_ids"], enc["text_spans"])

    # Unobservable <transpose> 0 0 stripped (part_name had no transposing key and became empty -> dropped)
    assert "<transpose>" not in dec
    # Empty / anchor-only non-sys_lyr spans dropped from BOTH music_ids and text_spans
    assert "<part_name>" not in dec
    assert "<dir>" not in dec
    assert "<harm>" not in dec
    assert "<reh>" not in dec
    # Valid non-empty <tempo> preserved with HTML unescaped + font tag stripped
    assert "<tempo> Allegro & vivo </text_span>" in dec
    # <sys_lyr> structural anchor preserved (Lyrics-Free OMR strips only word 'Hello')
    assert "<sys_lyr> v=1 @0 </text_span>" in dec
    assert [m["tag"] for m in enc["text_span_meta"]] == ["<tempo>", "<sys_lyr>"]
    assert len(enc["text_spans"]) == 2
