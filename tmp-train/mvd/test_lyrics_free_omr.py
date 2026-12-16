"""CPU-only unit tests for Part A (Training & Canon) of Lyrics-Free OMR (Always-OCR)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from PIL import Image
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
import bekern_full  # noqa: E402
import iter_recipe  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr  # noqa: E402


# ---------------------------------------------------------------------------
# 1. bekern_canon.strip_sys_lyr_span_body & strip_sys_lyr_text_tokens
# ---------------------------------------------------------------------------


def test_strip_sys_lyr_span_body_retains_only_structural_tokens() -> None:
    body = [
        "v1",
        "@0",
        "Come",
        "@1",
        "be",
        "lyr-beg",
        "@2",
        "lieve",
        "lyr-mid",
        "@3",
        "me",
        "lyr-end",
        "@4",
        "Frühling",
        "lyr-ext",
        "v=2",
        "@15",
        "v",
        "v=",
        "@",
        "@abc",
        "lyr-foo",
        "—",
    ]
    assert bekern_canon.strip_sys_lyr_span_body(body) == [
        "v=1",
        "@0",
        "@1",
        "lyr-beg",
        "@2",
        "lyr-mid",
        "@3",
        "lyr-end",
        "@4",
        "lyr-ext",
        "v=2",
        "@15",
    ]


def test_strip_sys_lyr_text_tokens_preserves_other_spans_and_musical_symbols() -> None:
    tokens = [
        "<schema:full>",
        "<part>",
        "<part_name>",
        "Voice",
        "1",
        "</text_span>",
        "clef-G-2",
        "key+0",
        "time-4-4",
        "dyn-mf",
        "hairpin-1-cresc",
        "quarter",
        "C",
        "4",
        "stacc",
        "accent",
        "quarter",
        "D",
        "4",
        "tenuto",
        "quarter",
        "E",
        "4",
        "fermata",
        "quarter",
        "F",
        "4",
        "marcato",
        "hairpin-1-close",
        "dyn-sfz",
        "D.C.",
        "D.S.",
        "Fine",
        "Coda",
        "Segno",
        "bar",
        "<sys_lyr>",
        "v1",
        "@0",
        "Come",
        "@1",
        "be",
        "lyr-beg",
        "@2",
        "lieve",
        "lyr-end",
        "</text_span>",
        "<sys_lyr:2>",
        "v=2",
        "@0",
        "Sing",
        "@3",
        "on",
        "lyr-ext",
        "</text_span>",
        "<harm>",
        "@0",
        "Cmaj7",
        "@2",
        "G7/B",
        "</text_span>",
        "<tempo>",
        "Allegro",
        "ma",
        "non",
        "troppo",
        "</text_span>",
        "<dir>",
        "dolce",
        "espressivo",
        "</text_span>",
        "<reh>",
        "A",
        "</text_span>",
        "<fb>",
        "@0",
        "6",
        "4",
        "</text_span>",
    ]

    stripped = bekern_canon.strip_sys_lyr_text_tokens(tokens)

    # Lyric words dropped; verse markers normalized; anchors + affixes kept.
    assert "Come" not in stripped
    assert "be" not in stripped
    assert "lieve" not in stripped
    assert "Sing" not in stripped
    assert "on" not in stripped

    # Expected stripped <sys_lyr> and <sys_lyr:2> spans
    idx1 = stripped.index("<sys_lyr>")
    end1 = stripped.index("</text_span>", idx1)
    assert stripped[idx1 : end1 + 1] == [
        "<sys_lyr>",
        "v=1",
        "@0",
        "@1",
        "lyr-beg",
        "@2",
        "lyr-end",
        "</text_span>",
    ]

    idx2 = stripped.index("<sys_lyr:2>")
    end2 = stripped.index("</text_span>", idx2)
    assert stripped[idx2 : end2 + 1] == [
        "<sys_lyr:2>",
        "v=2",
        "@0",
        "@3",
        "lyr-ext",
        "</text_span>",
    ]

    # Non-lyric spans and closed-set musical symbols 100% untouched.
    for expected_subseq in (
        ["<part_name>", "Voice", "1", "</text_span>"],
        ["<harm>", "@0", "Cmaj7", "@2", "G7/B", "</text_span>"],
        ["<tempo>", "Allegro", "ma", "non", "troppo", "</text_span>"],
        ["<dir>", "dolce", "espressivo", "</text_span>"],
        ["<reh>", "A", "</text_span>"],
        ["<fb>", "@0", "6", "4", "</text_span>"],
        ["dyn-mf", "hairpin-1-cresc"],
        ["hairpin-1-close", "dyn-sfz", "D.C.", "D.S.", "Fine", "Coda", "Segno"],
        ["stacc", "accent"],
        ["tenuto"],
        ["fermata"],
        ["marcato"],
    ):
        found = any(
            stripped[i : i + len(expected_subseq)] == expected_subseq
            for i in range(len(stripped) - len(expected_subseq) + 1)
        )
        assert found, f"Expected subsequence missing: {expected_subseq}"

    # Idempotence
    assert bekern_canon.strip_sys_lyr_text_tokens(stripped) == stripped


def test_strip_sys_lyr_text_tokens_handles_unclosed_eof_span() -> None:
    toks = ["clef-G-2", "quarter", "C", "4", "bar", "<sys_lyr>", "v1", "@0", "Hello"]
    assert bekern_canon.strip_sys_lyr_text_tokens(toks) == [
        "clef-G-2",
        "quarter",
        "C",
        "4",
        "bar",
        "<sys_lyr>",
        "v=1",
        "@0",
    ]


# ---------------------------------------------------------------------------
# 2. bekern_full encode/decode round-trip & zero vocab breakage
# ---------------------------------------------------------------------------


def test_bekern_full_encode_decode_unconditional_strip_sys_lyr_text() -> None:
    # Zero vocab breakage check (Phase 5 appended 750..759 strictly append-only)
    assert bekern_full.FULL_VOCAB_SIZE == 760
    assert bekern_full.PARTIAL_BAR_ID == 749
    assert bekern_full.PEDAL_START_ID == 750
    assert bekern_full.PEDAL_STOP_ID == 751
    assert bekern_full.PEDAL_CHANGE_ID == 752
    assert bekern_full.STAFF_HIDDEN_ID == 753
    assert bekern_full.CLEF_G2_15MA_ID == 754
    assert bekern_full.CLEF_F4_8VA_ID == 755
    assert bekern_full.SLASH_START_ID == 756
    assert bekern_full.SLASH_STOP_ID == 757
    assert bekern_full.TUNING_GUITAR_STD_ID == 758
    assert bekern_full.TUNING_LUTE_REN_ID == 759
    for vs in (746, 747, 750, 753, 760):
        assert vs in bekern_full.COMPAT_FULL_VOCAB_SIZES
    assert bekern_full.token_layer_of(bekern_full.PEDAL_START_ID) == 2
    assert bekern_full.token_layer_of(bekern_full.PEDAL_STOP_ID) == 2
    assert bekern_full.token_layer_of(bekern_full.PEDAL_CHANGE_ID) == 2
    assert bekern_full.token_layer_of(bekern_full.STAFF_HIDDEN_ID) == 0
    for pid in (
        bekern_full.CLEF_G2_15MA_ID,
        bekern_full.CLEF_F4_8VA_ID,
        bekern_full.SLASH_START_ID,
        bekern_full.SLASH_STOP_ID,
        bekern_full.TUNING_GUITAR_STD_ID,
        bekern_full.TUNING_LUTE_REN_ID,
    ):
        assert bekern_full.token_layer_of(pid) == 1
    body_mask = bekern_full.compute_is_music_body_mask(list(bekern_full.PHASE5_APPEND_IDS))
    assert bool(body_mask.all().item()) is True
    for tok in bekern_full.PHASE5_APPEND_TOKENS:
        assert tok in bekern_full._EXT_MUSIC_PASSTHROUGH_SET

    seq = (
        "<schema:full> <part> <part_name> Soprano </text_span> "
        "clef-G-2 key+0 time-4-4 dyn-f hairpin-1-cresc pedal-start "
        "quarter C 4 stacc pedal-change quarter D 4 quarter E 4 quarter F 4 "
        "pedal-stop hairpin-1-close D.C. Fine bar "
        "<sys_lyr v=1> @0 Come @1 be lyr-beg @2 lieve lyr-end </text_span> "
        "<harm> @0 Cmaj7 </text_span> "
        "<tempo> Andante </text_span> "
        "<dir> espressivo </text_span> "
        "<reh> B </text_span> "
        "<fb> @0 6 4 </text_span>"
    )

    enc = bekern_full.encode_bekern_full_sequence(seq, add_bos_eos=True)
    assert len(enc["text_spans"]) == 7

    meta_by_tag = {m["tag"]: m["text"] for m in enc["text_span_meta"]}
    assert meta_by_tag["<sys_lyr>"] == "v=1 @0 @1 lyr-beg @2 lyr-end"
    assert meta_by_tag["<part_name>"] == "Soprano"
    assert meta_by_tag["<harm>"] == "@0 Cmaj7"
    assert meta_by_tag["<tempo>"] == "Andante"
    assert meta_by_tag["<dir>"] == "espressivo"
    assert meta_by_tag["<reh>"] == "B"
    assert meta_by_tag["<fb>"] == "@0 6 4"

    # Unconditional stripping on decode too (even if raw span bytes contain lyric words)
    raw_spans_with_lyrics = list(enc["text_spans"])
    sys_lyr_span_idx = next(
        i for i, m in enumerate(enc["text_span_meta"]) if m["tag"] == "<sys_lyr>"
    )
    raw_spans_with_lyrics[sys_lyr_span_idx] = bekern_full.encode_text_span_utf8(
        "v1 @0 Come @1 be lyr-beg @2 lieve lyr-end", add_bos_eos=True
    )

    dec_from_enc = bekern_full.decode_bekern_full_sequence(
        enc["music_ids"], enc["text_spans"]
    )
    dec_from_dirty_spans = bekern_full.decode_bekern_full_sequence(
        enc["music_ids"], raw_spans_with_lyrics
    )
    assert dec_from_enc == dec_from_dirty_spans
    assert "<sys_lyr> v=1 @0 @1 lyr-beg @2 lyr-end </text_span>" in dec_from_enc
    assert "Come" not in dec_from_enc
    assert "lieve" not in dec_from_enc
    for keep_fragment in (
        "<part_name> Soprano </text_span>",
        "<harm> @0 Cmaj7 </text_span>",
        "<tempo> Andante </text_span>",
        "<dir> espressivo </text_span>",
        "<reh> B </text_span>",
        "<fb> @0 6 4 </text_span>",
        "dyn-f",
        "hairpin-1-cresc",
        "hairpin-1-close",
        "D.C.",
        "Fine",
    ):
        assert keep_fragment in dec_from_enc


def test_bekern_full_encode_strip_unclosed_sys_lyr_at_eof() -> None:
    seq = "<schema:full> clef-G-2 quarter C 4 bar <sys_lyr> v2 @0 World lyr-ext"
    enc = bekern_full.encode_bekern_full_sequence(seq, add_bos_eos=True)
    assert len(enc["text_span_meta"]) == 1
    assert enc["text_span_meta"][0]["tag"] == "<sys_lyr>"
    assert enc["text_span_meta"][0]["text"] == "v=2 @0 lyr-ext"
    dec = bekern_full.decode_bekern_full_sequence(enc["music_ids"], enc["text_spans"])
    assert dec.endswith("<sys_lyr> v=2 @0 lyr-ext </text_span>")


# ---------------------------------------------------------------------------
# 3. UniFullPageDataset disk path & JIT path target stripping
# ---------------------------------------------------------------------------


def _decode_concat_text_targets(tgt_ids: List[int]) -> List[str]:
    """Split concatenated UTF-8 byte target spans on TEXT_EOS_ID and decode each span."""
    spans: List[str] = []
    buf: List[int] = []
    for i in tgt_ids:
        if i == bekern_full.TEXT_EOS_ID:
            spans.append(bekern_full.decode_text_span_utf8(buf))
            buf = []
        else:
            buf.append(i)
    if buf:
        spans.append(bekern_full.decode_text_span_utf8(buf))
    return spans


def test_uni_fullpage_dataset_disk_path_strips_sys_lyr_text(tmp_path: Path) -> None:
    img_p = tmp_path / "page_disk.png"
    Image.new("RGB", (128, 128), color=(255, 255, 255)).save(img_p)
    bk_p = tmp_path / "page_disk.bekern"
    bk_p.write_text(
        "<schema:full> <part> <part_name> Tenor </text_span> "
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 bar "
        "<sys_lyr> v1 @0 Sing @1 loud lyr-end </text_span> "
        "<harm> @0 Am7 </text_span> "
        "<tempo> Moderato </text_span>\n",
        encoding="utf-8",
    )
    pair = {"image": str(img_p), "bekerns": [str(bk_p)], "domain": "printed", "bekern_version": "full"}

    ds = uni_omr.UniFullPageDataset(
        [pair], fullpage_max_dim=128, max_seq_len=256, augment=False, bekern_full=True
    )
    assert not hasattr(ds, "strip_sys_lyr_text")
    sample = ds[0]
    spans = _decode_concat_text_targets(sample["text_byte_tgt"].tolist())
    assert spans == ["Tenor", "v=1 @0 @1 lyr-end", "@0 Am7", "Moderato"]


def test_uni_fullpage_dataset_jit_path_strips_sys_lyr_text(tmp_path: Path) -> None:
    disk_img = tmp_path / "disk_dummy.png"
    jit_img = tmp_path / "jit_page.png"
    Image.new("RGB", (128, 128), color=(255, 255, 255)).save(disk_img)
    Image.new("RGB", (128, 128), color=(250, 250, 250)).save(jit_img)
    bk_p = tmp_path / "disk_dummy.bekern"
    bk_p.write_text("<schema:full> clef-G-2 quarter C 4 bar\n", encoding="utf-8")

    jit_bekern = (
        "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 quarter E 4 bar "
        "<sys_lyr> v1 @0 Come @1 a lyr-beg @2 way lyr-end </text_span> "
        "<dir> cantabile </text_span>"
    )

    class _FakeJitPool:
        def try_pop(self, domain: str) -> Dict[str, Any]:
            return {
                "image_path": str(jit_img),
                "bekern": jit_bekern,
                "bekern_version": "full",
                "layer_mask": 15,
                "meta": {"engraver": "verovio_v2"},
            }

    pair = {"image": str(disk_img), "bekerns": [str(bk_p)], "domain": "printed", "bekern_version": "full"}

    ds_jit_strip = uni_omr.UniFullPageDataset(
        [pair],
        fullpage_max_dim=128,
        max_seq_len=256,
        augment=False,
        bekern_full=True,
        online_jit_render_pool=_FakeJitPool(),
        online_jit_render_prob=1.0,
    )
    sample = ds_jit_strip[0]
    spans = _decode_concat_text_targets(sample["text_byte_tgt"].tolist())
    assert spans == ["v=1 @0 @1 lyr-beg @2 lyr-end", "cantabile"]


# ---------------------------------------------------------------------------
# 4. No CLI opt-out flag & iter35 recipe parses cleanly
# ---------------------------------------------------------------------------


def test_no_cli_opt_out_flag_and_iter35_recipe_parses(tmp_path: Path) -> None:
    parser = train_uni_v2.build_arg_parser()

    defaults = parser.parse_args([])
    assert not hasattr(defaults, "lyrics_free_omr")
    with pytest.raises(SystemExit):
        parser.parse_args(["--no-lyrics-free-omr"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--lyrics-free-omr"])

    rec35 = iter_recipe.get_recipe("iter35")
    st = rec35.stage("s2_full")
    assert "--lyrics-free-omr" not in st.flags

    cmd, _warns = iter_recipe.build_train_cmd(
        recipe=rec35,
        stage="s2_full",
        platform="local",
        python_exe=sys.executable,
        train_script=str(_THIS_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "out_iter35"),
    )
    parsed = parser.parse_args(cmd[3:])
    assert not hasattr(parsed, "lyrics_free_omr")
