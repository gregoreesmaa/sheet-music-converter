#!/usr/bin/env python3
"""CPU-only unit tests for iter39 recipe and colab_h100_highres profile in iter_recipe.py."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import iter_recipe  # noqa: E402
import train_uni_v2  # noqa: E402


CONFLICTING_FLAG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("--use-sys-y-aux", "--no-use-sys-y-aux"),
    ("--use-sys-count-aux", "--no-use-sys-count-aux"),
    ("--use-staff-seg-aux", "--no-use-staff-seg-aux"),
    ("--schema-mask-v1", "--no-schema-mask-v1"),
    ("--require-bekern-full-gt", "--no-require-bekern-full-gt"),
    ("--auto-post-sft-rlvr", "--no-auto-post-sft-rlvr"),
    ("--augment", "--no-augment"),
    ("--bf16", "--no-bf16"),
    ("--eval-ema-only", "--no-eval-ema-only"),
    ("--no-decay-1d", "--decay-1d"),
    ("--online-jit-render", "--no-online-jit-render"),
    ("--dynamic-routing", "--no-dynamic-routing"),
    ("--adaptive-ink-target", "--no-adaptive-ink-target"),
    ("--adaptive-k-train", "--no-adaptive-k-train"),
    ("--aux-cooldown-decay", "--no-aux-cooldown-decay"),
    ("--cautious-muon", "--no-cautious-muon"),
    ("--gpu-ema-warmup", "--no-gpu-ema-warmup"),
    ("--save-pre-cooldown", "--no-save-pre-cooldown"),
    ("--rlvr-dense-prm", "--no-rlvr-dense-prm"),
)


def _extract_flag_names_and_values(cli_args: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """Return ordered `--flag` tokens and flag->value map (bare flags map to 'true')."""
    names: List[str] = []
    values: Dict[str, str] = {}
    i = 0
    while i < len(cli_args):
        tok = cli_args[i]
        assert tok.startswith("--"), f"unexpected positional token {tok!r} in {cli_args}"
        names.append(tok)
        if i + 1 < len(cli_args) and not cli_args[i + 1].startswith("--"):
            values[tok] = cli_args[i + 1]
            i += 2
        else:
            values[tok] = "true"
            i += 1
    return names, values


def _assert_zero_duplicates_and_conflicts(cli_args: List[str]) -> Dict[str, str]:
    names, values = _extract_flag_names_and_values(cli_args)
    seen: Set[str] = set()
    dups: List[str] = []
    for name in names:
        if name in seen:
            dups.append(name)
        seen.add(name)
    assert not dups, f"duplicate CLI flags emitted: {dups}"
    assert "--channels-last" not in seen
    for a, b in CONFLICTING_FLAG_PAIRS:
        assert not (a in seen and b in seen), f"conflicting flag pair emitted: {a} and {b}"
    return values


def test_colab_h100_highres_profile_emits_12288_100000_512(tmp_path: Path) -> None:
    prof = iter_recipe.PLATFORMS["colab_h100_highres"]
    assert prof.max_mem_tokens == 8192
    assert prof.max_seq_len == 8192
    assert prof.max_dec_len == 12288
    assert prof.dec_rope_base == pytest.approx(100000.0)
    assert prof.chunked_ce_tokens == 512
    assert prof.gear2_cotrain_prob == pytest.approx(0.25)

    cmd, _warns = iter_recipe.build_train_cmd(
        recipe=iter_recipe.get_recipe("iter38"),
        stage="s2_full",
        platform="colab_h100_highres",
        python_exe=sys.executable,
        train_script=str(MVD_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "out_h100_highres"),
    )
    values = _assert_zero_duplicates_and_conflicts(cmd[3:])
    assert values["--max-dec-len"] == "12288"
    assert values["--dec-rope-base"] == "100000"
    assert values["--chunked-ce-tokens"] == "512"

    parsed = train_uni_v2.build_arg_parser().parse_args(cmd[3:])
    assert parsed.max_dec_len == 12288
    assert parsed.dec_rope_base == pytest.approx(100000.0)
    assert parsed.chunked_ce_tokens == 512


def test_iter39_local_and_colab_h100_highres_cli_parsing_and_parity(tmp_path: Path) -> None:
    assert "iter39" in iter_recipe.RECIPES
    rec = iter_recipe.get_recipe("iter39")
    assert rec.tag == "iter39"
    assert rec.preset == "v3_rebalanced_140m"
    assert rec.parent_tag == "iter38"

    parser = train_uni_v2.build_arg_parser()

    # 1) local (RTX 4080 SUPER warm-start): keep 4096 / 10000.0 (NO 100000 RoPE shock)
    cmd_local, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe=sys.executable,
        train_script=str(MVD_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "out_local"),
    )
    vals_local = _assert_zero_duplicates_and_conflicts(cmd_local[3:])
    assert "--cotrain-prose-head" not in vals_local
    assert "--allow-multi-head-bundle" not in vals_local
    assert vals_local["--online-jit-deficit-json"] == r"D:\tmp\iter38_northstar_deficits.json"
    assert vals_local["--online-jit-hwsim-max-parts"] == "52"
    assert vals_local["--online-jit-symbol-soup-prob"] == "0.04"
    assert vals_local["--text-gate-loss-weight"] == "0.25"
    assert vals_local["--max-seq-len"] == "4096"
    assert vals_local["--max-dec-len"] == "4096"
    assert vals_local["--dec-rope-base"] == "10000"
    assert "--chunked-ce-tokens" not in vals_local

    parsed_local = parser.parse_args(cmd_local[3:])
    cfg_local = train_uni_v2._build_cfg_from_args(parsed_local)
    assert parsed_local.max_seq_len == 4096
    assert parsed_local.max_dec_len == 4096
    assert parsed_local.dec_rope_base == pytest.approx(10000.0)
    assert parsed_local.chunked_ce_tokens == 0
    assert cfg_local.max_dec_len == 4096
    assert cfg_local.dec_rope_base == pytest.approx(10000.0)
    assert parsed_local.ce_inv_freq_gamma == pytest.approx(0.25)
    assert parsed_local.gear2_cotrain_prob == pytest.approx(0.25)
    assert parsed_local.use_vertical_spatial_layout_head is True
    assert cfg_local.use_vertical_spatial_layout_head is True
    assert parsed_local.auto_post_sft_rlvr is True
    assert parsed_local.cotrain_prose_head is False

    # 2) colab_h100_highres (Jan H100 burst): 12288 / 100000 / 512 cleanly applied
    cmd_highres, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="colab_h100_highres",
        python_exe=sys.executable,
        train_script=str(MVD_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "out_highres"),
    )
    vals_highres = _assert_zero_duplicates_and_conflicts(cmd_highres[3:])
    assert "--cotrain-prose-head" not in vals_highres
    assert vals_highres["--text-gate-loss-weight"] == "0.25"
    assert vals_highres["--fullpage-max-dim"] == "2048"
    assert vals_highres["--max-mem-tokens"] == "8192"
    assert vals_highres["--max-seq-len"] == "8192"
    assert vals_highres["--max-dec-len"] == "12288"
    assert vals_highres["--dec-rope-base"] == "100000"
    assert vals_highres["--chunked-ce-tokens"] == "512"

    parsed_highres = parser.parse_args(cmd_highres[3:])
    cfg_highres = train_uni_v2._build_cfg_from_args(parsed_highres)
    assert parsed_highres.fullpage_max_dim == 2048
    assert parsed_highres.max_mem_tokens == 8192
    assert parsed_highres.max_seq_len == 8192
    assert parsed_highres.max_dec_len == 12288
    assert parsed_highres.dec_rope_base == pytest.approx(100000.0)
    assert parsed_highres.chunked_ce_tokens == 512
    assert cfg_highres.max_dec_len == 12288
    assert cfg_highres.dec_rope_base == pytest.approx(100000.0)
    assert parsed_highres.ce_inv_freq_gamma == pytest.approx(0.25)
    assert parsed_highres.gear2_cotrain_prob == pytest.approx(0.25)
    assert parsed_highres.use_vertical_spatial_layout_head is True
    assert cfg_highres.use_vertical_spatial_layout_head is True
    assert parsed_highres.auto_post_sft_rlvr is True
    assert parsed_highres.cotrain_prose_head is False


def test_iter39_cli_dispatcher_and_all_stages_parse(capsys: pytest.CaptureFixture[str]) -> None:
    rc = iter_recipe.main(["--recipe", "iter39", "--stage", "s2_full", "--platform", "local", "--print-cmd"])
    assert rc == 0
    out_local = capsys.readouterr().out.strip().split()
    vals_local = _assert_zero_duplicates_and_conflicts(out_local[3:])
    assert vals_local["--dec-rope-base"] == "10000"
    assert vals_local["--max-dec-len"] == "4096"

    rc2 = iter_recipe.main(
        ["--recipe", "iter39", "--stage", "s2_full", "--platform", "colab_h100_highres", "--print-cmd"]
    )
    assert rc2 == 0
    out_hr = capsys.readouterr().out.strip().split()
    vals_hr = _assert_zero_duplicates_and_conflicts(out_hr[3:])
    assert vals_hr["--max-dec-len"] == "12288"
    assert vals_hr["--dec-rope-base"] == "100000"
    assert vals_hr["--chunked-ce-tokens"] == "512"

    parser = train_uni_v2.build_arg_parser()
    rec = iter_recipe.get_recipe("iter39")
    for stage_spec in rec.stages:
        for plat in ("local", "colab_h100", "colab_h100_highres"):
            cmd, _ = iter_recipe.build_train_cmd(
                recipe=rec,
                stage=stage_spec.name,
                platform=plat,
                python_exe=sys.executable,
                train_script=str(MVD_DIR / "train_uni_v2.py"),
                out_dir=f"OUT_{stage_spec.name}_{plat}",
            )
            _assert_zero_duplicates_and_conflicts(cmd[3:])
            parser.parse_args(cmd[3:])
