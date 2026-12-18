"""CPU-only tests for the generic Iter-16 infrastructure (recipe, gates, GPU guard, HF sync/prune,
eval hook, local + Colab launchers) and the ``--struct-token-loss-weight`` trainer knob."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402
import torch  # noqa: E402

import colab_remote_train  # noqa: E402
import gpu_guard  # noqa: E402
import hf_ckpt_sync as hs  # noqa: E402
import hf_prune  # noqa: E402
import iter_eval_hook as hook  # noqa: E402
import iter_gates  # noqa: E402
import iter_recipe as rec  # noqa: E402
import run_colab_iter as rci  # noqa: E402
import run_local_iter as rli  # noqa: E402
import train_uni_v2 as t  # noqa: E402

INPUTS = {
    "--fullpage-manifest": "D:/tmp/uni_fullpage_iter16.jsonl",
    "--strip-dirs": "tmp-train/mvd-sysdata-t32",
    "--hw-strip-dirs": "D:/tmp/real-hw-strips-iter7",
}


def _build(stage="s2_full", platform="local", **kw):
    return rec.build_train_cmd(
        recipe=rec.get_recipe("iter16a"), stage=stage, platform=platform, python_exe="py",
        train_script="train_uni_v2.py", out_dir="OUT", inputs=INPUTS, **kw)


# ----------------------------------------------------------------------------- recipe
def test_local_rules_no_channels_last_no_cudnn_vram_safe():
    cmd, warns = _build(overrides=["--channels-last=true"])
    assert "--channels-last" not in cmd and any("channels-last" in w for w in warns)
    assert "--no-cudnn" in cmd
    assert cmd[cmd.index("--batch-size") + 1] == "1"
    assert cmd[cmd.index("--fullpage-max-dim") + 1] == "1280"
    assert any("clamped" in w for w in warns)


def test_colab_rules_a100_h100():
    cmd, _ = _build(platform="colab_a100", overrides=["--channels-last=true"])
    assert "--channels-last" not in cmd and "--no-cudnn" not in cmd
    assert cmd[cmd.index("--batch-size") + 1] == "4" and cmd[cmd.index("--fullpage-max-dim") + 1] == "1536"
    cmd, _ = _build(platform="colab_h100")
    assert cmd[cmd.index("--batch-size") + 1] == "8"


def test_aniso_patch_merger_halves_batch_size_on_colab_a100_h100():
    cmd_a100, warns_a100 = _build(platform="colab_a100", overrides=["aniso-patch-merger=true"])
    assert cmd_a100[cmd_a100.index("--batch-size") + 1] == "2"
    assert cmd_a100[cmd_a100.index("--grad-accum") + 1] == "8"
    assert any("aniso-patch-merger" in w for w in warns_a100)
    cmd_h100, _ = _build(platform="colab_h100", overrides=["aniso-patch-merger=true"])
    assert cmd_h100[cmd_h100.index("--batch-size") + 1] == "4"
    assert cmd_h100[cmd_h100.index("--grad-accum") + 1] == "4"
    cmd_l4, warns_l4 = _build(platform="colab_l4", overrides=["aniso-patch-merger=true"])
    assert cmd_l4[cmd_l4.index("--batch-size") + 1] == "1"
    assert cmd_l4[cmd_l4.index("--grad-accum") + 1] == "16"
    assert not any("aniso-patch-merger" in w for w in warns_l4)


def test_local_uses_async_prefetcher_not_spawn_workers():
    cmd, _ = _build(platform="local")
    assert cmd[cmd.index("--num-workers") + 1] == "0"
    assert cmd[cmd.index("--prefetch-threads") + 1] == "4"
    assert "--grad-checkpoint" in cmd


def test_colab_prefetch_threads_zero_and_mixed_strip_worker_cap():
    for plat, expected_nw in (("colab_a100", "6"), ("colab_h100", "8"), ("colab_l4", "2")):
        cmd, _ = _build(platform=plat)
        assert cmd[cmd.index("--num-workers") + 1] == expected_nw
        assert cmd[cmd.index("--prefetch-threads") + 1] == "0"
    assert t._strip_dl_num_workers(6, "mixed") == 2
    assert t._strip_dl_num_workers(8, "mixed") == 2
    assert t._strip_dl_num_workers(1, "mixed") == 1
    assert t._strip_dl_num_workers(0, "mixed") == 0
    assert t._strip_dl_num_workers(6, "strip") == 6
    assert t._strip_dl_num_workers(8, "strip") == 8


def test_platform_strip_batch_size_and_h100_grad_ckpt_opt_out():
    cmd_local, _ = _build(stage="s2_full", platform="local")
    cmd_l4, _ = _build(stage="s2_full", platform="colab_l4")
    cmd_a100, _ = _build(stage="s2_full", platform="colab_a100")
    cmd_h100, _ = _build(stage="s2_full", platform="colab_h100")
    assert cmd_local[cmd_local.index("--strip-batch-size") + 1] == "4"
    assert cmd_l4[cmd_l4.index("--strip-batch-size") + 1] == "4"
    assert cmd_a100[cmd_a100.index("--strip-batch-size") + 1] == "8"
    assert cmd_h100[cmd_h100.index("--strip-batch-size") + 1] == "12"
    # grad_checkpoint stays True on local/l4/a100-40GB, False by default on h100-80GB (VRAM-gated)
    for c in (cmd_local, cmd_l4, cmd_a100):
        assert "--grad-checkpoint" in c
    assert "--grad-checkpoint" not in cmd_h100
    # H100 80 GB can explicitly opt back into grad-checkpoint via override
    cmd_h100_ckpt, _ = _build(stage="s2_full", platform="colab_h100", overrides=["--grad-checkpoint=true"])
    assert "--grad-checkpoint" in cmd_h100_ckpt


def test_resume_beats_init_and_kd_dropped_without_teacher():
    cmd, _ = _build(resume="r.pt", init_from="i.pt")
    assert "--resume" in cmd and "--init-from" not in cmd
    assert not any(c.startswith("--kd-") for c in cmd) and "--teacher-ckpt" not in cmd
    cmd, _ = _build(init_from="i.pt", teacher_ckpt="t.pt")
    assert cmd[cmd.index("--init-from") + 1] == "i.pt" and "--kd-beta" in cmd


def test_denylist_blocks_eval_and_quarantined_inputs():
    for bad in ("D:/tmp/suite31/x", "D:\\tmp\\corpus10x-NC\\cvc-muscima", "D:/tmp/rism-pdm-hw-intl",
                "D:/tmp/hw-sim-train-v03-clean/stage2_strips", "C:/x/gate20/y", "D:/omr-northstar/pack"):
        with pytest.raises(ValueError, match="denylist"):
            rec.build_train_cmd(recipe=rec.get_recipe("iter16a"), stage="s2_full", platform="local",
                                python_exe="py", train_script="t.py", out_dir="O",
                                inputs={"--strip-dirs": bad})


def test_overrides_and_milestones():
    cmd, _ = _build(overrides=["--struct-token-loss-weight=3", "label-smoothing=none", "--kd-hw-scale=0.5"],
                    teacher_ckpt="t.pt", steps=1234)
    assert cmd[cmd.index("--struct-token-loss-weight") + 1] == "3"
    assert "--label-smoothing" not in cmd
    assert cmd[cmd.index("--kd-hw-scale") + 1] == "0.5"
    assert cmd[cmd.index("--steps") + 1] == "1234"
    assert cmd[cmd.index("--ema-milestone-steps") + 1] == "2000,4000,8000,12000,16000,24000"


@pytest.mark.parametrize("platform", sorted(rec.PLATFORMS))
@pytest.mark.parametrize("stage", ["s1_strip", "s2_full"])
def test_every_built_cmd_parses_with_real_trainer_parser(stage, platform):
    cmd, _ = _build(stage=stage, platform=platform, init_from="i.pt", teacher_ckpt="t.pt")
    ns = t.build_arg_parser().parse_args(cmd[3:])  # drops python, -u, script
    assert ns.out_dir == "OUT"
    if stage == "s2_full":
        assert ns.struct_token_loss_weight == 2.0 and ns.cass_start_frac == 0.20
        assert ns.curriculum == "mixed" and ns.label_smoothing == 0.05


def test_iter16a_is_legacy_vocab_conservative():
    r = rec.get_recipe("iter16a")
    assert r.preset == "iter15_pro200m"
    assert "bekern" not in json.dumps(r.stage("s2_full").flags).lower()


def test_v5_iter16_24k_stratified_preset():
    expected_strata = {
        "real_hw_archival",
        "real_hw_pseudo",
        "real_hw_stitched",
        "synth_hw",
        "legacy_printed",
        "multi_renderer_printed",
        "rare_printed",
        "neg_control",
    }
    w = t.STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16_24K
    assert set(w.keys()) == expected_strata
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    hw_total = w["real_hw_archival"] + w["real_hw_pseudo"] + w["real_hw_stitched"] + w["synth_hw"]
    pr_total = w["legacy_printed"] + w["multi_renderer_printed"] + w["rare_printed"]
    assert hw_total == pytest.approx(0.600, abs=1e-9)
    assert pr_total == pytest.approx(0.395, abs=1e-9)
    assert w["real_hw_pseudo"] == pytest.approx(0.0, abs=1e-9)
    assert w["neg_control"] == pytest.approx(0.005, abs=1e-9)
    # Default in iter16a s2_full recipe
    r = rec.get_recipe("iter16a")
    assert r.stage("s2_full").flags["--stratified-preset"] == "v5_iter16_24k"
    # Accepted by train_uni_v2 CLI parser and ArchivalStratifiedFullPageSampler
    ns = t.build_arg_parser().parse_args(["--out-dir", "OUT", "--stratified-preset", "v5_iter16_24k"])
    assert ns.stratified_preset == "v5_iter16_24k"
    dummy_pairs = [
        ("a_archival.jpg", "a.txt", "real_hw_archival"),
        ("a_pseudo.jpg", "a.txt", "real_hw_pseudo"),
        ("a_stitched.jpg", "a.txt", "real_hw_stitched"),
        ("a_synth.jpg", "a.txt", "synth_hw"),
        ("a_leg.jpg", "a.txt", "legacy_printed"),
        ("a_mr.jpg", "a.txt", "multi_renderer_printed"),
        ("a_rare.jpg", "a.txt", "rare_printed"),
        ("a_neg.jpg", "a.txt", "neg_control"),
    ]
    sampler = t.ArchivalStratifiedFullPageSampler(dummy_pairs, preset="v5_iter16_24k")
    expected_active = {k for k, v in w.items() if v > 0.0}
    assert set(sampler.active_weights.keys()) == expected_active
    assert sum(sampler.active_weights.values()) == pytest.approx(1.0, abs=1e-9)
    for k in expected_active:
        assert sampler.active_weights[k] == pytest.approx(w[k], abs=1e-9)


def test_iter16b_recipe_and_v5_iter16b_24k_preset():
    w = t.STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16B_24K
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    hw_total = w["real_hw_archival"] + w["real_hw_pseudo"] + w["real_hw_stitched"] + w["synth_hw"]
    pr_total = w["legacy_printed"] + w["multi_renderer_printed"] + w["rare_printed"]
    assert hw_total == pytest.approx(0.650, abs=1e-9)
    assert pr_total == pytest.approx(0.345, abs=1e-9)
    assert w["real_hw_pseudo"] == pytest.approx(0.0, abs=1e-9)
    assert w["neg_control"] == pytest.approx(0.005, abs=1e-9)

    r = rec.get_recipe("iter16b")
    assert r.tag == "iter16b" and r.preset == "iter15_pro200m" and r.gates == "iter16b"
    assert "iter16b" in iter_gates.GATES
    s2 = r.stage("s2_full").flags
    assert s2["--stratified-preset"] == "v5_iter16b_24k"
    assert s2["--struct-token-loss-weight"] == 2.0
    assert s2["--canonicalize-strips"] is True
    assert s2["--use-sys-count-aux"] is True
    assert s2["--cass-start-frac"] == 0.05
    assert s2["--max-seq-len"] == 4096
    assert s2["--kd-hw-scale"] == 0.0

    # Verify all platforms parse cleanly with train_uni_v2 and preserve Perf Wave 3 settings
    for plat in sorted(rec.PLATFORMS):
        cmd, _ = rec.build_train_cmd(
            recipe=r, stage="s2_full", platform=plat, python_exe="py",
            train_script="train_uni_v2.py", out_dir="OUT",
            inputs={"--fullpage-manifest": "D:/tmp/uni_fullpage_iter16b_ready.jsonl",
                    "--hw-strip-dirs": "D:/tmp/real-hw-strips-iter7"},
            init_from="step_008000_ema.pt", teacher_ckpt="teacher.pt",
            overrides=["--channels-last=true"],
        )
        assert "--channels-last" not in cmd
        ns = t.build_arg_parser().parse_args(cmd[3:])
        assert ns.stratified_preset == "v5_iter16b_24k"
        assert ns.canonicalize_strips is True
        assert ns.use_sys_count_aux is True
        assert ns.cass_start_frac == 0.05
        assert ns.max_seq_len == (8192 if plat == "colab_h100_highres" else 4096)
        assert ns.kd_hw_scale == 0.0
        if plat == "local":
            assert ns.no_cudnn is True and ns.num_workers == 0 and ns.prefetch_threads == 4
        elif plat == "colab_a100":
            assert ns.no_cudnn is False and ns.prefetch_threads == 0 and ns.strip_batch_size == 8
        elif plat == "colab_h100":
            assert ns.no_cudnn is False and ns.prefetch_threads == 0 and ns.strip_batch_size == 12


def test_iter18_hw85_recipe_and_v6_hw85_preset():
    w = t.STRATIFIED_FULLPAGE_WEIGHTS_V6_HW85
    assert abs(sum(w.values()) - 1.0) < 1e-6
    hw_total = w["real_hw_archival"] + w["real_hw_pseudo"] + w["real_hw_stitched"] + w["synth_hw"]
    pr_total = w["legacy_printed"] + w["multi_renderer_printed"] + w["rare_printed"]
    assert hw_total >= 0.85 - 1e-9
    assert hw_total == pytest.approx(0.850, abs=1e-9)
    assert pr_total == pytest.approx(0.145, abs=1e-9)
    assert w["real_hw_archival"] == pytest.approx(0.140, abs=1e-9)
    assert w["real_hw_stitched"] == pytest.approx(0.160, abs=1e-9)
    assert w["synth_hw"] == pytest.approx(0.550, abs=1e-9)
    assert w["real_hw_pseudo"] == pytest.approx(0.0, abs=1e-9)
    assert w["neg_control"] == pytest.approx(0.005, abs=1e-9)

    # Verify ArchivalStratifiedFullPageSampler resolves v6_hw85 cleanly
    dummy_pairs = [
        ("D:/tmp/real_hw_archival/p0.jpg", "t", "real_hw"),
        ("D:/tmp/real_hw_stitched_1s2s/p1.jpg", "t", "real_hw"),
        ("D:/tmp/hwsim_v098/p2.jpg", "t", "synth_hw"),
        ("D:/tmp/legacy/p3.jpg", "t", "printed"),
        ("D:/tmp/verovio/p4.jpg", "t", "verovio"),
        ("D:/tmp/rare/p5.jpg", "t", "lilypond"),
        ("D:/tmp/neg_control/p6.jpg", "t", "neg_control"),
    ]
    sampler = t.ArchivalStratifiedFullPageSampler(dummy_pairs, preset="v6_hw85")
    assert abs(sum(sampler.active_weights.values()) - 1.0) < 1e-6
    assert sampler.active_weights["synth_hw"] == pytest.approx(0.550, abs=1e-9)

    # Verify CLI arg parser accepts --stratified-preset v6_hw85 and iter18 recipe builds cleanly
    r = rec.get_recipe("iter18")
    assert r.tag == "iter18" and r.preset == "iter15_pro200m"
    for plat in sorted(rec.PLATFORMS):
        cmd, _ = rec.build_train_cmd(
            recipe=r, stage="s2_full", platform=plat, python_exe="py",
            train_script="train_uni_v2.py", out_dir="OUT",
            inputs={
                "--fullpage-manifest": "/content/data/iter18_data/uni_fullpage_iter18_colab.jsonl",
                "--hw-strip-dirs": "/content/data/real-hw-strips-iter7",
                "--rism-style-dir": "/content/data/rism_all_centuries_style_4096",
            },
            init_from="init.pt", teacher_ckpt="teacher.pt",
        )
        ns = t.build_arg_parser().parse_args(cmd[3:])
        assert ns.stratified_preset == "v6_hw85"
        assert ns.aniso_patch_merger is True
        assert ns.use_sys_y_aux is True
        assert ns.sys_y_loss_weight == pytest.approx(0.25, abs=1e-9)
        assert ns.struct_token_loss_weight == pytest.approx(3.0, abs=1e-9)
        assert ns.kd_prob == pytest.approx(0.2, abs=1e-9)
        assert ns.kd_hw_scale == pytest.approx(0.0, abs=1e-9)
        assert ns.rism_fda_prob == pytest.approx(0.35, abs=1e-9)
        assert ns.rism_adain_prob == pytest.approx(0.30, abs=1e-9)
        assert ns.rism_style_max_cached == 4096


# ----------------------------------------------------------------------------- struct weights
def test_struct_weights_hit_only_anchor_tokens():
    V = 265
    w0 = t.build_ce_token_weights(V)
    assert torch.equal(w0, torch.ones(V))  # default bit-identical (no overhead path)
    w = t.build_ce_token_weights(V, struct_weight=2.0)
    ids = {tok: i for i, tok in t.bekern_full.FULL_ID_TO_TOKEN.items() if i < V} if V > t.bekern_full.LEGACY_VOCAB_SIZE else dict(
        (tok, i) for i, tok in t.data.ID_TO_TOKEN.items() if i < V)
    struct = {
        tok
        for tok in ids
        if tok in ("<staff>", "bar")
        or (tok.startswith("bar-") and tok != "bar-rest")
        or tok.startswith("voice-")
    }
    assert {"<staff>", "bar", "bar-double", "voice-1", "voice-2"} <= struct
    assert "bar-rest" not in struct
    for tok, i in ids.items():
        assert float(w[i]) == (2.0 if tok in struct else 1.0), tok
    assert float(w[ids["bar-rest"]]) == 1.0
    assert float(w[t.SYS_ID]) == 2.0  # <sys> is a special id outside data.ID_TO_TOKEN
    # composes multiplicatively with state weight, distinct cache key
    both = t.build_ce_token_weights(V, state_weight=2.5, struct_weight=2.0)
    assert float(both.max()) == 5.0 or float(both.max()) == 2.5


def test_struct_weight_raises_loss_share_on_anchor_tokens():
    """CPU smoke ablation: weighted CE puts a larger share of the loss on <sys>/bar tokens."""
    torch.manual_seed(0)
    V, N = 265, 4000
    ids = {tok: i for i, tok in t.data.ID_TO_TOKEN.items() if i < V}
    anchors = torch.tensor([t.SYS_ID, ids["bar"], ids["<staff>"]])
    tgt = torch.randint(0, V, (N,))
    tgt[:200] = anchors[torch.randint(0, 3, (200,))]
    logits = torch.randn(N, V)
    per = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
    is_anchor = torch.isin(tgt, anchors)

    def share(w):
        tw = w[tgt]
        return float((per * tw)[is_anchor].sum() / (per * tw).sum())

    base = share(t.build_ce_token_weights(V))
    up = share(t.build_ce_token_weights(V, struct_weight=2.0))
    assert up > base * 1.3


# ----------------------------------------------------------------------------- gates
def _summary(**b):
    base = {"printed_clean": {"note_f1_mean": 0.94, "decode_ok_rate": 1.0},
            "hw_clean": {"note_f1_mean": 0.21, "tok_lcs_mean": 0.29, "tok_f1_mean": 0.758, "note_hr_ratio_mean": 0.87},
            "hw_photo": {"note_f1_mean": 0.22}, "all45_clean": {"note_f1_mean": 0.71}}
    for k, v in b.items():
        base[k] = {**base.get(k, {}), **v}
    return {"summary": base}


def test_gates_16k_stops_on_unmoved_hw_ordering():
    res = iter_gates.evaluate(16000, _summary())
    assert res["verdict"] == "STOP" and res["gate_step"] == 16000
    bad = {c["metric"] for c in res["checks"] if c["status"] == "STOP"}
    assert {"hw_clean.note_f1_mean", "hw_clean.tok_lcs_mean"} <= bad


def test_gates_16k_pass_when_ordering_closes():
    good = _summary(hw_clean={"note_f1_mean": 0.30, "tok_lcs_mean": 0.42, "tok_f1_mean": 0.78},
                    printed_clean={"note_f1_mean": 0.94}, all45_clean={"note_f1_mean": 0.75}, hw_photo={"note_f1_mean": 0.27})
    assert iter_gates.evaluate(16000, good)["verdict"] == "PASS"


def test_gates_8k_regression_and_warn_and_nogate():
    assert iter_gates.evaluate(2000, _summary())["verdict"] == "PASS"
    assert iter_gates.evaluate(8000, _summary(printed_clean={"note_f1_mean": 0.88}))["verdict"] == "STOP"
    r = iter_gates.evaluate(8000, _summary(hw_clean={"tok_lcs_mean": 0.25}))
    assert r["verdict"] == "WARN"
    assert iter_gates.evaluate(8000, _summary(hw_clean={"note_f1_mean": 0.21}))["verdict"] in ("PASS", "WARN")


def test_gates_gap_derived_metric_and_missing_skipped():
    r = iter_gates.evaluate(16000, {"summary": {"hw_clean": {"tok_f1_mean": 0.80, "tok_lcs_mean": 0.45}}})
    gap = next(c for c in r["checks"] if "-" in c["metric"])
    assert gap["got"] == 0.35 and gap["status"] == "OK"
    assert any(c["status"] == "SKIP" for c in r["checks"])


def test_train_log_divergence_and_val_trend():
    tl = {"history": [{"step": 10, "loss": 1.2}, {"step": 20, "loss": -3.8}]}
    assert iter_gates.evaluate(8000, _summary(), tl)["verdict"] == "STOP"
    ok = {"h": [{"step": 4000, "fullpage_hw_val": {}, "fullpage_hw_val_ser": 0.9, "loss": 1.0},
                {"step": 8000, "fullpage_hw_val": {}, "fullpage_hw_val_ser": 0.8}]}
    assert iter_gates.train_tripwires(ok) == {"no_divergence": 1.0, "fullpage_hw_val_ser_improving": 1.0}
    worse = {"h": [{"fullpage_hw_val_ser": 0.8, "strip_val": {}}, {"fullpage_hw_val_ser": 0.9, "strip_val": {}}]}
    assert iter_gates.train_tripwires(worse)["fullpage_hw_val_ser_improving"] == 0.0
    assert iter_gates.train_tripwires(float("nan") and None)["no_divergence"] is None


EVALS = Path(r"D:\tmp\iter15-milestones\evals")


@pytest.mark.skipif(not EVALS.is_dir(), reason="local Iter-15 eval JSONs not present")
def test_backtest_iter15_would_have_tripped_at_16k():
    rep = json.loads((EVALS / "step_016000_iter15p_suite31_hw.json").read_text(encoding="utf-8"))
    assert iter_gates.evaluate(16000, rep)["verdict"] == "STOP"  # HW 0.158 << 0.26


# ----------------------------------------------------------------------------- gpu guard
def _runner(smi="500\n", ps=""):
    def run(cmd):
        return smi if cmd[0] == "nvidia-smi" else ps
    return run


def test_gpu_status_free_and_busy_reasons(tmp_path):
    assert gpu_guard.gpu_status(runner=_runner(), self_pid=1).free
    st = gpu_guard.gpu_status(runner=_runner(smi="9000\n"), self_pid=1)
    assert not st.free and "memory.used=9000" in st.reasons[0]
    ps = "1\tpowershell x\n77\tpython train_uni_v2.py --steps 5\n" if os.name == "nt" else "77 python train_uni_v2.py\n"
    st = gpu_guard.gpu_status(runner=_runner(ps=ps), self_pid=1)
    assert not st.free and any("train_uni_v2" in r for r in st.reasons)
    mk = tmp_path / "TRAINING.pid"
    mk.write_text("4242 0\n")
    assert not gpu_guard.gpu_status(markers=[mk], runner=_runner(), alive=lambda p: p == 4242, self_pid=1).free
    assert gpu_guard.gpu_status(markers=[mk], runner=_runner(), alive=lambda p: False, self_pid=1).free


def test_gpu_status_ignores_self_and_guard_cmdlines():
    ps = f"{os.getpid()}\tpython eval_uni_suite31.py\n5\tpython gpu_guard.py\n" if os.name == "nt" else f"{os.getpid()} python eval_uni_suite31.py\n5 python gpu_guard.py\n"
    assert gpu_guard.gpu_status(runner=_runner(ps=ps)).free


def test_wait_until_free_debounces_and_times_out():
    seq = iter([False, True, False, True, True])
    st = lambda: gpu_guard.GpuStatus(next(seq), [])  # noqa: E731
    assert gpu_guard.wait_until_free(status_fn=st, sleep=lambda s: None, poll_s=0) is True
    clock = [0.0]
    ok = gpu_guard.wait_until_free(status_fn=lambda: gpu_guard.GpuStatus(False, ["x"]), poll_s=10,
                                   timeout_s=25, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                                   now=lambda: clock[0])
    assert ok is False


def test_eval_lease_exclusive(tmp_path):
    p = tmp_path / "gpu-eval.lock"
    p.write_text("999999 0\n")
    assert not gpu_guard.EvalLease(p, alive=lambda pid: True).acquire()
    lease = gpu_guard.EvalLease(p, alive=lambda pid: False)
    with lease:
        assert gpu_guard.read_marker(p) == os.getpid()
    assert not p.exists()


# ----------------------------------------------------------------------------- hf prune / sync
class _F(SimpleNamespace):
    pass


def test_plan_prune_and_refusals():
    lfs = [_F(file_oid="a", size=10), _F(file_oid="b", size=20), _F(file_oid="c", size=30)]
    p = hf_prune.plan_prune(lfs, {"a"})
    assert [x.file_oid for x in p.orphans] == ["b", "c"] and p.orphan_bytes == 50 and p.live_bytes == 10
    assert hf_prune.plan_prune(lfs, set()).refuse_reason


def test_prune_once_dry_vs_apply():
    calls = []

    class Api:
        def dataset_info(self, repo, files_metadata):
            return SimpleNamespace(siblings=[SimpleNamespace(lfs=SimpleNamespace(sha256="a")), SimpleNamespace(lfs=None)])

        def list_lfs_files(self, repo, repo_type):
            return [_F(file_oid="a", size=10), _F(file_oid="z", size=7)]

        def permanently_delete_lfs_files(self, repo, files, repo_type):
            calls.append([f.file_oid for f in files])

    assert hf_prune.prune_once(Api(), "r", apply=False)["deleted"] == 0 and not calls
    r = hf_prune.prune_once(Api(), "r", apply=True)
    assert r["deleted"] == 1 and calls == [["z"]]


def test_sync_plan_restore_and_milestones():
    files = ["checkpoints/t/latest/uni_omr_v2_latest.pt", "checkpoints/t/latest/train_log.json",
             "checkpoints/t/milestones/step_004000_ema.pt", "checkpoints/other/latest/uni_omr_v2_latest.pt"]
    plan = hs.plan_restore(files, "t")
    assert plan["has_ckpt"] and plan["uploaded_milestones"] == [4000] and len(plan["restore"]) == 2
    assert not hs.plan_restore(["checkpoints/other/latest/uni_omr_v2_latest.pt"], "t")["has_ckpt"]
    assert hs.scan_new_milestones(["uni_omr_v2_ema_step8000.pt", "uni_omr_v2_ema_step4000.pt", "x.pt"], {4000}) == [
        (8000, "uni_omr_v2_ema_step8000.pt")]
    assert hs.milestone_repo_path("t", 8000) == "checkpoints/t/milestones/step_008000_ema.pt"


def test_syncer_uploads_once_per_change(tmp_path):
    up = []
    for n in ("uni_omr_v2_latest.pt", "uni_omr_v2_ema_step8000.pt", "train_log.json"):
        (tmp_path / n).write_bytes(b"x")
        os.utime(tmp_path / n, (time.time() - 60,) * 2)
    s = hs.Syncer(out_dir=tmp_path, tag="t", repo_id="r", token="k", uploaded=set(), upload_fn=lambda p, r: up.append(r),
                  log=lambda m: None)
    assert s.sync_once() == 3
    assert s.sync_once() == 0  # nothing changed; milestone not re-uploaded
    assert "checkpoints/t/milestones/step_008000_ema.pt" in up and "checkpoints/t/latest/train_log.json" in up


# ----------------------------------------------------------------------------- eval hook
def test_pending_milestones_and_cmd():
    pat = hook.hf_milestone_regex("iter16a_s2")
    names = ["checkpoints/iter16a_s2/milestones/step_008000_ema.pt", "checkpoints/iter16a_s2/milestones/step_004000_ema.pt",
             "checkpoints/iter15/milestones/step_016000_ema.pt"]
    assert [s for s, _ in hook.pending_milestones(names, pat, [4000])] == [8000]
    assert [s for s, _ in hook.pending_milestones(names, pat, [], min_step=5000)] == [8000]
    cmd = hook.build_eval_cmd(python_exe="py", ckpt=Path("c.pt"), manifest=Path("m.json"), out=Path("o.json"), windows=True)
    assert "--no-cudnn" in cmd and "--use-grammar" in cmd
    assert "--no-cudnn" not in hook.build_eval_cmd(python_exe="py", ckpt=Path("c"), manifest=Path("m"), out=Path("o"), windows=False)


def test_poll_once_defers_when_gpu_busy(tmp_path, monkeypatch):
    (tmp_path / "uni_omr_v2_ema_step8000.pt").write_bytes(b"x")
    a = hook.parse_args(["--local-dir", str(tmp_path), "--results-dir", str(tmp_path / "res"), "--lock-dir", str(tmp_path),
                         "--gpu-wait-seconds", "0", "--gpu-poll-seconds", "0"])
    monkeypatch.setattr(gpu_guard, "wait_until_free", lambda **k: False)
    called = []
    monkeypatch.setattr(hook, "process_one", lambda *x: called.append(x))
    assert hook.poll_once(a, None) == 0 and not called


def test_poll_once_runs_and_writes_stop_flag(tmp_path, monkeypatch):
    (tmp_path / "uni_omr_v2_ema_step16000.pt").write_bytes(b"x")
    a = hook.parse_args(["--local-dir", str(tmp_path), "--results-dir", str(tmp_path / "res"), "--lock-dir", str(tmp_path)])
    monkeypatch.setattr(gpu_guard, "wait_until_free", lambda **k: True)

    def fake_run(cmd, **k):
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(_summary()), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(hook.subprocess, "run", fake_run)
    assert hook.poll_once(a, None) == 1
    assert (tmp_path / "res" / "STOP.flag").is_file() and (tmp_path / "res" / "step_016000_gates.json").is_file()
    assert hook.done_steps_in(tmp_path / "res") == [16000]
    assert not (tmp_path / "gpu-eval.lock").exists()


# ----------------------------------------------------------------------------- launchers
def test_local_launcher_dry_run_and_resume(tmp_path, capsys):
    args = ["--stage", "s2_full", "--out-dir", str(tmp_path), "--dry-run", "--init-from", "i.pt",
            "--input", "fullpage-manifest=m.jsonl"]
    assert rli.main(args) == 0
    out = capsys.readouterr().out
    assert "--no-cudnn" in out and "--channels-last" not in out and "--init-from i.pt" in out
    (tmp_path / "uni_omr_v2_latest.pt").write_bytes(b"x")
    assert rli.choose_resume(tmp_path) is not None
    rli.main(args)
    out = capsys.readouterr().out
    assert "--resume" in out and "--init-from" not in out
    assert rli.parse_inputs(["--a=b", "c=d"]) == {"--a": "b", "--c": "d"}


def test_local_launcher_refuses_when_gpu_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_guard, "gpu_status", lambda **k: gpu_guard.GpuStatus(False, ["busy"]))
    assert rli.main(["--stage", "s2_full", "--out-dir", str(tmp_path)]) == 4


def test_colab_launcher_helpers(tmp_path):
    assert rci.parse_gpus("a100, h100") == ["A100", "H100"]
    with pytest.raises(ValueError):
        rci.parse_gpus("V100")
    with pytest.raises(ValueError, match="large colab upload"):
        rci.check_upload_sizes({"ckpt.pt": int(2e9)})
    rci.check_upload_sizes({"bundle": 1_500_000})
    a = SimpleNamespace(tag="t", recipe="iter16a", stage="s2_full", steps=None, repo_id="r", init_hf_path="p",
                        teacher_hf_path=None, data_shard=["d.tar=sub"], input=["--fullpage-manifest=/content/m"],
                        overrides=[], milestones=None)
    spec = rci.build_spec(a, "abc")
    assert spec["data_shards"] == [["d.tar", "sub"]] and spec["input_flags"] == {"--fullpage-manifest": "/content/m"}
    compile(rci.boot_script_text(), "boot", "exec")
    lock = rci.SessionLock(tmp_path / "c.lock")
    assert lock.acquire()
    lock.release()
    (tmp_path / "c.lock").write_text("999999 0\n")
    import gpu_guard as g
    orig = g.pid_alive
    g.pid_alive = lambda pid: True
    try:
        assert not rci.SessionLock(tmp_path / "c.lock").acquire()
    finally:
        g.pid_alive = orig


def test_colab_remote_platform_pick():
    assert colab_remote_train.platform_for_vram(80) == "colab_h100"
    assert colab_remote_train.platform_for_vram(40) == "colab_a100"
    assert colab_remote_train.platform_for_vram(22) == "colab_l4"
    m0 = colab_remote_train.shard_marker_path(Path("/content/data"), "datasets/iter15_v2a/shards/iter15_shard_00.tar")
    m1 = colab_remote_train.shard_marker_path(Path("/content/data"), "datasets/iter15_v2a/shards/iter15_shard_01.tar")
    assert m0 != m1 and m0.name.endswith(".done")


def test_colab_parse_sessions_and_local_handoff(tmp_path):
    out = "[ov-29] gpu-l4-s-abc | Hardware: L4\n[iter16a-s2-a100] gpu-a100-xyz | Hardware: A100\n"
    assert rci.parse_active_sessions(out) == ["ov-29", "iter16a-s2-a100"]
    assert rci.parse_active_sessions("No active sessions.\n") == []

    local_dir = tmp_path / "iter16a_s2"
    local_dir.mkdir()
    for fname in ("uni_omr_v2_latest.pt", "uni_omr_v2_ema_latest.pt", "train_log.json"):
        (local_dir / fname).write_bytes(b"ckpt")
    (local_dir / "TRAINING.pid").write_text("54321 1700000000\n", encoding="utf-8")
    gpu_lock = tmp_path / "GPU_LOCK_TRAINING"
    gpu_lock.write_text("54321\n", encoding="utf-8")

    # Failure during upload MUST NOT kill local PID or remove lock
    killed: list[int] = []

    def fail_upload(p, rp):
        raise RuntimeError("hf down")

    with pytest.raises(RuntimeError, match="hf down"):
        rci.handoff_local_to_hf(
            local_dir=local_dir, tag="iter16a_s2", repo_id="r", token="t",
            gpu_lock_path=gpu_lock, upload_fn=fail_upload, terminate_fn=killed.append, log=lambda m: None,
        )
    assert killed == [] and (local_dir / "TRAINING.pid").exists() and gpu_lock.exists()

    # Successful upload flushes all rolling files, then kills PID and removes markers
    uploaded: list[str] = []
    res = rci.handoff_local_to_hf(
        local_dir=local_dir, tag="iter16a_s2", repo_id="r", token="t",
        gpu_lock_path=gpu_lock, upload_fn=lambda p, rp: uploaded.append(rp),
        terminate_fn=killed.append, log=lambda m: None,
    )
    assert len(uploaded) == 3
    assert "checkpoints/iter16a_s2/latest/uni_omr_v2_latest.pt" in uploaded
    assert res["killed_pid"] == 54321 and killed == [54321]
    assert res["lock_removed"] is True and not gpu_lock.exists() and not (local_dir / "TRAINING.pid").exists()


def test_colab_race_h100_wins_and_a100_upgrades_to_h100(tmp_path):
    a = SimpleNamespace(
        session="iter16a-s2", tag="iter16a_s2", repo_id="r", attempt_timeout=10, rounds=2,
        retry_sleep=0.01, max_colab_sessions=2, upgrade_window_s=5,
        local_bridge_dir=str(tmp_path), gpu_lock_path=str(tmp_path / "GPU_LOCK"),
    )
    b, sp, tk = tmp_path / "b.tar.gz", tmp_path / "s.json", tmp_path / "tok"
    tk.write_text("tok", encoding="utf-8")

    # Case 1: H100 wins immediately
    launched, stopped, handoffs = [], [], []

    def poll_h100_wins(gpu, session, att, rnd, slp, mx, stop_ev, alloc_ev, dl_ref, own):
        if gpu == "H100":
            alloc_ev.set()
        else:
            stop_ev.wait(1.0)

    def launch_ok(session, gpu, bundle, spec_p, tok_p, abort_ev):
        launched.append((session, gpu))
        return 0

    hd = [False]
    rc = rci.run_race_segment(
        a, b, sp, tk, handoff_done=hd, launch_fn=launch_ok, poll_fn=poll_h100_wins,
        stop_fn=stopped.append, handoff_fn=lambda: handoffs.append(1),
    )
    assert rc == 0 and hd[0] is True and len(handoffs) == 1
    assert launched == [("iter16a-s2-h100", "H100")]
    assert "iter16a-s2-h100" in stopped

    # Case 2: A100 wins first, then H100 provisions inside upgrade window -> A100 aborted, H100 runs
    launched2, stopped2, handoffs2 = [], [], []

    def poll_a100_then_h100(gpu, session, att, rnd, slp, mx, stop_ev, alloc_ev, dl_ref, own):
        if gpu == "A100":
            alloc_ev.set()
        else:
            time.sleep(0.15)
            alloc_ev.set()

    def launch_upgrade(session, gpu, bundle, spec_p, tok_p, abort_ev):
        launched2.append((session, gpu))
        if gpu == "A100":
            for _ in range(50):
                if abort_ev is not None and abort_ev.is_set():
                    return -99
                time.sleep(0.02)
            return 0
        return 0

    hd2 = [False]
    rc2 = rci.run_race_segment(
        a, b, sp, tk, handoff_done=hd2, launch_fn=launch_upgrade, poll_fn=poll_a100_then_h100,
        stop_fn=stopped2.append, handoff_fn=lambda: handoffs2.append(1),
    )
    assert rc2 == 0 and len(handoffs2) == 1
    assert launched2 == [("iter16a-s2-a100", "A100"), ("iter16a-s2-h100", "H100")]
    assert "iter16a-s2-a100" in stopped2 and "iter16a-s2-h100" in stopped2


# ----------------------------------------------------------------------------- watch_milestones integration
def test_watch_milestones_guard_and_gates(tmp_path, monkeypatch):
    import watch_milestones as wm

    ns = SimpleNamespace(no_gpu_guard=True, training_marker=[], gpu_wait_seconds=0.0, gates="iter16a",
                         leaderboard=tmp_path / "lb.json")
    assert wm._acquire_gpu(ns) is None  # explicit opt-out only
    ns.no_gpu_guard = False
    monkeypatch.setattr(gpu_guard, "wait_until_free", lambda **k: False)
    assert wm._acquire_gpu(ns) is False
    monkeypatch.setattr(gpu_guard, "wait_until_free", lambda **k: True)
    monkeypatch.setattr(gpu_guard, "DEFAULT_LOCK_DIR", tmp_path)
    lease = wm._acquire_gpu(ns)
    assert lease and (tmp_path / "gpu-eval.lock").is_file()
    lease.release()
    assert not (tmp_path / "gpu-eval.lock").exists()
    rep = tmp_path / "s31.json"
    rep.write_text(json.dumps(_summary()), encoding="utf-8")
    res = wm._run_gates(ns, 16000, rep)
    assert res["verdict"] == "STOP" and (tmp_path / "STOP.flag").is_file()
    ns.gates = None
    assert wm._run_gates(ns, 16000, rep) is None


# ----------------------------------------------------------------------------- P0 training pipeline fixes
def test_aniso_patch_merger_autoscales_max_mem_tokens():
    # 1. Trainer auto-scales max_mem_tokens=6144 when --aniso-patch-merger is set without explicit override
    ns_aniso = t.build_arg_parser().parse_args(
        ["--out-dir", "OUT", "--preset", "iter15_pro200m", "--aniso-patch-merger"]
    )
    cfg_aniso = t._build_cfg_from_args(ns_aniso)
    assert cfg_aniso.aniso_patch_merger is True
    assert cfg_aniso.max_mem_tokens == 6144

    # 2. Explicit user override is respected even with --aniso-patch-merger
    ns_override = t.build_arg_parser().parse_args(
        ["--out-dir", "OUT", "--preset", "iter15_pro200m", "--aniso-patch-merger", "--max-mem-tokens", "4096"]
    )
    cfg_override = t._build_cfg_from_args(ns_override)
    assert cfg_override.aniso_patch_merger is True
    assert cfg_override.max_mem_tokens == 4096

    # 3. Standard /16 merger keeps preset default (3072)
    ns_std = t.build_arg_parser().parse_args(["--out-dir", "OUT", "--preset", "iter15_pro200m"])
    cfg_std = t._build_cfg_from_args(ns_std)
    assert cfg_std.aniso_patch_merger is False
    assert cfg_std.max_mem_tokens == 3072

    # 4. recipe_iter18 explicitly sets --max-mem-tokens 6144, and apply_platform sets it for any aniso run
    r18 = rec.get_recipe("iter18")
    assert r18.stage("s2_full").flags["--max-mem-tokens"] == 6144
    cmd_18, _ = rec.build_train_cmd(
        recipe=r18, stage="s2_full", platform="colab_a100", python_exe="py",
        train_script="train_uni_v2.py", out_dir="OUT", inputs=INPUTS,
    )
    assert cmd_18[cmd_18.index("--max-mem-tokens") + 1] == "6144"

    cmd_ad_hoc, _ = _build(platform="colab_a100", overrides=["--aniso-patch-merger=true"])
    assert cmd_ad_hoc[cmd_ad_hoc.index("--max-mem-tokens") + 1] == "6144"
    cmd_ad_hoc_ov, _ = _build(
        platform="colab_a100", overrides=["--aniso-patch-merger=true", "--max-mem-tokens=5120"]
    )
    assert cmd_ad_hoc_ov[cmd_ad_hoc_ov.index("--max-mem-tokens") + 1] == "5120"


def test_is_pre_degraded_path_ignores_exp_d2_d3_d4_dirs():
    import uni_omr as uo

    # EXP-D2 / D3 / D4 directory names must NOT trigger pre-degraded bypass
    assert uo._is_pre_degraded_path("/content/data/exp_d2_hwsim_v098/p0001.jpg") is False
    assert uo._is_pre_degraded_path("/content/data/exp_d3_hwsim_v0104/p0001.jpg") is False
    assert uo._is_pre_degraded_path("/content/data/exp_d4_hwsim_v0106/p0001.jpg") is False
    assert uo._is_pre_degraded_path(r"D:\tmp\exp_d2_hwsim_v098\p0001.jpg") is False
    assert uo._is_pre_degraded_path(Path("/content/data/exp_d3_hwsim_v0104/page_0042.png")) is False

    # Genuine photo-degrade directories and degraded/photo/_dN filenames MUST return True
    assert uo._is_pre_degraded_path("/content/data/photo_degrade_iter15/p_048524.jpg") is True
    assert uo._is_pre_degraded_path(r"D:\tmp\photo-degrade\p_0001.jpg") is True
    assert uo._is_pre_degraded_path("data-gen/score-corpus/degraded10/page_01.jpg") is True
    assert uo._is_pre_degraded_path("foo_d2.jpg") is True
    assert uo._is_pre_degraded_path("foo_photo.jpg") is True
    assert uo._is_pre_degraded_path("/content/data/clean_dir/foo_degraded.png") is True


def test_hw_phone_photo_online_augmentations():
    import random
    import numpy as np
    from PIL import Image
    import uni_omr as uo

    # Synthetic white page with crisp horizontal staff lines
    h, w = 256, 192
    base = np.full((h, w, 3), 245, dtype=np.uint8)
    for y in range(20, h - 20, 12):
        base[y : y + 2, 16 : w - 16] = 20
    base_pil = Image.fromarray(base, mode="RGB")

    # 1. Tilt-shift defocus blur (array + PIL, deterministic, spatially varying)
    out_ts1 = uo._apply_tilt_shift_defocus(base, random.Random(11))
    out_ts2 = uo._apply_tilt_shift_defocus(base, random.Random(11))
    assert isinstance(out_ts1, np.ndarray) and out_ts1.shape == base.shape and out_ts1.dtype == np.uint8
    assert np.array_equal(out_ts1, out_ts2)
    assert not np.array_equal(out_ts1, base)
    out_ts_pil = uo._apply_tilt_shift_defocus(base_pil, random.Random(11))
    assert isinstance(out_ts_pil, Image.Image) and out_ts_pil.size == (w, h)
    # Verify spatial variation: some rows stay nearly identical while others are blurred
    row_diff = np.abs(out_ts1.astype(np.int16) - base.astype(np.int16)).mean(axis=(1, 2))
    assert row_diff.min() < 1.0 and row_diff.max() > 5.0

    # 2. Diagonal fold crease (array + PIL, deterministic, modifies image)
    out_fc1 = uo._apply_diagonal_fold_crease(base, random.Random(22))
    out_fc2 = uo._apply_diagonal_fold_crease(base, random.Random(22))
    assert isinstance(out_fc1, np.ndarray) and out_fc1.shape == base.shape and out_fc1.dtype == np.uint8
    assert np.array_equal(out_fc1, out_fc2)
    assert not np.array_equal(out_fc1, base)
    out_fc_pil = uo._apply_diagonal_fold_crease(base_pil, random.Random(22))
    assert isinstance(out_fc_pil, Image.Image) and out_fc_pil.size == (w, h)

    # 3. Translucent highlighter band (array + PIL, deterministic, tinted translucent ROI)
    out_hl1 = uo._apply_translucent_highlighter_band(base, random.Random(33))
    out_hl2 = uo._apply_translucent_highlighter_band(base, random.Random(33))
    assert isinstance(out_hl1, np.ndarray) and out_hl1.shape == base.shape and out_hl1.dtype == np.uint8
    assert np.array_equal(out_hl1, out_hl2)
    assert not np.array_equal(out_hl1, base)
    # Multiply blend never brightens pixels above original
    assert int((out_hl1.astype(np.int16) - base.astype(np.int16)).max()) <= 0
    out_hl_pil = uo._apply_translucent_highlighter_band(base_pil, random.Random(33))
    assert isinstance(out_hl_pil, Image.Image) and out_hl_pil.size == (w, h)

    # 4. End-to-end apply_online_augment with is_hw=True stays shape-preserving & deterministic
    aug1 = uo.apply_online_augment(base, rng=random.Random(1234), is_hw=True)
    aug2 = uo.apply_online_augment(base, rng=random.Random(1234), is_hw=True)
    assert isinstance(aug1, np.ndarray) and aug1.shape == base.shape
    assert np.array_equal(aug1, aug2)
