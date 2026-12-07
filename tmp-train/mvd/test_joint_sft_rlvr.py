#!/usr/bin/env python3
"""CPU unit tests for iter27+ Unified Joint SFT + RLVR Trainer and <pickup> struct weighting."""
from __future__ import annotations

import copy
from pathlib import Path
import random
import sys
import pytest
import torch
import torch.nn as nn

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_joint_sft_rlvr as jsr  # noqa: E402
import train_uni_v2 as tuv2  # noqa: E402


def test_pickup_is_in_struct_token_exact():
    assert "<pickup>" in tuv2._STRUCT_TOKEN_EXACT
    assert tuv2._is_struct_token("<pickup>") is True
    assert tuv2._is_struct_token("<sys>") is True
    assert tuv2._is_struct_token("<staff>") is True
    assert tuv2._is_struct_token("bar") is True
    assert tuv2._is_struct_token("bar-rest") is False


def test_joint_scheduler_and_validation():
    cfg = jsr.JointSftRlvrConfig(
        max_steps=100,
        warmup_steps=10,
        rlvr_warmup_steps=20,
        rlvr_every=10,
        rlvr_ref_sync_every=50,
        rlvr_nc_frac=0.10,
        rlvr_unlabeled_frac=0.50,
    )
    sched = jsr.JointSftRlvrScheduler(cfg)
    assert not sched.should_run_rlvr(1)
    assert not sched.should_run_rlvr(19)
    assert sched.should_run_rlvr(20)
    assert not sched.should_run_rlvr(25)
    assert sched.should_run_rlvr(30)
    assert sched.should_sync_ref_from_ema(50)
    assert not sched.should_sync_ref_from_ema(25)

    # Verify batch kinds respect >=5% NC and mix ratios
    rng = random.Random(42)
    kinds = sched.sample_rlvr_batch_kinds(1000, rng)
    nc_frac = kinds.count("neg_control") / len(kinds)
    unlab_frac = kinds.count("unlabeled_hw") / len(kinds)
    assert 0.07 <= nc_frac <= 0.14
    assert 0.44 <= unlab_frac <= 0.56

    # Reject unsafe configs (low NC floor or disabled SysYHead/struct)
    with pytest.raises(ValueError, match="rlvr_nc_frac"):
        jsr.JointSftRlvrConfig(rlvr_nc_frac=0.01).validate()
    with pytest.raises(ValueError, match="SysYHead"):
        jsr.JointSftRlvrConfig(sys_count_loss_weight=0.0).validate()
    with pytest.raises(ValueError, match="SysYHead"):
        jsr.JointSftRlvrConfig(struct_token_loss_weight=1.0).validate()


def test_joint_sft_rlvr_cpu_smoke_2_sft_1_rlvr_step(tmp_path: Path):
    """End-to-end CPU smoke test: 2 SFT steps + 1 interleaved RLVR step sharing 1 optimizer & EMA."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    cfg = jsr.JointSftRlvrConfig(
        max_steps=2,
        warmup_steps=1,
        rlvr_warmup_steps=2,
        rlvr_every=1,
        rlvr_loss_scale=0.5,
        rlvr_grad_clip=0.5,
        rlvr_ref_sync_every=2,
        rlvr_nc_frac=0.10,
        milestones=(2,),
    )

    def _sft_batches():
        while True:
            yield torch.randn(4, 16), torch.randint(0, 8, (4,))

    def _rlvr_batches():
        while True:
            yield torch.randn(4, 16), torch.tensor([1.0, -0.5, 0.25, 0.0])

    def _sft_loss(m: nn.Module, _ref: nn.Module, batch):
        x, y = batch
        logits = m(x)
        loss = nn.functional.cross_entropy(logits, y)
        return loss, {"ce": float(loss.detach().item())}

    def _rlvr_loss(m: nn.Module, ref: nn.Module, batch):
        x, adv = batch
        logp = nn.functional.log_softmax(m(x), dim=-1)
        with torch.no_grad():
            ref_logp = nn.functional.log_softmax(ref(x), dim=-1)
        # Surrogate policy-gradient + KL anchor loss (finite, differentiable)
        pg = -(adv.unsqueeze(-1) * logp).mean()
        kl = (logp.exp() * (logp - ref_logp)).sum(dim=-1).mean()
        loss = pg + 0.04 * kl
        return loss, {"kl": float(kl.detach().item())}

    out_dir = tmp_path / "joint_ckpt"
    res = jsr.run_joint_training_loop(
        model,
        ref_model,
        opt,
        _sft_batches(),
        _rlvr_batches(),
        sft_loss_fn=_sft_loss,
        rlvr_loss_fn=_rlvr_loss,
        cfg=cfg,
        out_dir=out_dir,
    )
    assert res["n_sft_steps"] == 2
    assert res["n_rlvr_steps"] == 1
    assert res["n_ref_syncs"] == 1
    assert res["ema_updates"] == 3  # 2 SFT + 1 RLVR
    assert res["history"][0]["ran_rlvr"] is False
    assert res["history"][1]["ran_rlvr"] is True
    assert res["history"][1]["ref_synced"] is True
    assert (out_dir / "step_000002_ema.pt").is_file()
    assert (out_dir / "uni_omr_v2_joint_latest.pt").is_file()

    # Verify extra_struct_guard_bonus returns strictly 0.0 on neg_control
    bonuses = jsr.compute_extra_struct_guard_bonus(
        [["<schema:full>"], ["<schema:full>", "voice-1", "half", "C", "4", "<chord>", "C", "4", "bar"]],
        [True, False],
        weight=0.15,
    )
    assert bonuses[0] == 0.0
    assert bonuses[1] < 0.0


def test_joint_cli_dry_run():
    rc = jsr.main([
        "--dry-run",
        "--max-steps", "6000",
        "--rlvr-every", "10",
        "--ppo-epochs", "2",
        "--clip-low", "0.20",
        "--clip-high", "0.28",
        "--mvsc-zoomed-anchor",
        "--mvsc-zoom-scale", "2.0",
        "--mvsc-anchor-weight", "2.5",
        "--expr-preserve-weight", "0.25",
    ])
    assert rc == 0


def test_rlvr_next_and_zoomed_anchor_wiring():
    """Verify build_rlvr_next_grpo_cfg populates exact GRPOTrainerConfig fields with zero silent drops."""
    cfg = jsr.JointSftRlvrConfig(
        mvsc_zoomed_anchor=True,
        mvsc_zoom_scale=2.25,
        mvsc_anchor_weight=3.0,
    )
    grpo_cfg = jsr.build_rlvr_next_grpo_cfg(cfg)
    assert grpo_cfg.ppo_epochs == 2
    assert grpo_cfg.clip_low == pytest.approx(0.20)
    assert grpo_cfg.clip_high == pytest.approx(0.28)
    assert grpo_cfg.loss_norm == "token"
    assert grpo_cfg.enable_v23_struct_rewards is True
    assert grpo_cfg.dense_prm is True
    assert grpo_cfg.dense_prm_alpha == pytest.approx(0.35)
    assert grpo_cfg.unlabeled_multiview is True
    assert grpo_cfg.unlabeled_compile_gate is True
    assert grpo_cfg.mvsc_zoomed_anchor is True
    assert grpo_cfg.mvsc_zoom_scale == pytest.approx(2.25)
    assert grpo_cfg.mvsc_anchor_weight == pytest.approx(3.0)
    assert grpo_cfg.expr_preserve_weight == pytest.approx(0.25)
    assert cfg.state_token_loss_weight == pytest.approx(2.5)
    assert cfg.sys_y_loss_weight == pytest.approx(0.25)
    assert cfg.struct_token_loss_weight == pytest.approx(3.0)


def test_real_tiny_uniomr_v2_end_to_end_smoke_and_resume(tmp_path: Path):
    """Real end-to-end CPU smoke test on tiny UniOMRv2Net: 2 SFT + 1 RLVR + atomic save + resume to step 3."""
    import json
    from PIL import Image, ImageDraw

    # 1. Create tiny real synthetic manifest (2 pages + valid <schema:full> bekern GT)
    data_dir = tmp_path / "mini_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    bekern_sample = (
        "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    )
    rows = []
    for i in range(2):
        img_p = data_dir / f"page_{i:02d}.png"
        im = Image.new("L", (128, 128), color=250)
        dr = ImageDraw.Draw(im)
        for y in range(24, 52, 6):
            dr.line([(10, y), (118, y)], fill=20, width=1)
        dr.ellipse([(30 + i * 10, 32), (38 + i * 10, 38)], fill=10)
        im.save(img_p)

        bk_p = data_dir / f"page_{i:02d}_s00.txt"
        bk_p.write_text(bekern_sample, encoding="utf-8")
        rows.append(
            {
                "image": str(img_p),
                "bekerns": [str(bk_p)],
                "domain": "printed",
                "bekern_version": "full",
                "capture": "clean",
                "era": "20c_21c",
                "layer_mask": 15,
            }
        )
    # Include 1 neg_control row so rlvr_nc_frac=0.10 satisfies the NC-floor guard
    nc_img_p = data_dir / "page_nc.png"
    Image.new("L", (128, 128), color=245).save(nc_img_p)
    rows.append(
        {
            "image": str(nc_img_p),
            "bekerns": [],
            "domain": "neg_control",
            "capture": "clean",
            "era": "20c_21c",
            "layer_mask": 0,
        }
    )
    manifest_p = data_dir / "mini_manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "tiny_joint_run"

    # 2. Run 2 steps (step 1: SFT, step 2: SFT + RLVR) via real execute_joint_training
    cfg = jsr.JointSftRlvrConfig(
        max_steps=2,
        lr=1e-3,
        warmup_steps=1,
        rlvr_warmup_steps=2,
        rlvr_every=1,
        rlvr_group_size=2,
        rlvr_max_gen_len=24,
        rlvr_loss_scale=0.5,
        rlvr_nc_frac=0.10,
        rlvr_unlabeled_frac=0.0,
        rlvr_ref_sync_every=2,
        rlvr_ppo_epochs=1,
        use_dapo=True,
        use_dense_prm=True,
        use_mvsc=False,
        milestones=(2,),
        log_every=1,
        seed=123,
    )
    grpo_cfg = jsr.build_rlvr_next_grpo_cfg(cfg)
    grpo_cfg.zero_var_skip = False  # ensure RLVR backward always runs even on random tiny init
    grpo_cfg.use_grammar = False    # keep tiny random-init CPU rollout fast (<1s)

    import argparse
    args = argparse.Namespace(
        init_from=None,
        resume_from=None,
        sft_manifest=manifest_p,
        unlabeled_manifest=None,
        out_dir=out_dir,
        preset="tiny",
        device="cpu",
        bf16=False,
        batch_size=1,
        rlvr_batch_size=1,
        max_width=128,
        max_height=128,
        num_workers=0,
        no_augment=True,
        save_every_minutes=0.0001,
    )
    res1 = jsr.execute_joint_training(args, cfg, grpo_cfg)
    assert res1["n_sft_steps"] == 2
    assert res1["n_rlvr_steps"] == 1
    assert res1["n_ref_syncs"] == 1
    assert res1["ema_updates"] == 3
    assert res1["history"][0]["sft_gnorm"] > 0.0
    assert res1["history"][1]["sft_gnorm"] > 0.0
    assert res1["history"][1]["ran_rlvr"] is True
    assert res1["history"][1]["rlvr_gnorm"] > 0.0

    latest_ckpt = out_dir / "uni_omr_v2_joint_latest.pt"
    mile_ckpt = out_dir / "step_000002_ema.pt"
    assert latest_ckpt.is_file()
    assert mile_ckpt.is_file()
    saved = torch.load(str(latest_ckpt), map_location="cpu", weights_only=False)
    assert saved["step"] == 2
    assert "model" in saved and "cfg" in saved and "vocab" in saved
    assert "model_state_dict" in saved and "ema_state_dict" in saved and "optimizer_state_dict" in saved
    assert "model_cfg" in saved

    saved_ema = torch.load(str(mile_ckpt), map_location="cpu", weights_only=False)
    assert "model" in saved_ema and "cfg" in saved_ema and "vocab" in saved_ema
    assert saved_ema["iteration"] == 2
    assert "optimizer_state_dict" not in saved_ema and "optimizer" not in saved_ema
    assert len(saved_ema["vocab"]) == saved_ema["cfg"]["vocab_size"]

    # 3. Resume from atomic latest checkpoint to step 3 via CLI main()
    rc = jsr.main([
        "--execute",
        "--resume-from", str(latest_ckpt),
        "--allow-resume-as-ref",
        "--sft-manifest", str(manifest_p),
        "--out-dir", str(out_dir),
        "--preset", "tiny",
        "--device", "cpu",
        "--batch-size", "1",
        "--rlvr-batch-size", "1",
        "--max-width", "128",
        "--max-height", "128",
        "--no-augment",
        "--max-steps", "3",
        "--warmup-steps", "1",
        "--rlvr-warmup-steps", "2",
        "--rlvr-every", "2",
        "--rlvr-group-size", "2",
        "--rlvr-max-gen-len", "24",
        "--rlvr-unlabeled-frac", "0.0",
        "--milestones", "2,3",
        "--save-every-minutes", "5.0",
        "--log-every", "1",
    ])
    assert rc == 0
    resumed = torch.load(str(latest_ckpt), map_location="cpu", weights_only=False)
    assert resumed["step"] == 3
    assert resumed["n_sft_steps"] == 3
    assert (out_dir / "step_000003_ema.pt").is_file()


def test_joint_cli_stratified_preset_default_and_override(capsys, monkeypatch):
    """Verify --stratified-preset defaults to v12_iter28, accepts explicit overrides, and propagates to sampler."""
    import json

    assert jsr.JointSftRlvrConfig().stratified_preset == "v12_iter28"

    # 1. Default CLI dry-run emits v12_iter28
    rc = jsr.main(["--dry-run"])
    assert rc == 0
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["joint_cfg"]["stratified_preset"] == "v12_iter28"

    # 2. Explicit CLI override emits v11_iter26
    rc2 = jsr.main(["--dry-run", "--stratified-preset", "v11_iter26"])
    assert rc2 == 0
    payload_override = json.loads(capsys.readouterr().out)
    assert payload_override["joint_cfg"]["stratified_preset"] == "v11_iter26"

    # 3. Propagation into ArchivalStratifiedFullPageSampler inside make_sft_batch_iterator
    captured = {}

    class _DummyDataset:
        def __init__(self, rows, **kwargs):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            return self.rows[idx]

    class _DummyStratSampler:
        def __init__(self, rows, *, preset, max_image_repeats=7):
            captured["preset"] = preset
            captured["n_rows"] = len(rows)

        def __iter__(self):
            return iter(range(captured["n_rows"]))

        def __len__(self):
            return captured["n_rows"]

    def _fake_strat_epoch_sampler(s, seed=42):
        captured["seed"] = seed
        return s

    monkeypatch.setattr(tuv2, "UniFullPageDataset", _DummyDataset)
    monkeypatch.setattr(tuv2, "ArchivalStratifiedFullPageSampler", _DummyStratSampler)
    monkeypatch.setattr(tuv2, "_StratifiedEpochSampler", _fake_strat_epoch_sampler)

    dummy_rows = [("img.png", ["bk.txt"], "printed", "clean", "20c_21c", 15)] * 16
    it = jsr.make_sft_batch_iterator(dummy_rows, batch_size=2, stratified_preset="v12_iter28", seed=777)
    # Generator body executes when first iterated, or we can call next() up to DataLoader creation
    # Use a dummy DataLoader to avoid collating dummy_rows
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda ds, **kw: [ds.rows[0]])
    first = next(iter(it))
    assert first == dummy_rows[0]
    assert captured["preset"] == "v12_iter28"
    assert captured["n_rows"] == 16
    assert captured["seed"] == 777


def test_wsd_lr_not_double_scaled_on_resume():
    """Resuming with an already-decayed optimizer pg['lr'] must NOT double-scale WSD LR."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8))
    ref_model = copy.deepcopy(model)
    cfg = jsr.JointSftRlvrConfig(
        max_steps=10,
        lr=1.0e-3,
        warmup_steps=2,
        wsd_decay_frac=0.5,
        min_lr_ratio=0.1,
        rlvr_warmup_steps=100,
        rlvr_every=10,
        milestones=(),
    )
    sched = jsr.JointSftRlvrScheduler(cfg)
    # Simulate resuming at step 7 where saved pg["lr"] was already decayed by mult(6)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr * sched.lr_multiplier(6))
    assert opt.param_groups[0]["lr"] < cfg.lr

    def _sft_batches():
        while True:
            yield torch.randn(2, 8), torch.randint(0, 8, (2,))

    def _sft_loss(m, _r, batch):
        x, y = batch
        loss = nn.functional.cross_entropy(m(x), y)
        return loss, {"ce": loss.detach()}

    seen_lrs = []

    def _sft_loss_record(m, r, batch):
        seen_lrs.append(opt.param_groups[0]["lr"])
        return _sft_loss(m, r, batch)

    jsr.run_joint_training_loop(
        model,
        ref_model,
        opt,
        _sft_batches(),
        iter([]),
        sft_loss_fn=_sft_loss_record,
        rlvr_loss_fn=lambda m, r, b: (torch.zeros(()), {}),
        cfg=cfg,
        start_step=7,
    )
    expected = [cfg.lr * sched.lr_multiplier(s - 1) for s in (8, 9, 10)]
    assert seen_lrs == pytest.approx(expected, rel=1e-6)


def test_zero_var_rlvr_does_not_step_optimizer_or_ema():
    """Zero-variance RLVR steps (even with requires_grad=True zero_loss) must NOT step opt or EMA."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8))
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    cfg = jsr.JointSftRlvrConfig(
        max_steps=2,
        lr=1e-2,
        warmup_steps=1,
        rlvr_warmup_steps=2,
        rlvr_every=1,
        rlvr_ref_sync_every=100,
        milestones=(),
    )

    def _sft_batches():
        while True:
            yield torch.randn(2, 8), torch.randint(0, 8, (2,))

    def _sft_loss(m, _r, batch):
        x, y = batch
        loss = nn.functional.cross_entropy(m(x), y)
        return loss, {"ce": float(loss.detach().item())}

    def _zero_var_rlvr_loss(m, _r, _b):
        p0 = next(m.parameters())
        zero_loss = (p0.reshape(-1)[0] * 0.0).float()
        assert zero_loss.requires_grad is True
        return zero_loss, {
            "skipped_zero_var": True,
            "rewards": torch.tensor([[1.0, 1.0]]),
            "advantages": torch.tensor([[0.0, 0.0]]),
            "scalar_t": torch.tensor(0.5),
        }

    step_calls = {"n": 0}
    orig_step = opt.step

    def _counting_step(*a, **kw):
        step_calls["n"] += 1
        return orig_step(*a, **kw)

    opt.step = _counting_step  # type: ignore[method-assign]

    res = jsr.run_joint_training_loop(
        model,
        ref_model,
        opt,
        _sft_batches(),
        iter([None]),
        sft_loss_fn=_sft_loss,
        rlvr_loss_fn=_zero_var_rlvr_loss,
        cfg=cfg,
    )
    assert res["n_sft_steps"] == 2
    assert res["n_rlvr_steps"] == 0
    assert res["ema_updates"] == 2  # ONLY the 2 SFT steps!
    assert step_calls["n"] == 2
    assert res["history"][1]["ran_rlvr"] is False
    assert res["history"][1]["rlvr_skipped"] == "zero_var"
    # Verify multi-element tensors stripped and 1-element tensor converted to float
    rm = res["history"][1]["rlvr_metrics"]
    assert "rewards" not in rm and "advantages" not in rm
    assert isinstance(rm["scalar_t"], float) and rm["scalar_t"] == pytest.approx(0.5)


def test_build_joint_rlvr_loss_fn_strips_tensors_and_runs_dapo_ppo_epochs(monkeypatch):
    """build_joint_rlvr_loss_fn must strip multi-elem tensors, request cache for ppo_epochs>1, and clear cache."""
    import train_grpo_rlvr as tgr

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8))
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = jsr.JointSftRlvrConfig(
        max_steps=1,
        lr=1e-3,
        warmup_steps=1,
        rlvr_warmup_steps=1,
        rlvr_every=1,
        rlvr_ppo_epochs=2,
        use_dapo=True,
        milestones=(),
    )
    grpo_cfg = jsr.build_rlvr_next_grpo_cfg(cfg)
    assert grpo_cfg.ppo_epochs == 2

    cache_obj = {"dummy_tensor": torch.ones(4, 4)}
    captured = {"return_cache": None, "ppo_ep_calls": 0}

    def _fake_grpo_step(m, r, images, ref_tokens, *, cfg, return_cache=False, **kw):
        captured["return_cache"] = return_cache
        loss = (m(images).sum() * 0.01)
        stats = {
            "skipped_zero_var": False,
            "rewards": torch.ones(1, 4),
            "advantages": torch.zeros(1, 4),
            "eff_advantages": torch.zeros(1, 4, 8),
            "kl_loss": torch.tensor(0.123),
        }
        if return_cache:
            stats["_ppo_cache"] = cache_obj
        return loss, stats

    def _fake_ppo_epoch(m, cache, gcfg, *, amp_dtype=None):
        captured["ppo_ep_calls"] += 1
        assert "dummy_tensor" in cache
        return (m(torch.ones(1, 8)).sum() * 0.01), {"clip_frac": 0.25}

    monkeypatch.setattr(tgr, "grpo_rlvr_step", _fake_grpo_step)
    monkeypatch.setattr(tgr, "compute_ppo_epoch_loss", _fake_ppo_epoch)

    rlvr_fn = jsr.build_joint_rlvr_loss_fn(grpo_cfg, device=torch.device("cpu"))
    res = jsr.run_joint_training_loop(
        model,
        ref_model,
        opt,
        iter([(torch.randn(2, 8), torch.randint(0, 8, (2,)))]),
        iter([{"images": torch.ones(1, 8), "ref_tokens": [[]]}]),
        sft_loss_fn=lambda m, r, b: (nn.functional.cross_entropy(m(b[0]), b[1]), {}),
        rlvr_loss_fn=rlvr_fn,
        cfg=cfg,
        grpo_cfg=grpo_cfg,
    )
    assert captured["return_cache"] is True
    assert captured["ppo_ep_calls"] == 1
    assert len(cache_obj) == 0  # cleared after PPO epoch!
    rec = res["history"][0]
    assert rec["ran_rlvr"] is True
    assert rec["rlvr_ppo_epochs_run"] == 2
    rm = rec["rlvr_metrics"]
    for forbidden in ("rewards", "advantages", "eff_advantages", "_ppo_cache"):
        assert forbidden not in rm
    assert isinstance(rm["kl_loss"], float) and rm["kl_loss"] == pytest.approx(0.123, rel=1e-4)
    # Verify UnifiedEMAShadow stays on CPU
    ema = jsr.UnifiedEMAShadow(model)
    assert all(t.device.type == "cpu" for t in ema.shadow.values())


def test_make_rlvr_batch_iterator_honors_nc_frac(tmp_path: Path):
    """make_rlvr_batch_iterator must sample neg_control rows at ~nc_frac."""
    from PIL import Image

    img_p = tmp_path / "p.png"
    Image.new("L", (32, 32), color=255).save(img_p)
    bk_p = tmp_path / "p.txt"
    bk_p.write_text("<schema:full> <staff-def> clef-G-2 quarter C 4 bar", encoding="utf-8")

    labeled_rows = [
        (img_p, [bk_p], "printed", "clean", 15),
        (img_p, [], "neg_control", "clean", 0),
    ]
    it = iter(
        jsr.make_rlvr_batch_iterator(
            labeled_rows,
            batch_size=1,
            nc_frac=0.50,
            max_width=32,
            max_height=32,
            seed=42,
            use_curriculum=False,
        )
    )
    n_nc = sum(1 for _ in range(100) if next(it)["ref_tokens"][0] == [])
    assert 35 <= n_nc <= 65


def test_reconstruct_v2_config_reads_cfg_key_and_casts_lists_to_tuples(tmp_path: Path):
    """_reconstruct_v2_config must read ckpt['cfg'] and cast list-serialized tuple fields."""
    ckpt_p = tmp_path / "eval_ckpt.pt"
    torch.save(
        {
            "cfg": {
                "d_model": 192,
                "backbone_channels": [32, 64, 128, 192],
                "backbone_blocks": [1, 1, 2, 1],
                "bekern_full": True,
            }
        },
        str(ckpt_p),
    )
    cfg = jsr._reconstruct_v2_config(ckpt_p, preset="tiny")
    assert cfg.d_model == 192
    assert cfg.backbone_channels == (32, 64, 128, 192)
    assert isinstance(cfg.backbone_channels, tuple)
    assert cfg.backbone_blocks == (1, 1, 2, 1)
    assert isinstance(cfg.backbone_blocks, tuple)


def test_make_rlvr_batch_iterator_rejects_missing_nc_rows(tmp_path: Path):
    """make_rlvr_batch_iterator must raise ValueError when nc_frac >= 0.05 and no neg_control rows exist."""
    from PIL import Image

    img_p = tmp_path / "p.png"
    Image.new("L", (32, 32), color=255).save(img_p)
    bk_p = tmp_path / "p.txt"
    bk_p.write_text("<schema:full> <staff-def> clef-G-2 quarter C 4 bar", encoding="utf-8")

    labeled_rows = [(img_p, [bk_p], "printed", "clean", 15)]
    with pytest.raises(ValueError, match="neg_control"):
        next(
            iter(
                jsr.make_rlvr_batch_iterator(
                    labeled_rows,
                    batch_size=1,
                    nc_frac=0.10,
                    max_width=32,
                    max_height=32,
                    use_curriculum=False,
                )
            )
        )


def test_check_bekern_rust_compile_bekern_full_fallback_and_sentinel(tmp_path: Path, monkeypatch):
    """Python fallback in check_bekern_rust_compile must pass use_bekern_full=True and cache absent bin."""
    import train_grpo_rlvr as tgr

    missing_bin = tmp_path / "nonexistent_assembly_serialize"
    bf_tokens = [
        "<schema:full>", "clef-G-2", "key+0", "time-4-4",
        "quarter", "C", "4", "<chord>", "quarter", "E", "4",
        "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    assert tgr.check_bekern_rust_compile(bf_tokens, bin_path=missing_bin) is True

    # Verify _UNSET sentinel caches None when no binary exists
    monkeypatch.setattr(tgr, "_RUST_ASSEM_BIN_CACHE", tgr._UNSET)
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    assert tgr._find_assembly_serialize_bin() is None
    assert tgr._RUST_ASSEM_BIN_CACHE is None


def test_policy_ema_latest_ema_step_guard_and_music_lm_not_implemented(tmp_path: Path):
    """PolicyEMA must reject mismatched latest_ema.pt step; music_lm_ckpt must raise NotImplementedError."""
    import train_grpo_rlvr as tgr
    from uni_omr_v2 import UniOMRv2Net

    model = nn.Sequential(nn.Linear(4, 4))
    ema = tgr.PolicyEMA(model, decay=0.99)
    ckpt_p = tmp_path / "step_000100.pt"
    ckpt_p.write_bytes(b"")
    latest_ema_p = tmp_path / "latest_ema.pt"
    torch.save({"step": 250, "model": model.state_dict(), "ema_updates": 250}, str(latest_ema_p))

    # Mismatched step must NOT restore stale latest_ema.pt
    assert ema.try_load_from_resume(ckpt_p, expected_step=100) is None
    # Matching step restores cleanly
    assert ema.try_load_from_resume(ckpt_p, expected_step=250) == latest_ema_p

    # make_frozen_reference strips aux/MTP heads while keeping sys_count_head
    tiny_cfg = tuv2.uni_omr_v2_tiny()
    v2_model = UniOMRv2Net(tiny_cfg)
    ref_m = tgr.make_frozen_reference(v2_model)
    assert len(ref_m.mtp_heads) == 0
    assert ref_m.sys_y_head is None
    assert ref_m.stroke_hog_head is None
    assert ref_m.sys_count_head is not None

    # music_lm_ckpt raises NotImplementedError in grpo_rlvr_step
    with pytest.raises(NotImplementedError, match="music_lm"):
        tgr.grpo_rlvr_step(
            v2_model,
            ref_m,
            torch.zeros(1, 3, 64, 64),
            [[]],
            cfg=tgr.GRPOTrainerConfig(music_lm_ckpt="dummy.pt"),
        )
