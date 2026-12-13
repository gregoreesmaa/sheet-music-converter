"""CPU-only unit tests for ``train_uni_v2.py`` (Iter-11 UniOMR v2 training & Hybrid KD)."""

from __future__ import annotations

import os

# Force strict CPU-only execution (never touch GPU while training runs).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from uni_omr import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    GPUEmaShadow,
    PAD_ID,
    SYS_ID,
    VOCAB_SIZE,
    UniOMRConfig,
    UniOMRNet,
    eval_dataset,
)
from uni_omr_v2 import QATInt4ControllerV2, UniOMRv2Net  # noqa: E402
from train_uni_v2 import (  # noqa: E402
    ArchivalStratifiedFullPageSampler,
    TopKTeacherCache,
    atomic_save_v2_latest,
    build_arg_parser,
    build_optimizer_v2,
    build_state_token_weights,
    build_v2_config,
    classify_fullpage_bucket_v2,
    compute_generalized_jsd_loss,
    compute_logit_z_loss,
    compute_sparse_topk_jsd_loss,
    ensure_v2_best_checkpoints,
    eval_dataset_v2,
    extract_topk_from_logits,
    forward_and_loss_v2,
    generate_mtp_speculative_v2,
    kd_alpha_for_step,
    load_v1_teacher,
    load_v2_checkpoint,
    partition_muon_adamw_params,
    run_train_v2,
    split_fullpage_train_val_with_hw,
)


def _make_tiny_v2(grad_checkpoint: bool = True) -> UniOMRv2Net:
    cfg = build_v2_config("tiny", grad_checkpoint=grad_checkpoint, dropout=0.0)
    return UniOMRv2Net(cfg)


def _make_tiny_v1_teacher() -> UniOMRNet:
    cfg = UniOMRConfig(
        d_model=64,
        n_enc_layers=1,
        n_dec_layers=1,
        n_heads=4,
        ffn_mult=2.0,
        dropout=0.0,
        backbone_stride=16,
        use_uv_aux=False,
        mtp_k=1,
    )
    teacher = UniOMRNet(cfg)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _make_dummy_batch(batch_size: int = 2, h: int = 64, w: int = 96, seq_len: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(123)
    images = torch.rand((batch_size, 3, h, w), generator=g, dtype=torch.float32)
    seq = torch.randint(0, PAD_ID, (batch_size, seq_len), generator=g, dtype=torch.long)
    seq[:, 0] = BOS_ID
    seq[:, seq_len // 2] = SYS_ID
    seq[:, -2] = EOS_ID
    seq[:, -1] = PAD_ID
    return images, seq


class TestTrainUniV2(unittest.TestCase):
    def test_1_supervised_hog_online_v1_kd_2steps(self) -> None:
        """2-step supervised + Sobel-HOG + online v1->v2 Generalized JSD KD."""
        torch.manual_seed(7)
        student = _make_tiny_v2(grad_checkpoint=True)
        student.train()
        teacher = _make_tiny_v1_teacher()

        teacher_snap = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        student_snap_before = student.lm_head.weight.detach().clone()

        opt = build_optimizer_v2(student, optimizer_name="adamw", lr=1e-3, device_type="cpu")
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=16)

        for step in range(1, 3):
            opt.zero_grad(set_to_none=True)
            losses, _ = forward_and_loss_v2(
                student,
                images,
                seq,
                teacher_v1=teacher,
                kd_alpha=0.35,
                kd_beta=0.5,
                kd_temp=2.0,
                cass_prob=0.25 if step == 2 else 0.0,
                stroke_hog_weight=0.15,
                use_bf16=False,
                device=torch.device("cpu"),
            )
            for name in ("loss", "ce_loss", "mtp_loss", "saliency_loss", "stroke_hog_loss", "kd_loss"):
                val = losses[name]
                self.assertTrue(torch.isfinite(val).item(), f"Non-finite {name} at step {step}: {val}")
                self.assertGreater(float(val.item()), 0.0, f"Expected positive {name} at step {step}")

            losses["loss"].backward()

            nonzero_grads = sum(
                1 for p in student.parameters()
                if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            )
            self.assertGreater(nonzero_grads, 10, "Expected nonzero gradients across student params")

            opt.step()

        # Student updated; frozen v1 teacher completely untouched.
        self.assertFalse(
            torch.allclose(student_snap_before, student.lm_head.weight.detach()),
            "Student weights did not update after 2 steps",
        )
        for k, v in teacher.state_dict().items():
            self.assertTrue(torch.equal(v, teacher_snap[k]), f"Frozen teacher param {k} mutated!")
        for name, p in teacher.named_parameters():
            self.assertIsNone(p.grad, f"Frozen teacher param {name} unexpectedly accumulated grad")

    def test_2_topk_teacher_cache_roundtrip_and_sparse_jsd(self) -> None:
        """TopKTeacherCache write & read roundtrip + sparse Top-8 JSD loss & shape parity."""
        torch.manual_seed(11)
        teacher = _make_tiny_v1_teacher()
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()

        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)
        tgt_in = seq[:, :-1]
        tgt_out = seq[:, 1:]
        T = tgt_out.shape[1]
        K = 8

        with torch.no_grad():
            t_logits = teacher(images, tgt_in, return_aux=False, return_mtp=False)["logits"]
        vals_b, idx_b = extract_topk_from_logits(t_logits, k=K)
        expected_idx_dtype = np.uint8 if VOCAB_SIZE <= 256 else np.int16
        self.assertEqual(vals_b.dtype, np.float16)
        self.assertEqual(idx_b.dtype, expected_idx_dtype)
        self.assertEqual(vals_b.shape, (2, T, K))
        self.assertEqual(idx_b.shape, (2, T, K))

        with tempfile.TemporaryDirectory() as td:
            records = [
                ("sample_a", vals_b[0], idx_b[0]),
                ("sample_b", vals_b[1, : T - 2], idx_b[1, : T - 2]),
            ]
            cache = TopKTeacherCache.write(td, records, k=K, vocab_size=VOCAB_SIZE, teacher_ckpt="dummy_v1.pt")
            try:
                self.assertEqual(len(cache), 2)
                self.assertTrue(cache.has("sample_a"))
                self.assertTrue(cache.has("sample_b"))

                # Exact roundtrip parity
                rv0, ri0 = cache.get("sample_a")
                self.assertEqual(rv0.dtype, np.float16)
                self.assertEqual(ri0.dtype, expected_idx_dtype)
                self.assertTrue(np.array_equal(rv0, vals_b[0]))
                self.assertTrue(np.array_equal(ri0, idx_b[0]))

                rv1, ri1 = cache.get("sample_b")
                self.assertEqual(rv1.shape, (T - 2, K))
                self.assertTrue(np.array_equal(rv1, vals_b[1, : T - 2]))
                self.assertTrue(np.array_equal(ri1, idx_b[1, : T - 2]))

                # Batch fetch + sparse Top-8 JSD loss
                b_vals, b_idx, b_mask, n_hits = cache.get_batch(
                    ["sample_a", "sample_b"], seq_len=T, device=torch.device("cpu")
                )
                self.assertEqual(n_hits, 2)
                self.assertEqual(tuple(b_vals.shape), (2, T, K))
                self.assertEqual(tuple(b_idx.shape), (2, T, K))
                self.assertEqual(tuple(b_mask.shape), (2, T))
                self.assertTrue(bool(b_mask[0].all()))
                self.assertTrue(bool(b_mask[1, : T - 2].all()))
                self.assertFalse(bool(b_mask[1, T - 2 :].any()))

                s_out = student(images, tgt_in, return_aux=False, return_mtp=False)
                s_logits = s_out["logits"]
                kd_loss = compute_sparse_topk_jsd_loss(
                    s_logits, b_vals, b_idx, tgt_out, beta=0.5, temp=2.0, valid_mask=b_mask
                )
                self.assertTrue(torch.isfinite(kd_loss).item(), f"Non-finite sparse JSD: {kd_loss}")
                self.assertGreater(float(kd_loss.item()), 0.0)
                kd_loss.backward()
                self.assertIsNotNone(student.lm_head.weight.grad)
                self.assertGreater(float(student.lm_head.weight.grad.abs().sum().item()), 0.0)
            finally:
                cache.close()

    def test_3_muon_adamw_param_partition(self) -> None:
        """Verify 2D Transformer weights -> Muon, 4D convs/1D norms/embeddings/aux -> AdamW, 0 dropped/duped."""
        student = _make_tiny_v2(grad_checkpoint=False)
        muon_named, adamw_named = partition_muon_adamw_params(student)

        muon_ids = [id(p) for _, p in muon_named]
        adamw_ids = [id(p) for _, p in adamw_named]
        all_trainable_ids = [id(p) for p in student.parameters() if p.requires_grad]

        # 0 dropped, 0 duplicated
        self.assertEqual(len(muon_ids) + len(adamw_ids), len(all_trainable_ids))
        self.assertEqual(len(set(muon_ids) & set(adamw_ids)), 0)
        self.assertEqual(set(muon_ids) | set(adamw_ids), set(all_trainable_ids))
        self.assertGreater(len(muon_named), 0)
        self.assertGreater(len(adamw_named), 0)

        muon_name_set = {n for n, _ in muon_named}
        adamw_name_set = {n for n, _ in adamw_named}

        # Every Muon param must be 2D and inside Transformer blocks
        for name, p in muon_named:
            self.assertEqual(p.ndim, 2, f"Muon param {name} is not 2D (ndim={p.ndim})")
            self.assertFalse(name.startswith("backbone."), f"Backbone param {name} wrongly in Muon")
            self.assertNotEqual(name, "tok_emb.weight")
            self.assertNotEqual(name, "lm_head.weight")

        # Spot-check expected routing
        self.assertIn("encoder.axial_layers.0.row_attn.qkv_proj.weight", muon_name_set)
        self.assertIn("encoder.global_layers.0.ffn.w_gate_up.weight", muon_name_set)
        self.assertIn("dec_layers.0.self_attn.q_proj.weight", muon_name_set)

        self.assertIn("backbone.stage1.down.0.weight", adamw_name_set)
        self.assertIn("tok_emb.weight", adamw_name_set)
        self.assertIn("lm_head.weight", adamw_name_set)
        self.assertIn("dec_norm.weight", adamw_name_set)
        self.assertIn("stroke_hog_head.net.0.weight", adamw_name_set)

        # CPU fallback defaults to AdamW; explicit allow_cpu_muon builds Muon+AdamW cleanly
        opt_cpu = build_optimizer_v2(student, optimizer_name="muon", lr=3e-4, device_type="cpu")
        self.assertEqual(opt_cpu.mode, "adamw")

        opt_muon = build_optimizer_v2(
            student, optimizer_name="muon", lr=3e-4, device_type="cpu", allow_cpu_muon=True
        )
        self.assertEqual(opt_muon.mode, "muon+adamw")
        self.assertEqual(len(opt_muon.muon_param_names), len(muon_named))
        self.assertEqual(len(opt_muon.adamw_param_names), len(adamw_named))

    def test_4_atomic_autosave_and_reload(self) -> None:
        """Atomic 5-min autosave writes uni_omr_v2_latest.pt + uni_omr_v2_ema_latest.pt and reloads cleanly."""
        torch.manual_seed(19)
        student = _make_tiny_v2(grad_checkpoint=False)
        gpu_ema = GPUEmaShadow(student, decay=0.997, update_every=1)
        qat_ctrl = QATInt4ControllerV2(student, block_size=32, enabled=True)

        # Mutate student weights and update EMA so student != ema
        with torch.no_grad():
            student.lm_head.weight.add_(0.25)
        gpu_ema.update(student, step=1)
        qat_ctrl.refresh_cache()
        qat_ctrl.detach()

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            latest_p, ema_p = atomic_save_v2_latest(
                out_dir,
                student,
                student.cfg,
                step=42,
                best_val_ser=0.123,
                gpu_ema=gpu_ema,
                best_ema_ser=0.111,
            )
            self.assertTrue(latest_p.is_file())
            self.assertIsNotNone(ema_p)
            assert ema_p is not None
            self.assertTrue(ema_p.is_file())
            self.assertEqual(latest_p.name, "uni_omr_v2_latest.pt")
            self.assertEqual(ema_p.name, "uni_omr_v2_ema_latest.pt")
            # No leftover .tmp files
            self.assertEqual(list(out_dir.glob("*.tmp")), [])

            # Reload full latest checkpoint
            reloaded = _make_tiny_v2(grad_checkpoint=False)
            info_full = load_v2_checkpoint(reloaded, latest_p, encoder_only=False)
            self.assertEqual(len(info_full["missing_keys"]), 0)
            self.assertEqual(len(info_full["unexpected_keys"]), 0)
            for k, v in student.state_dict().items():
                self.assertTrue(torch.equal(v, reloaded.state_dict()[k]), f"Latest mismatch on {k}")

            # Reload EMA checkpoint
            reloaded_ema = _make_tiny_v2(grad_checkpoint=False)
            info_ema = load_v2_checkpoint(reloaded_ema, ema_p, encoder_only=False)
            self.assertEqual(len(info_ema["missing_keys"]), 0)
            for k, v in gpu_ema.cpu_state_dict().items():
                self.assertTrue(torch.equal(v, reloaded_ema.state_dict()[k]), f"EMA mismatch on {k}")

            # Verify --init-encoder-from loads only backbone.* + encoder.*
            enc_target = _make_tiny_v2(grad_checkpoint=False)
            dec_before = enc_target.lm_head.weight.detach().clone()
            info_enc = load_v2_checkpoint(enc_target, latest_p, encoder_only=True)
            self.assertGreater(info_enc["loaded_count"], 0)
            self.assertTrue(torch.equal(enc_target.lm_head.weight.detach(), dec_before))
            self.assertTrue(
                torch.equal(
                    enc_target.backbone.stage1.down[0].weight.detach(),
                    student.backbone.stage1.down[0].weight.detach(),
                )
            )

        # Verify KD cosine annealing over last 25% of steps
        self.assertAlmostEqual(kd_alpha_for_step(500, 1000, 0.35, 0.25), 0.35, places=6)
        self.assertAlmostEqual(kd_alpha_for_step(750, 1000, 0.35, 0.25), 0.35, places=6)
        self.assertAlmostEqual(kd_alpha_for_step(875, 1000, 0.35, 0.25), 0.175, places=6)
        self.assertAlmostEqual(kd_alpha_for_step(1000, 1000, 0.35, 0.25), 0.0, places=6)

    def test_5_teacher_kd_inference_mode_and_zero_alpha_skip(self) -> None:
        """Online v1 teacher runs in inference_mode when kd_alpha>0 and is skipped when kd_alpha<=0."""
        torch.manual_seed(29)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()
        teacher = _make_tiny_v1_teacher()
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)

        call_log: list[bool] = []
        orig_forward = teacher.forward

        def _spy_forward(*args, **kwargs):
            call_log.append(torch.is_inference_mode_enabled())
            return orig_forward(*args, **kwargs)

        teacher.forward = _spy_forward  # type: ignore[method-assign]

        # 1) kd_alpha == 0.0 -> teacher forward must be skipped completely.
        losses_zero, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            teacher_v1=teacher,
            kd_alpha=0.0,
            use_bf16=False,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(call_log), 0, "Teacher forward should be skipped when kd_alpha <= 0")
        self.assertEqual(float(losses_zero["kd_loss"].item()), 0.0)

        # 2) kd_alpha > 0.0 -> teacher runs under torch.inference_mode() and backward succeeds.
        student.zero_grad(set_to_none=True)
        losses_kd, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            teacher_v1=teacher,
            kd_alpha=0.35,
            use_bf16=False,
            device=torch.device("cpu"),
        )
        self.assertEqual(call_log, [True], "Teacher forward must run under torch.inference_mode()")
        self.assertGreater(float(losses_kd["kd_loss"].item()), 0.0)
        losses_kd["loss"].backward()
        self.assertIsNotNone(student.lm_head.weight.grad)

    def test_6_handoff_best_checkpoints_and_deferred_history_flush(self) -> None:
        """run_train_v2 flushes deferred loss history and always guarantees uni_omr_v2_ema_best.pt."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            parser = build_arg_parser()
            args = parser.parse_args([
                "--preset", "tiny",
                "--device", "cpu",
                "--no-bf16",
                "--steps", "3",
                "--batch-size", "2",
                "--grad-accum", "2",
                "--seq-len", "16",
                "--log-every", "10",
                "--eval-every", "0",
                "--gpu-ema-decay", "0.99",
                "--gpu-ema-every", "1",
                "--out-dir", str(out_dir),
            ])
            res = run_train_v2(args)
            self.assertEqual(len(res["history"]), 3)
            for idx, row in enumerate(res["history"], start=1):
                self.assertEqual(row["step"], idx)
                self.assertGreater(row["loss"], 0.0)

            for fname in (
                "uni_omr_v2_latest.pt",
                "uni_omr_v2_ema_latest.pt",
                "uni_omr_v2_best.pt",
                "uni_omr_v2_ema_best.pt",
                "train_log.json",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing expected handoff file: {fname}")

            # Verify ensure_v2_best_checkpoints never overwrites an existing ema_best.pt.
            marker_ckpt = torch.load(str(out_dir / "uni_omr_v2_ema_best.pt"), map_location="cpu", weights_only=True)
            marker_ckpt["step"] = 999
            torch.save(marker_ckpt, str(out_dir / "uni_omr_v2_ema_best.pt"))

            student = _make_tiny_v2(grad_checkpoint=False)
            ensure_v2_best_checkpoints(out_dir, student, student.cfg, step=1234)
            reloaded = torch.load(str(out_dir / "uni_omr_v2_ema_best.pt"), map_location="cpu", weights_only=True)
            self.assertEqual(reloaded["step"], 999, "Existing uni_omr_v2_ema_best.pt must not be overwritten")

    def test_7_generalized_jsd_parity_and_grad(self) -> None:
        """Analytic _GeneralizedJSDAutograd matches reference forward & backward < 1e-5 across betas & dtypes."""
        import math
        import torch.nn.functional as F

        def _ref_jsd(s_log: torch.Tensor, t_log: torch.Tensor, tgt: torch.Tensor, beta: float, temp: float) -> torch.Tensor:
            tau = float(max(1e-4, temp))
            b = float(max(0.0, min(1.0, beta)))
            log_ps = F.log_softmax(s_log.float() / tau, dim=-1)
            log_pt = F.log_softmax(t_log.detach().float() / tau, dim=-1)
            ps = log_ps.exp()
            pt = log_pt.exp()
            if b <= 1e-6:
                per_tok = (ps * (log_ps - log_pt)).sum(dim=-1)
            elif b >= 1.0 - 1e-6:
                per_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
            else:
                log_m = torch.logaddexp(math.log(b) + log_pt, math.log(1.0 - b) + log_ps)
                per_tok = b * (pt * (log_pt - log_m)).sum(dim=-1) + (1.0 - b) * (ps * (log_ps - log_m)).sum(dim=-1)
            valid = (tgt != PAD_ID).float()
            return ((per_tok * valid).sum() / valid.sum().clamp(min=1.0) * (tau * tau)).to(s_log.dtype)

        g = torch.Generator().manual_seed(77)
        s_base = torch.randn((2, 12, VOCAB_SIZE), generator=g, dtype=torch.float32)
        t_base = torch.randn((2, 12, VOCAB_SIZE), generator=g, dtype=torch.float32)
        targets = torch.randint(0, PAD_ID, (2, 12), generator=g, dtype=torch.long)
        targets[:, -3:] = PAD_ID

        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            for temp in (1.0, 2.0):
                s_ref = s_base.clone().requires_grad_(True)
                s_opt = s_base.clone().requires_grad_(True)
                # Also verify inference_mode teacher tensor works directly without .clone()
                with torch.inference_mode():
                    t_inf = t_base.clone()
                l_ref = _ref_jsd(s_ref, t_base, targets, beta=beta, temp=temp)
                l_opt = compute_generalized_jsd_loss(s_opt, t_inf, targets, beta=beta, temp=temp)
                self.assertLess(
                    abs(float(l_ref.item()) - float(l_opt.item())),
                    1e-5,
                    f"Forward JSD mismatch at beta={beta}, temp={temp}: {l_ref.item()} vs {l_opt.item()}",
                )
                l_ref.backward()
                l_opt.backward()
                assert s_ref.grad is not None and s_opt.grad is not None
                max_gdiff = float((s_ref.grad - s_opt.grad).abs().max().item())
                self.assertLess(
                    max_gdiff,
                    1e-5,
                    f"Backward JSD grad mismatch at beta={beta}, temp={temp}: max_diff={max_gdiff}",
                )

        # Edge case: all targets == PAD_ID -> zero loss & zero grad
        all_pad = torch.full((2, 12), PAD_ID, dtype=torch.long)
        s_pad = s_base.clone().requires_grad_(True)
        l_pad = compute_generalized_jsd_loss(s_pad, t_base, all_pad, beta=0.5, temp=2.0)
        self.assertEqual(float(l_pad.item()), 0.0)
        l_pad.backward()
        assert s_pad.grad is not None
        self.assertEqual(float(s_pad.grad.abs().max().item()), 0.0)

        # BF16 logits safety
        s_bf16 = s_base.to(torch.bfloat16).requires_grad_(True)
        t_bf16 = t_base.to(torch.bfloat16)
        l_bf16 = compute_generalized_jsd_loss(s_bf16, t_bf16, targets, beta=0.5, temp=2.0)
        self.assertEqual(l_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(l_bf16).item())
        l_bf16.backward()
        assert s_bf16.grad is not None
        self.assertEqual(s_bf16.grad.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(s_bf16.grad).all().item())

    def test_8_mtp_speculative_decode_exact_parity_and_eval_v2(self) -> None:
        """generate_mtp_speculative_v2 and eval_dataset_v2 are bit-identical to model.generate()."""
        torch.manual_seed(101)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.eval()

        # Verify bit-identical tokens for B=1 and B=3 (including different max_len values).
        for bs, max_len in ((1, 20), (3, 19), (2, 1)):
            images, _ = _make_dummy_batch(batch_size=bs, h=64, w=96, seq_len=16)
            seq_ref, info_ref = student.generate(images, max_len=max_len, return_info=True)
            seq_mtp, info_mtp = generate_mtp_speculative_v2(student, images, max_len=max_len, return_info=True)
            self.assertTrue(
                torch.equal(seq_ref, seq_mtp),
                f"MTP speculative mismatch for B={bs}, max_len={max_len}:\nref={seq_ref}\nmtp={seq_mtp}",
            )
            self.assertEqual(info_ref["n_out"], info_mtp["n_out"])

        # Verify mid-batch EOS_ID termination produces exact same length & PAD masking as generate().
        with torch.no_grad():
            # Bias lm_head toward EOS_ID so at least one sequence terminates early.
            orig_lm = student.lm_head.weight.clone()
            student.lm_head.weight[EOS_ID].add_(5.0)
            images_eos, _ = _make_dummy_batch(batch_size=3, h=64, w=96, seq_len=16)
            seq_ref_eos = student.generate(images_eos, max_len=16, return_info=False)
            seq_mtp_eos = generate_mtp_speculative_v2(student, images_eos, max_len=16, return_info=False)
            student.lm_head.weight.copy_(orig_lm)
        self.assertTrue(
            torch.equal(seq_ref_eos, seq_mtp_eos),
            f"MTP speculative EOS mismatch:\nref={seq_ref_eos}\nmtp={seq_mtp_eos}",
        )

        # Verify eval_dataset_v2 matches eval_dataset metrics identically.
        images, seqs = _make_dummy_batch(batch_size=4, h=64, w=96, seq_len=14)
        samples = [
            {
                "image": (images[i] * 255.0).to(torch.uint8),
                "seq": seqs[i],
                "sample_id": f"val_{i}",
                "kind": "strip",
            }
            for i in range(4)
        ]
        m_ref = eval_dataset(student, samples, device=torch.device("cpu"), max_len=16, batch_size=2, use_bf16=False)  # type: ignore[arg-type]
        m_v2 = eval_dataset_v2(student, samples, device=torch.device("cpu"), max_len=16, batch_size=2, use_bf16=False)
        for key in ("n_samples", "ser", "mean_sample_ser", "token_f1", "sys_count_exact", "total_edits", "total_ref_tokens", "total_pred_tokens"):
            self.assertEqual(m_ref[key], m_v2[key], f"eval_dataset_v2 mismatch on {key}: {m_ref[key]} vs {m_v2[key]}")

    def test_9_teacher_bf16_cast_and_cpu_fp32_safety(self) -> None:
        """load_v1_teacher stays FP32 on CPU even with use_bf16=True; forward_and_loss_v2 supports BF16 teacher."""
        torch.manual_seed(131)
        teacher = _make_tiny_v1_teacher()
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)

        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "teacher_v1.pt"
            torch.save({"config": asdict(teacher.cfg), "model": teacher.state_dict()}, str(ckpt_p))
            loaded_cpu = load_v1_teacher(ckpt_p, device=torch.device("cpu"), use_bf16=True)
            self.assertEqual(
                next(loaded_cpu.parameters()).dtype,
                torch.float32,
                "CPU teacher must remain float32 even when use_bf16=True",
            )

        # Simulate CUDA BF16 teacher weights and verify forward_and_loss_v2 + backward work cleanly.
        teacher_bf16 = teacher.to(dtype=torch.bfloat16)
        losses, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            teacher_v1=teacher_bf16,
            kd_alpha=0.35,
            kd_beta=0.5,
            kd_temp=2.0,
            use_bf16=False,
            device=torch.device("cpu"),
        )
        self.assertTrue(torch.isfinite(losses["kd_loss"]).item())
        self.assertGreater(float(losses["kd_loss"].item()), 0.0)
        losses["loss"].backward()
        self.assertIsNotNone(student.lm_head.weight.grad)

    def test_10_teacher_ce_gated_kd_and_hw_scale(self) -> None:
        """Teacher-CE gating masks high-CE teacher tokens accurately; kd_hw_scale skips HW teacher forward."""
        import math
        import torch.nn.functional as F

        torch.manual_seed(201)
        B, T, V = 2, 10, VOCAB_SIZE
        targets = torch.randint(0, PAD_ID, (B, T), dtype=torch.long)
        targets[:, -2:] = PAD_ID  # 8 non-PAD tokens per row = 16 total

        s_base = torch.randn((B, T, V), dtype=torch.float32)
        t_base = torch.zeros((B, T, V), dtype=torch.float32)
        # First 4 tokens per row: teacher is confident & right (CE << 1.0)
        # Next 4 tokens per row: teacher is confident & wrong (CE >> 1.0)
        for b in range(B):
            for pos in range(4):
                t_base[b, pos, targets[b, pos]] = 10.0
            for pos in range(4, 8):
                wrong_tok = (int(targets[b, pos].item()) + 1) % PAD_ID
                t_base[b, pos, wrong_tok] = 10.0

        ce_cap = 1.0
        s_opt = s_base.clone().requires_grad_(True)
        loss_opt, gate_frac = compute_generalized_jsd_loss(
            s_opt, t_base, targets, beta=0.5, temp=2.0, teacher_ce_cap=ce_cap, return_gate_frac=True
        )
        self.assertAlmostEqual(float(gate_frac.item()), 0.5, places=6)

        # Reference PyTorch implementation with F.cross_entropy mask
        s_ref = s_base.clone().requires_grad_(True)
        t_ce = F.cross_entropy(
            t_base.reshape(-1, V), targets.reshape(-1), reduction="none", ignore_index=PAD_ID
        ).reshape(B, T)
        ref_mask = ((targets != PAD_ID) & (t_ce <= ce_cap)).float()
        tau = 2.0
        log_ps = F.log_softmax(s_ref / tau, dim=-1)
        log_pt = F.log_softmax(t_base / tau, dim=-1)
        log_m = torch.logaddexp(math.log(0.5) + log_pt, math.log(0.5) + log_ps)
        per_tok = 0.5 * (log_pt.exp() * (log_pt - log_m)).sum(-1) + 0.5 * (log_ps.exp() * (log_ps - log_m)).sum(-1)
        loss_ref = ((per_tok * ref_mask).sum() / ref_mask.sum().clamp(min=1.0)) * (tau * tau)

        self.assertLess(abs(float(loss_opt.item()) - float(loss_ref.item())), 1e-5)
        loss_opt.backward()
        loss_ref.backward()
        assert s_opt.grad is not None and s_ref.grad is not None
        self.assertLess(float((s_opt.grad - s_ref.grad).abs().max().item()), 1e-5)
        # Gated-out tokens (pos 4..7) and PAD tokens (pos 8..9) must receive exact 0 gradient
        self.assertEqual(float(s_opt.grad[:, 4:, :].abs().max().item()), 0.0)
        self.assertGreater(float(s_opt.grad[:, :4, :].abs().max().item()), 0.0)

        # Extreme cap where 0 tokens pass -> 0 loss, 0 grad, 0 gate_frac, finite
        s_zero = s_base.clone().requires_grad_(True)
        l_zero, gf_zero = compute_generalized_jsd_loss(
            s_zero, t_base, targets, beta=0.5, temp=2.0, teacher_ce_cap=1e-6, return_gate_frac=True
        )
        self.assertEqual(float(gf_zero.item()), 0.0)
        self.assertEqual(float(l_zero.item()), 0.0)
        l_zero.backward()
        assert s_zero.grad is not None
        self.assertEqual(float(s_zero.grad.abs().max().item()), 0.0)

        # Sparse Top-K CE gating parity
        vals_k, idx_k = torch.topk(t_base, k=8, dim=-1)
        idx_k_dtype = torch.uint8 if VOCAB_SIZE <= 256 else torch.int16
        l_sp, gf_sp = compute_sparse_topk_jsd_loss(
            s_base.clone().requires_grad_(True),
            vals_k.to(torch.float16),
            idx_k.to(idx_k_dtype),
            targets,
            beta=0.5,
            temp=2.0,
            teacher_ce_cap=ce_cap,
            return_gate_frac=True,
        )
        self.assertAlmostEqual(float(gf_sp.item()), 0.5, places=6)
        self.assertTrue(torch.isfinite(l_sp).item())
        self.assertGreater(float(l_sp.item()), 0.0)

        # kd_hw_scale == 0.0 skips teacher forward completely on hw_strip and HW sample_ids
        student = _make_tiny_v2(grad_checkpoint=False)
        teacher = _make_tiny_v1_teacher()
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)
        calls: list[int] = []
        orig_fwd = teacher.forward

        def _spy(*a, **kw):
            calls.append(1)
            return orig_fwd(*a, **kw)

        teacher.forward = _spy  # type: ignore[method-assign]
        losses_hw, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            teacher_v1=teacher,
            kd_alpha=0.35,
            kd_teacher_ce_cap=1.5,
            kd_hw_scale=0.0,
            kind="hw_strip",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped when kd_hw_scale=0.0 on hw_strip")
        self.assertEqual(float(losses_hw["kd_loss"].item()), 0.0)

        losses_hw_fp, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            teacher_v1=teacher,
            sample_ids=["debussy_p1", "real_hw_p2"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped when all fullpage sample_ids are HW and kd_hw_scale=0")
        self.assertEqual(float(losses_hw_fp["kd_loss"].item()), 0.0)

    def test_11_explicit_strip_grad_accum_and_strip_loss_logging(self) -> None:
        """--strip-grad-accum overrides legacy collapsed formula and strip steps are logged in window."""
        import contextlib
        import io

        parser = build_arg_parser()

        # Legacy auto mode (strip_grad_accum=0): (bs=1 * ga=4) // strip_bs=8 -> 1
        args_auto = parser.parse_args([
            "--preset", "tiny",
            "--device", "cpu",
            "--no-bf16",
            "--steps", "2",
            "--batch-size", "1",
            "--grad-accum", "4",
            "--strip-batch-size", "8",
            "--strip-grad-accum", "0",
            "--seq-len", "12",
            "--eval-every", "0",
            "--gpu-ema-decay", "0.0",
        ])
        res_auto = run_train_v2(args_auto)
        self.assertEqual(res_auto["strip_grad_accum"], 1)

        # Explicit --strip-grad-accum 4 with mixed curriculum & log_every=4
        buf = io.StringIO()
        args_exp = parser.parse_args([
            "--preset", "tiny",
            "--device", "cpu",
            "--no-bf16",
            "--curriculum", "mixed",
            "--steps", "4",
            "--batch-size", "1",
            "--grad-accum", "2",
            "--strip-batch-size", "2",
            "--strip-grad-accum", "3",
            "--seq-len", "12",
            "--log-every", "4",
            "--eval-every", "0",
            "--gpu-ema-decay", "0.0",
        ])
        with contextlib.redirect_stdout(buf):
            res_exp = run_train_v2(args_exp)
        out_txt = buf.getvalue()
        self.assertEqual(res_exp["strip_grad_accum"], 3)
        self.assertIn("strip_grad_accum=3", out_txt)
        self.assertIn("strip_loss=", out_txt, f"Expected strip_loss summary in periodic log, got:\n{out_txt}")

    def test_12_skip_dead_aux_head_forwards(self) -> None:
        """sys_y_head and staff_seg_head do not execute when their targets are None or weights are 0."""
        torch.manual_seed(203)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)

        assert student.sys_y_head is not None
        assert student.staff_seg_head is not None
        assert student.sys_count_head is not None

        counts = {"sys_y": 0, "staff_seg": 0, "sys_count": 0}
        orig_sys_y = student.sys_y_head.forward
        orig_staff_seg = student.staff_seg_head.forward
        orig_sys_count = student.sys_count_head.forward

        def _spy_sys_y(*a, **kw):
            counts["sys_y"] += 1
            return orig_sys_y(*a, **kw)

        def _spy_staff_seg(*a, **kw):
            counts["staff_seg"] += 1
            return orig_staff_seg(*a, **kw)

        def _spy_sys_count(*a, **kw):
            counts["sys_count"] += 1
            return orig_sys_count(*a, **kw)

        student.sys_y_head.forward = _spy_sys_y  # type: ignore[method-assign]
        student.staff_seg_head.forward = _spy_staff_seg  # type: ignore[method-assign]
        student.sys_count_head.forward = _spy_sys_count  # type: ignore[method-assign]

        # 1) Default training call (sys_y_target=None, staff_seg_target=None) -> both skipped!
        losses, out = forward_and_loss_v2(
            student,
            images,
            seq,
            cass_prob=0.0,
            device=torch.device("cpu"),
        )
        self.assertEqual(counts["sys_y"], 0, "Dead sys_y_head should not run when sys_y_target is None")
        self.assertEqual(counts["staff_seg"], 0, "Dead staff_seg_head should not run when staff_seg_target is None")
        self.assertEqual(counts["sys_count"], 1, "Active sys_count_head should run")
        self.assertIsNone(out["sys_y_pred"])
        self.assertIsNone(out["staff_seg_logits"])
        # Submodules must be restored cleanly in state_dict
        self.assertIsNotNone(student.sys_y_head)
        self.assertIsNotNone(student.staff_seg_head)
        self.assertTrue(any(k.startswith("sys_y_head.") for k in student.state_dict()))
        self.assertTrue(any(k.startswith("staff_seg_head.") for k in student.state_dict()))

        # 2) CASS branch also skips dead aux heads
        losses_cass, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            cass_prob=0.5,
            device=torch.device("cpu"),
        )
        self.assertEqual(counts["sys_y"], 0)
        self.assertEqual(counts["staff_seg"], 0)
        self.assertEqual(counts["sys_count"], 2)
        self.assertTrue(torch.isfinite(losses_cass["loss"]).item())

        # 3) When targets ARE provided, both heads execute and produce positive losses
        B, T = seq.shape[0], seq.shape[1] - 1
        sys_y_tgt = torch.rand((B, T), dtype=torch.float32)
        staff_seg_tgt = torch.randint(0, 2, (B, 1, 16, 24), dtype=torch.float32)
        losses_act, out_act = forward_and_loss_v2(
            student,
            images,
            seq,
            sys_y_target=sys_y_tgt,
            staff_seg_target=staff_seg_tgt,
            device=torch.device("cpu"),
        )
        self.assertEqual(counts["sys_y"], 1)
        self.assertEqual(counts["staff_seg"], 1)
        self.assertIsNotNone(out_act["sys_y_pred"])
        self.assertIsNotNone(out_act["staff_seg_logits"])
        self.assertGreater(float(losses_act["sys_y_loss"].item()), 0.0)
        self.assertGreater(float(losses_act["staff_seg_loss"].item()), 0.0)

        # 4) CLI --no-use-sys-y-aux / --no-use-staff-seg-aux flags
        parser = build_arg_parser()
        args = parser.parse_args(["--no-use-sys-y-aux", "--no-use-staff-seg-aux", "--no-use-sys-count-aux"])
        self.assertFalse(args.use_sys_y_aux)
        self.assertFalse(args.use_staff_seg_aux)
        self.assertFalse(args.use_sys_count_aux)

    def test_13_archival_hw_stratified_sampler_and_hw_val_split(self) -> None:
        """ArchivalStratifiedFullPageSampler splits archival vs stitched real_hw; HW val split has zero piece leak."""
        import random

        pairs = []
        # 40 legacy printed, 30 multi-renderer, 10 rare, 20 synth_hw, 20 stitched real_hw, 10 archival real_hw
        for i in range(40):
            pairs.append((Path(f"D:/tmp/printed/piece_leg_{i}_p1.png"), [Path(f"b_leg_{i}.bekern")], "printed"))
        for i in range(30):
            pairs.append((Path(f"D:/tmp/verovio/piece_ver_{i}_p1.png"), [Path(f"b_ver_{i}.bekern")], "multi_renderer_printed"))
        for i in range(10):
            pairs.append((Path(f"D:/tmp/rare/piece_c-8vb_{i}_p1.png"), [Path(f"b_rare_{i}.bekern")], "rare_printed"))
        for i in range(20):
            pairs.append((Path(f"D:/tmp/hw-sim-v05/piece_shw_{i}_p1.png"), [Path(f"b_shw_{i}.bekern")], "synth_hw"))
        for i in range(20):
            pairs.append((
                Path(f"D:/tmp/uni-synth-1s2s-pages/real_hw/rhw_2s_hw_debussy_st_{i}-1.png"),
                [Path(f"b_rhw_st_{i}.bekern")],
                "real_hw",
            ))
        for i in range(10):
            pairs.append((
                Path(f"D:/tmp/debussy-omr/train_pages/12148_btv1b5500{i:04d}_f{i}.png"),
                [Path(f"b_rhw_arch_{i}.bekern")],
                "real_hw",
            ))

        # Classification check
        self.assertEqual(
            classify_fullpage_bucket_v2(pairs[-1][0], "real_hw", split_archival_hw=True),
            "real_hw_archival",
        )
        self.assertEqual(
            classify_fullpage_bucket_v2(pairs[-15][0], "real_hw", split_archival_hw=True),
            "real_hw_stitched",
        )
        self.assertEqual(
            classify_fullpage_bucket_v2(pairs[-1][0], "real_hw", split_archival_hw=False),
            "real_hw",
        )

        # Sampler gives real_hw_archival ~10% of epoch steps (in [0.08, 0.12])
        sampler = ArchivalStratifiedFullPageSampler(pairs, epoch_size=1000)
        counts = sampler.bucket_counts()
        self.assertEqual(counts["real_hw_archival"], 10)
        self.assertEqual(counts["real_hw_stitched"], 20)
        epoch_idxs = sampler.sample_epoch(random.Random(42))
        self.assertEqual(len(epoch_idxs), 1000)
        arch_hits = sum(
            1 for idx in epoch_idxs
            if classify_fullpage_bucket_v2(pairs[idx][0], pairs[idx][2], split_archival_hw=True) == "real_hw_archival"
        )
        stitched_hits = sum(
            1 for idx in epoch_idxs
            if classify_fullpage_bucket_v2(pairs[idx][0], pairs[idx][2], split_archival_hw=True) == "real_hw_stitched"
        )
        self.assertGreaterEqual(arch_hits / 1000.0, 0.08)
        self.assertLessEqual(arch_hits / 1000.0, 0.12)
        self.assertGreaterEqual(stitched_hits / 1000.0, 0.04)

        # Validation split with val_real_hw_count > 0 reserves real_hw without piece overlap
        fp_tr, fp_va, fp_hw_va = split_fullpage_train_val_with_hw(
            pairs, val_count=8, val_real_hw_count=4, seed=42
        )
        self.assertGreater(len(fp_hw_va), 0)
        self.assertGreater(len(fp_va), 0)
        self.assertGreater(len(fp_tr), 0)
        for item in fp_hw_va:
            self.assertEqual(item[2], "real_hw")
        import data as _data
        tr_keys = {_data.piece_key(p[0].stem) for p in fp_tr}
        va_keys = {_data.piece_key(p[0].stem) for p in fp_va}
        hw_va_keys = {_data.piece_key(p[0].stem) for p in fp_hw_va}
        self.assertEqual(len(tr_keys & hw_va_keys), 0, "real_hw val piece leaked into train")
        self.assertEqual(len(tr_keys & va_keys), 0, "val piece leaked into train")

        # Backward compat: val_real_hw_count=0 returns empty fp_hw_va
        _, _, fp_hw_empty = split_fullpage_train_val_with_hw(pairs, val_count=8, val_real_hw_count=0, seed=42)
        self.assertEqual(fp_hw_empty, [])

    def test_14_no_decay_1d_and_configurable_grad_clip(self) -> None:
        """--no-decay-1d routes 1D/0D norms, biases, and embeddings to weight_decay=0.0; --grad-clip works."""
        student = _make_tiny_v2(grad_checkpoint=False)
        all_trainable = {id(p): (n, p) for n, p in student.named_parameters() if p.requires_grad}

        # 1) Muon + AdamW with no_decay_1d=True
        opt_m = build_optimizer_v2(
            student,
            optimizer_name="muon",
            lr=3e-4,
            weight_decay=0.01,
            device_type="cpu",
            allow_cpu_muon=True,
            no_decay_1d=True,
        )
        self.assertEqual(opt_m.mode, "muon+adamw")
        self.assertIn("tok_emb.weight", opt_m.no_decay_param_names)
        self.assertIn("dec_norm.weight", opt_m.no_decay_param_names)
        self.assertNotIn("lm_head.weight", opt_m.no_decay_param_names)
        self.assertNotIn("backbone.stage1.down.0.weight", opt_m.no_decay_param_names)

        # Verify Muon keeps only 2D Transformer weights with decoupled wd=0.03 and AdamW has 2 groups (0.01 & 0.0)
        muon_opt, _ = opt_m._opts[0]
        adamw_opt, _ = opt_m._opts[1]
        self.assertEqual(len(muon_opt.param_groups), 1)
        self.assertAlmostEqual(muon_opt.param_groups[0]["weight_decay"], 0.03)
        for p in muon_opt.param_groups[0]["params"]:
            self.assertEqual(p.ndim, 2)

        self.assertEqual(len(adamw_opt.param_groups), 2)
        wds = {pg["weight_decay"]: pg["params"] for pg in adamw_opt.param_groups}
        self.assertIn(0.01, wds)
        self.assertIn(0.0, wds)

        # Every param in no_decay group must be ndim<2 or embed/bias; none in decay group
        for p in wds[0.0]:
            name, _ = all_trainable[id(p)]
            self.assertTrue(
                p.ndim < 2
                or p.squeeze().ndim < 2
                or "emb" in name.lower()
                or "register_tokens" in name.lower()
                or "bg_queries" in name.lower()
                or "mask_emb" in name.lower()
                or name.lower().endswith(".bias"),
                f"Unexpected param in no_decay group: {name} (ndim={p.ndim})",
            )
        for p in wds[0.01]:
            name, _ = all_trainable[id(p)]
            self.assertGreaterEqual(p.ndim, 2, f"1D/0D param {name} wrongly placed in decay group")
            self.assertNotIn("tok_emb", name.lower())

        # Zero dropped / zero duplicated params across Muon + AdamW groups
        seen_ids = [id(p) for opt_i, _ in opt_m._opts for pg in opt_i.param_groups for p in pg["params"]]
        self.assertEqual(len(seen_ids), len(all_trainable))
        self.assertEqual(set(seen_ids), set(all_trainable.keys()))

        # 2) Pure AdamW with no_decay_1d=True
        opt_a = build_optimizer_v2(
            student,
            optimizer_name="adamw",
            lr=3e-4,
            weight_decay=0.02,
            device_type="cpu",
            no_decay_1d=True,
        )
        self.assertEqual(opt_a.mode, "adamw")
        self.assertEqual(len(opt_a._opts[0][0].param_groups), 2)
        seen_a = [id(p) for pg in opt_a._opts[0][0].param_groups for p in pg["params"]]
        self.assertEqual(len(seen_a), len(all_trainable))
        self.assertEqual(set(seen_a), set(all_trainable.keys()))

        # 3) CLI defaults & end-to-end run with --no-decay-1d --grad-clip 0.5
        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertTrue(default_args.no_decay_1d)
        self.assertEqual(default_args.grad_clip, 2.0)
        self.assertEqual(default_args.muon_grad_clip, 1.0)
        self.assertEqual(default_args.adamw_beta2, 0.98)
        self.assertEqual(default_args.muon_weight_decay, 0.03)
        self.assertEqual(default_args.kd_teacher_ce_cap, 0.0)
        self.assertEqual(default_args.kd_hw_scale, 1.0)
        self.assertEqual(default_args.strip_grad_accum, 0)
        self.assertFalse(default_args.split_archival_hw)
        self.assertEqual(default_args.val_real_hw_count, 0)

        args = parser.parse_args([
            "--preset", "tiny",
            "--device", "cpu",
            "--no-bf16",
            "--steps", "2",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--seq-len", "12",
            "--no-decay-1d",
            "--grad-clip", "0.5",
            "--eval-every", "0",
            "--gpu-ema-decay", "0.0",
        ])
        res = run_train_v2(args)
        self.assertEqual(len(res["history"]), 2)
        self.assertGreater(res["history"][-1]["loss"], 0.0)

    def test_15_rism_fda_adain_cli_and_dataset_wiring(self) -> None:
        """i13-05 RISM FDA/Color-AdaIN CLI flags have safe 0.0 defaults and wire cleanly into training datasets."""
        from PIL import Image

        parser = build_arg_parser()

        # 1) Safe backward-compatible defaults
        default_args = parser.parse_args([])
        self.assertEqual(default_args.rism_style_dir, "")
        self.assertEqual(default_args.rism_fda_prob, 0.0)
        self.assertEqual(default_args.rism_adain_prob, 0.0)
        self.assertAlmostEqual(default_args.rism_fda_beta, 0.02, places=6)

        # 2) Explicit CLI flag parsing + 2-step CPU training smoke with temp strips & RISM style dir
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            st_dir = td_path / "strips"
            rism_dir = td_path / "rism_hw"
            st_dir.mkdir()
            rism_dir.mkdir()

            bek_txt = "clef-G-2\nquarter\nC\n4\nbar\n"
            for i in range(4):
                arr = np.full((64, 128, 3), 248, dtype=np.uint8)
                arr[20:44, 12:116, :] = 20
                Image.fromarray(arr, mode="RGB").save(st_dir / f"piece{i}_p1_s0.png")
                (st_dir / f"piece{i}_p1_s0-bekern.txt").write_text(bek_txt, encoding="utf-8")

            for i in range(3):
                ref = np.full((96, 96, 3), (210, 180, 130), dtype=np.uint8)
                ref[20:76:14, 10:86, :] = (90, 72, 50)
                Image.fromarray(ref, mode="RGB").save(rism_dir / f"rism_{i}.png")

            args = parser.parse_args([
                "--preset", "tiny",
                "--device", "cpu",
                "--no-bf16",
                "--curriculum", "strip",
                "--strip-dirs", str(st_dir),
                "--strip-height", "64",
                "--max-strip-width", "128",
                "--max-seq-len", "32",
                "--augment",
                "--aug-prob", "1.0",
                "--rism-style-dir", str(rism_dir),
                "--rism-fda-prob", "0.5",
                "--rism-adain-prob", "0.5",
                "--rism-fda-beta", "0.02",
                "--steps", "2",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--val-count", "1",
                "--eval-every", "0",
                "--prefetch-threads", "0",
                "--gpu-ema-decay", "0.0",
            ])
            self.assertEqual(args.rism_style_dir, str(rism_dir))
            self.assertAlmostEqual(args.rism_fda_prob, 0.5, places=6)
            self.assertAlmostEqual(args.rism_adain_prob, 0.5, places=6)
            self.assertAlmostEqual(args.rism_fda_beta, 0.02, places=6)

            res = run_train_v2(args)
            self.assertEqual(len(res["history"]), 2)
            self.assertGreater(res["history"][-1]["loss"], 0.0)

    def test_16_kd_hw_scale_domains_and_per_sample_mixed_batch(self) -> None:
        """kd_hw_scale=0.0 skips KD on real_hw/hw domains & hwsim stems, keeps printed KD, and handles mixed B>1."""
        import math
        import torch.nn.functional as F

        torch.manual_seed(301)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()
        teacher = _make_tiny_v1_teacher()
        images_1, seq_1 = _make_dummy_batch(batch_size=1, h=64, w=96, seq_len=14)
        images_2, seq_2 = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)

        calls: list[int] = []
        orig_fwd = teacher.forward

        def _spy(*a, **kw):
            calls.append(1)
            return orig_fwd(*a, **kw)

        teacher.forward = _spy  # type: ignore[method-assign]

        # 1) real_hw archival stem (12148_btv1b108604041_f6) with domains=["real_hw"] -> eff_kd_alpha == 0.0
        losses_arch, _ = forward_and_loss_v2(
            student,
            images_1,
            seq_1,
            teacher_v1=teacher,
            sample_ids=["12148_btv1b108604041_f6"],
            domains=["real_hw"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped for domains=['real_hw']")
        self.assertEqual(float(losses_arch["kd_loss"].item()), 0.0)

        # 2) synth_hw stem (hwsim_03965) with domains=["hw"] -> eff_kd_alpha == 0.0
        losses_hwsim, _ = forward_and_loss_v2(
            student,
            images_1,
            seq_1,
            teacher_v1=teacher,
            sample_ids=["hwsim_03965"],
            domains=["hw"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped for domains=['hw'] / hwsim stem")
        self.assertEqual(float(losses_hwsim["kd_loss"].item()), 0.0)

        # 3) Legacy caller without domains still catches hwsim_03965 via _HW_SAMPLE_ID_MARKERS
        losses_hwsim_nodom, _ = forward_and_loss_v2(
            student,
            images_1,
            seq_1,
            teacher_v1=teacher,
            sample_ids=["hwsim_03965"],
            domains=None,
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped for hwsim stem even when domains=None")
        self.assertEqual(float(losses_hwsim_nodom["kd_loss"].item()), 0.0)

        # 4) real_hw_archival + real_hw_stitched domains with opaque stems -> skipped
        losses_subdom, _ = forward_and_loss_v2(
            student,
            images_2,
            seq_2,
            teacher_v1=teacher,
            sample_ids=["opaque_a", "opaque_b"],
            domains=["real_hw_archival", "real_hw_stitched"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 0, "Teacher forward must be skipped for real_hw_archival/stitched")
        self.assertEqual(float(losses_subdom["kd_loss"].item()), 0.0)

        # 5) Printed sample keeps full KD
        losses_pr, _ = forward_and_loss_v2(
            student,
            images_1,
            seq_1,
            teacher_v1=teacher,
            sample_ids=["piece_001"],
            domains=["printed"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 1, "Teacher forward must run for domains=['printed']")
        self.assertGreater(float(losses_pr["kd_loss"].item()), 0.0)

        # 6) Mixed B=2 batch (printed + real_hw) with kd_hw_scale=0.0: exact per-sample weighting
        g = torch.Generator().manual_seed(307)
        s_base = torch.randn((2, 10, VOCAB_SIZE), generator=g, dtype=torch.float32)
        t_base = torch.randn((2, 10, VOCAB_SIZE), generator=g, dtype=torch.float32)
        targets = torch.randint(0, PAD_ID, (2, 10), generator=g, dtype=torch.long)
        targets[:, -2:] = PAD_ID
        sw = torch.tensor([1.0, 0.0], dtype=torch.float32)

        for beta in (0.0, 0.5, 1.0):
            s_opt = s_base.clone().requires_grad_(True)
            l_opt = compute_generalized_jsd_loss(
                s_opt, t_base, targets, beta=beta, temp=2.0, sample_weights=sw
            )
            self.assertGreater(float(l_opt.item()), 0.0)
            l_opt.backward()
            assert s_opt.grad is not None
            # Row 1 (HW, weight=0.0) must receive exact 0 gradient; Row 0 (printed, weight=1.0) nonzero
            self.assertEqual(float(s_opt.grad[1].abs().max().item()), 0.0)
            self.assertGreater(float(s_opt.grad[0].abs().max().item()), 0.0)

            # Reference parity check
            s_ref = s_base.clone().requires_grad_(True)
            tau = 2.0
            log_ps = F.log_softmax(s_ref / tau, dim=-1)
            log_pt = F.log_softmax(t_base / tau, dim=-1)
            ps, pt = log_ps.exp(), log_pt.exp()
            if beta <= 1e-6:
                per_tok = (ps * (log_ps - log_pt)).sum(-1)
            elif beta >= 1.0 - 1e-6:
                per_tok = (pt * (log_pt - log_ps)).sum(-1)
            else:
                log_m = torch.logaddexp(math.log(beta) + log_pt, math.log(1.0 - beta) + log_ps)
                per_tok = beta * (pt * (log_pt - log_m)).sum(-1) + (1.0 - beta) * (ps * (log_ps - log_m)).sum(-1)
            valid = (targets != PAD_ID).float()
            l_ref = ((per_tok * valid * sw.unsqueeze(1)).sum() / valid.sum().clamp(min=1.0)) * (tau * tau)
            self.assertLess(abs(float(l_opt.item()) - float(l_ref.item())), 1e-5)
            l_ref.backward()
            assert s_ref.grad is not None
            self.assertLess(float((s_opt.grad - s_ref.grad).abs().max().item()), 1e-5)

        # Sparse Top-K per-sample weighting
        vals_k, idx_k = torch.topk(t_base, k=8, dim=-1)
        s_sp = s_base.clone().requires_grad_(True)
        l_sp = compute_sparse_topk_jsd_loss(
            s_sp, vals_k.to(torch.float16), idx_k.to(torch.uint8), targets, beta=0.5, temp=2.0, sample_weights=sw
        )
        self.assertGreater(float(l_sp.item()), 0.0)
        l_sp.backward()
        assert s_sp.grad is not None
        self.assertEqual(float(s_sp.grad[1].abs().max().item()), 0.0)
        self.assertGreater(float(s_sp.grad[0].abs().max().item()), 0.0)

        # End-to-end forward_and_loss_v2 on mixed B=2 batch
        student.zero_grad(set_to_none=True)
        losses_mix, _ = forward_and_loss_v2(
            student,
            images_2,
            seq_2,
            teacher_v1=teacher,
            sample_ids=["piece_001", "12148_btv1b108604041_f6"],
            domains=["printed", "real_hw"],
            kd_alpha=0.35,
            kd_hw_scale=0.0,
            kind="fullpage",
            device=torch.device("cpu"),
        )
        self.assertEqual(len(calls), 2, "Mixed batch must still run teacher for printed row")
        self.assertTrue(torch.isfinite(losses_mix["kd_loss"]).item())
        self.assertGreater(float(losses_mix["kd_loss"].item()), 0.0)
        losses_mix["loss"].backward()
        self.assertIsNotNone(student.lm_head.weight.grad)

    def test_17_state_token_loss_weight(self) -> None:
        """--state-token-loss-weight upweights time-*/key*/clef-*/tuplet-start-* CE while 1.0 is bit-identical."""
        import data as _data

        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertAlmostEqual(default_args.state_token_loss_weight, 2.5, places=6)
        parsed = parser.parse_args(["--state-token-loss-weight", "2.5"])
        self.assertAlmostEqual(parsed.state_token_loss_weight, 2.5, places=6)

        # Weight vector inspection
        w = build_state_token_weights(VOCAB_SIZE, 2.5, device=torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(tuple(w.shape), (VOCAB_SIZE,))
        for tok in ("time-3-2", "clef-C-3", "key-2", "tuplet-start-3-2"):
            tid = _data.TOKEN_TO_ID[tok]
            self.assertAlmostEqual(float(w[tid].item()), 2.5, places=6, msg=f"Expected 2.5 on {tok}")
        for tok in ("quarter", "C", "4", "bar"):
            tid = _data.TOKEN_TO_ID[tok]
            self.assertAlmostEqual(float(w[tid].item()), 1.0, places=6, msg=f"Expected 1.0 on {tok}")
        self.assertAlmostEqual(float(w[PAD_ID].item()), 1.0, places=6)

        # Default 1.0 is bit-identical to unweighted path
        torch.manual_seed(401)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.eval()  # deterministic forward (no dropout/mixstyle noise)
        images, _ = _make_dummy_batch(batch_size=1, h=64, w=96, seq_len=12)

        state_toks = ["time-3-2", "clef-C-3", "key-2", "tuplet-start-3-2"]
        note_toks = ["quarter", "C", "4", "bar", "quarter", "D"]
        seq_ids = [BOS_ID] + [_data.TOKEN_TO_ID[t] for t in state_toks + note_toks] + [EOS_ID]
        seq = torch.tensor([seq_ids], dtype=torch.long)

        # Bias lm_head so note_toks have positive logits and state_toks have negative logits
        # (ensuring state tokens have strictly higher per-token CE than note tokens).
        state_ids = [_data.TOKEN_TO_ID[t] for t in state_toks]
        note_ids = [_data.TOKEN_TO_ID[t] for t in note_toks]
        with torch.no_grad():
            student.lm_head.weight.zero_()
            for tid in note_ids:
                student.lm_head.weight[tid].fill_(0.5)
            for tid in state_ids:
                student.lm_head.weight[tid].fill_(-0.5)
            probe_logits = student(images, seq[:, :-1], return_aux=False, return_mtp=False)["logits"]
            if float(probe_logits[0, 0, state_ids[0]].item()) > float(probe_logits[0, 0, note_ids[0]].item()):
                student.lm_head.weight.neg_()

        l_default, _ = forward_and_loss_v2(
            student, images, seq, label_smoothing=0.05, device=torch.device("cpu")
        )
        l_one, _ = forward_and_loss_v2(
            student, images, seq, label_smoothing=0.05, state_token_loss_weight=1.0, device=torch.device("cpu")
        )
        self.assertTrue(torch.equal(l_default["ce_loss"], l_one["ce_loss"]))
        self.assertTrue(torch.equal(l_default["loss"], l_one["loss"]))

        # state_token_loss_weight=2.5 increases CE loss on high-error state targets, matches F.cross_entropy(weight=w),
        # and backprops cleanly.
        student.zero_grad(set_to_none=True)
        l_weighted, out_w = forward_and_loss_v2(
            student, images, seq, label_smoothing=0.05, state_token_loss_weight=2.5, device=torch.device("cpu")
        )
        ref_w_ce = torch.nn.functional.cross_entropy(
            out_w["logits"].reshape(-1, VOCAB_SIZE),
            seq[:, 1:].reshape(-1),
            weight=w,
            ignore_index=PAD_ID,
            label_smoothing=0.05,
        )
        self.assertLess(abs(float(l_weighted["ce_loss"].item()) - float(ref_w_ce.item())), 1e-6)
        self.assertGreater(
            float(l_weighted["ce_loss"].item()),
            float(l_one["ce_loss"].item()),
            "Upweighting high-error state tokens must increase CE loss",
        )
        self.assertGreater(float(l_weighted["loss"].item()), float(l_one["loss"].item()))
        l_weighted["loss"].backward()
        assert student.lm_head.weight.grad is not None
        self.assertTrue(torch.isfinite(student.lm_head.weight.grad).all().item())

        # End-to-end 2-step dry-run with --state-token-loss-weight 2.5
        args_run = parser.parse_args([
            "--preset", "tiny",
            "--device", "cpu",
            "--no-bf16",
            "--steps", "2",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--seq-len", "12",
            "--state-token-loss-weight", "2.5",
            "--eval-every", "0",
            "--gpu-ema-decay", "0.0",
        ])
        res = run_train_v2(args_run)
        self.assertEqual(len(res["history"]), 2)
        self.assertGreater(res["history"][-1]["loss"], 0.0)

    def test_logit_z_loss_finite_positive_masked_and_cli(self) -> None:
        """Logit z-loss is finite, positive, BF16-safe, strictly masked over valid labels, and wired to CLI."""
        parser = build_arg_parser()
        args_def = parser.parse_args([])
        self.assertAlmostEqual(float(args_def.logit_z_loss_weight), 1e-4, places=12)
        args_set = parser.parse_args(["--logit-z-loss-weight", "1e-4"])
        self.assertAlmostEqual(float(args_set.logit_z_loss_weight), 1e-4, places=12)

        # Direct unit test: masked positions (-100 and ignore_index) must contribute 0 value and 0 grad.
        logits = torch.tensor(
            [
                [[1.0, 2.0, 3.0], [100.0, 100.0, 100.0], [-50.0, 50.0, 80.0]],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        labels = torch.tensor([[1, -100, PAD_ID]], dtype=torch.long)
        z_val = compute_logit_z_loss(logits, labels, ignore_index=PAD_ID)
        expected = float((torch.logsumexp(logits[0, 0].detach().float(), dim=-1) ** 2).item())
        self.assertTrue(torch.isfinite(z_val).item())
        self.assertGreater(float(z_val.item()), 0.0)
        self.assertAlmostEqual(float(z_val.item()), expected, places=5)
        z_val.backward()
        assert logits.grad is not None
        self.assertGreater(float(logits.grad[0, 0].abs().sum().item()), 0.0)
        self.assertEqual(float(logits.grad[0, 1].abs().sum().item()), 0.0)
        self.assertEqual(float(logits.grad[0, 2].abs().sum().item()), 0.0)

        # BF16-safe on large logits and exact 0.0 when all labels are masked
        bf_logits = torch.full((1, 2, 4), 20.0, dtype=torch.bfloat16)
        z_bf = compute_logit_z_loss(bf_logits, torch.tensor([[0, -100]], dtype=torch.long))
        self.assertTrue(torch.isfinite(z_bf).item())
        self.assertGreater(float(z_bf.item()), 0.0)
        z_empty = compute_logit_z_loss(bf_logits, torch.tensor([[-100, PAD_ID]], dtype=torch.long), ignore_index=PAD_ID)
        self.assertEqual(float(z_empty.item()), 0.0)

        # End-to-end forward_and_loss_v2 wiring (fixed seed per call for exact parity)
        torch.manual_seed(42)
        student = _make_tiny_v2(grad_checkpoint=False)
        student.train()
        images, seq = _make_dummy_batch(batch_size=2, h=64, w=96, seq_len=14)
        torch.manual_seed(99)
        l_base, _ = forward_and_loss_v2(
            student, images, seq, logit_z_loss_weight=0.0, device=torch.device("cpu")
        )
        self.assertNotIn("logit_z_loss", l_base)

        student.zero_grad(set_to_none=True)
        w_z = 1e-4
        torch.manual_seed(99)
        l_z, _ = forward_and_loss_v2(
            student, images, seq, logit_z_loss_weight=w_z, device=torch.device("cpu")
        )
        self.assertIn("logit_z_loss", l_z)
        self.assertTrue(torch.isfinite(l_z["logit_z_loss"]).item())
        self.assertGreater(float(l_z["logit_z_loss"].item()), 0.0)
        self.assertAlmostEqual(
            float(l_z["loss"].item()) - float(l_base["loss"].item()),
            w_z * float(l_z["logit_z_loss"].item()),
            places=5,
        )
        l_z["loss"].backward()
        assert student.lm_head.weight.grad is not None
        self.assertTrue(torch.isfinite(student.lm_head.weight.grad).all().item())

    def test_pos2d_lr_scale_param_group_ratio_and_schedule(self) -> None:
        """--pos2d-lr-scale scales encoder.pos2d_proj LR cleanly across init & set_lr without changing default 1.0."""
        parser = build_arg_parser()
        args_def = parser.parse_args([])
        self.assertEqual(float(args_def.pos2d_lr_scale), 1.0)
        args_set = parser.parse_args(["--pos2d-lr-scale", "0.25"])
        self.assertAlmostEqual(float(args_set.pos2d_lr_scale), 0.25, places=12)

        student = _make_tiny_v2(grad_checkpoint=False)
        pos2d_param_ids = {
            id(p) for n, p in student.named_parameters() if p.requires_grad and "pos2d_proj" in n
        }
        self.assertGreater(len(pos2d_param_ids), 0, "Expected encoder.pos2d_proj params in tiny v2 model")
        all_trainable_ids = {id(p) for p in student.parameters() if p.requires_grad}

        # Default pos2d_lr_scale=1.0 preserves single AdamW param group when no_decay_1d=False
        opt_def = build_optimizer_v2(student, optimizer_name="adamw", lr=4e-4, device_type="cpu", no_decay_1d=False)
        self.assertEqual(len(opt_def.optimizers[0].param_groups), 1)

        # Scaled pos2d_lr_scale=0.25 in both adamw and muon+adamw (with no_decay_1d=True)
        for opt_name, allow_muon, no_decay in (
            ("adamw", False, False),
            ("muon", True, True),
        ):
            base_lr = 4e-4
            scale = 0.25
            opt = build_optimizer_v2(
                student,
                optimizer_name=opt_name,
                lr=base_lr,
                muon_lr=8e-4,
                device_type="cpu",
                allow_cpu_muon=allow_muon,
                no_decay_1d=no_decay,
                pos2d_lr_scale=scale,
            )
            # Zero dropped, zero duplicated params across all optimizers/groups
            seen_ids: list[int] = []
            adamw_opt = opt.optimizers[-1]
            pos2d_lrs: list[float] = []
            reg_lrs: list[float] = []
            for sub_opt in opt.optimizers:
                for pg in sub_opt.param_groups:
                    ids_in_pg = [id(p) for p in pg["params"]]
                    seen_ids.extend(ids_in_pg)
            for pg in adamw_opt.param_groups:
                ids_in_pg = {id(p) for p in pg["params"]}
                if ids_in_pg & pos2d_param_ids:
                    self.assertTrue(
                        ids_in_pg.issubset(pos2d_param_ids),
                        "pos2d_proj param group must not mix with non-pos2d params",
                    )
                    pos2d_lrs.append(float(pg["lr"]))
                else:
                    reg_lrs.append(float(pg["lr"]))
            self.assertEqual(len(seen_ids), len(all_trainable_ids))
            self.assertEqual(set(seen_ids), all_trainable_ids)
            self.assertGreater(len(pos2d_lrs), 0)
            self.assertGreater(len(reg_lrs), 0)
            for p_lr in pos2d_lrs:
                self.assertAlmostEqual(p_lr / base_lr, scale, places=9)
            for r_lr in reg_lrs:
                self.assertAlmostEqual(r_lr / base_lr, 1.0, places=9)

            # Ratio survives WSD/cosine schedule set_lr() updates
            sched_mult = 0.4
            opt.set_lr(sched_mult)
            for pg in adamw_opt.param_groups:
                ids_in_pg = {id(p) for p in pg["params"]}
                expected_lr = base_lr * sched_mult * (scale if ids_in_pg.issubset(pos2d_param_ids) else 1.0)
                self.assertAlmostEqual(float(pg["lr"]), expected_lr, places=12)

        with self.assertRaises(ValueError):
            build_optimizer_v2(student, optimizer_name="adamw", lr=4e-4, pos2d_lr_scale=-0.1)

    def test_mask_expressive_ce_exact_zero_grad_and_manifest_flow(self) -> None:
        """Per-row mask_expressive_ce=True yields exact 0.0 lm_head grad on dyn/hairpin/slur & flows from JSONL."""
        import json
        import tempfile
        from PIL import Image
        import bekern_full
        from uni_omr import VOCAB_SIZE, UniFullPageDataset, collate_uni_batch, unpack_collated_batch
        from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net
        from train_uni_v2 import load_fullpage_manifest_rows, get_mask_expressive_ce_token_ids

        # 1) End-to-end JSONL manifest -> UniFullPageDataset -> collate_uni_batch -> unpack_collated_batch
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img1 = td_p / "nifc_masked.png"
            img2 = td_p / "clean_normal.png"
            Image.new("RGB", (64, 64), (255, 255, 255)).save(img1)
            Image.new("RGB", (64, 64), (255, 255, 255)).save(img2)
            bek1 = td_p / "nifc_masked.bekern"
            bek2 = td_p / "clean_normal.bekern"
            bek1.write_text("<schema:full> C 4 quarter bar\n", encoding="utf-8")
            bek2.write_text("<schema:full> dyn-f C 4 quarter bar\n", encoding="utf-8")
            mp = td_p / "manifest.jsonl"
            mp.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "image": img1.name,
                                "bekerns": [bek1.name],
                                "domain": "real_hw_gold",
                                "bekern_version": "full",
                                "layer_mask": 14,
                                "mask_expressive_ce": True,
                            }
                        ),
                        json.dumps(
                            {
                                "image": img2.name,
                                "bekerns": [bek2.name],
                                "domain": "printed",
                                "bekern_version": "full",
                                "layer_mask": 15,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rows = load_fullpage_manifest_rows(mp)
            self.assertEqual(len(rows), 2)
            ds = UniFullPageDataset(
                rows,
                fullpage_max_dim=64,
                max_seq_len=32,
                augment=False,
                bekern_full=True,
            )
            s0 = ds[0]
            s1 = ds[1]
            self.assertTrue(bool(s0.get("mask_expressive_ce", False)))
            self.assertFalse(bool(s1.get("mask_expressive_ce", False)))
            batch = collate_uni_batch([s0, s1])
            self.assertIn("mask_expressive_ce", batch)
            self.assertEqual(batch["mask_expressive_ce"].dtype, torch.bool)
            self.assertEqual(batch["mask_expressive_ce"].tolist(), [True, False])
            unpacked = unpack_collated_batch(batch, "fullpage")
            self.assertTrue(bool(unpacked[0].get("mask_expressive_ce", False)))
            self.assertFalse(bool(unpacked[1].get("mask_expressive_ce", False)))
            # Batch with no masked rows omits mask_expressive_ce key (zero overhead)
            batch_unmasked = collate_uni_batch([s1, s1])
            self.assertNotIn("mask_expressive_ce", batch_unmasked)

        # 2) Exact 0.0 gradient verification on BOTH legacy and bekern_full models (CE + MTP + logit_z_loss + LS)
        for use_bf in (False, True):
            torch.manual_seed(777 + int(use_bf))
            cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0)
            if use_bf:
                cfg.bekern_full = True
                cfg.vocab_size = bekern_full.FULL_VOCAB_SIZE
            student = UniOMRv2Net(cfg)
            student.train()
            expr_ids = get_mask_expressive_ce_token_ids(cfg.vocab_size)
            self.assertGreaterEqual(len(expr_ids), 20)
            expr_set = set(expr_ids)
            non_expr_ids = [i for i in range(4, min(64, cfg.vocab_size)) if i not in expr_set]
            self.assertGreater(len(non_expr_ids), 10)

            images = torch.rand((1, 3, 64, 96), dtype=torch.float32)
            # Non-expressive tokens in tgt_in + an expressive token at the final target position
            # (guarantees no expressive token enters tgt_in embedding lookup while testing BOTH
            # non-expressive target positions AND an expressive target position in tgt_out!)
            bos_id = cfg.resolved_bos_id()
            # Put expressive token at the very end of tgt_out (never in tgt_in) so tied weights aren't touched by emb
            seq_list = [bos_id] + non_expr_ids[:9] + [expr_ids[0]]
            seq = torch.tensor([seq_list], dtype=torch.long)

            # (a) mask_expressive_ce=True -> EXACT 0.0 gradient on ALL dyn/hairpin/wedge/slur lm_head rows
            student.zero_grad(set_to_none=True)
            losses_m, _ = forward_and_loss_v2(
                student,
                images,
                seq,
                cass_prob=0.0,
                label_smoothing=0.05,
                mtp_loss_weight=0.30,
                logit_z_loss_weight=1e-4,
                mask_expressive_ce=torch.tensor([True], dtype=torch.bool),
                device=torch.device("cpu"),
            )
            self.assertTrue(torch.isfinite(losses_m["loss"]).item())
            losses_m["loss"].backward()
            assert student.lm_head.weight.grad is not None
            expr_grad_max = float(student.lm_head.weight.grad[expr_ids].abs().max().item())
            non_expr_grad_max = float(student.lm_head.weight.grad[non_expr_ids].abs().max().item())
            self.assertEqual(
                expr_grad_max,
                0.0,
                f"Expected exact 0.0 grad on expr_ids (bekern_full={use_bf}), got {expr_grad_max}",
            )
            self.assertGreater(non_expr_grad_max, 0.0)

            # (b) mask_expressive_ce=False -> normal non-zero gradient on expr_ids
            student.zero_grad(set_to_none=True)
            losses_u, _ = forward_and_loss_v2(
                student,
                images,
                seq,
                cass_prob=0.0,
                label_smoothing=0.05,
                mtp_loss_weight=0.30,
                logit_z_loss_weight=1e-4,
                mask_expressive_ce=torch.tensor([False], dtype=torch.bool),
                device=torch.device("cpu"),
            )
            self.assertTrue(torch.isfinite(losses_u["loss"]).item())
            losses_u["loss"].backward()
            assert student.lm_head.weight.grad is not None
            expr_grad_unmasked = float(student.lm_head.weight.grad[expr_ids].abs().max().item())
            self.assertGreater(
                expr_grad_unmasked,
                0.0,
                f"Expected non-zero grad on expr_ids when mask_expressive_ce=False (bekern_full={use_bf})",
            )

    def test_c32_mixed_batch_per_row_pseudo_rkl_damp_struct_ce(self):
        """C3.2: On mixed B=2 batches (1 clean + 1 real_hw_pseudo), pseudo_rkl_damp_struct_ce
        must damp structural-token CE to 1.0 on the pseudo row while keeping struct_weight=3.0
        on the clean row (exact match to manual per-row weighted CE on both bekern_full and legacy).
        """
        import copy
        import bekern_full
        import torch.nn.functional as F
        from data import ID_TO_TOKEN
        from train_uni_v2 import _is_struct_token, build_ce_token_weights

        for use_bf, ls in ((True, 0.05), (False, 0.0), (False, 0.05)):
            torch.manual_seed(320 + int(use_bf) * 10 + int(ls * 100))
            cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0)
            if use_bf:
                cfg.bekern_full = True
                cfg.vocab_size = bekern_full.FULL_VOCAB_SIZE
            student = UniOMRv2Net(cfg)
            student.eval()
            ref = copy.deepcopy(student)
            ref.eval()

            id_to_tok = bekern_full.FULL_ID_TO_TOKEN if use_bf else ID_TO_TOKEN
            struct_id = next(
                int(tid) for tid, tok in id_to_tok.items() if _is_struct_token(tok) and int(tid) < cfg.vocab_size
            )
            non_struct_id = next(
                int(tid)
                for tid, tok in id_to_tok.items()
                if (not _is_struct_token(tok)) and 4 <= int(tid) < 100
            )
            bos_id = cfg.resolved_bos_id()
            pad_id = cfg.resolved_pad_id()

            images = torch.rand((2, 3, 64, 96), dtype=torch.float32)
            # Identical sequences on row 0 (clean printed) and row 1 (real_hw_pseudo)
            seq = torch.tensor(
                [
                    [bos_id, non_struct_id, struct_id, non_struct_id, struct_id, pad_id],
                    [bos_id, non_struct_id, struct_id, non_struct_id, struct_id, pad_id],
                ],
                dtype=torch.long,
            )
            lm = (
                torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"], bekern_full.SCHEMA_LAYER_BITS["full"]], dtype=torch.long)
                if use_bf
                else None
            )

            losses_damped, out_d = forward_and_loss_v2(
                student,
                images,
                seq,
                cass_prob=0.0,
                label_smoothing=ls,
                mtp_loss_weight=0.0,
                struct_token_loss_weight=3.0,
                pseudo_struct_rkl_weight=0.25,
                pseudo_ref_model=ref,
                pseudo_rkl_damp_struct_ce=True,
                domains=["printed", "real_hw_pseudo"],
                layer_masks=lm,
                device=torch.device("cpu"),
            )
            losses_undamped, _ = forward_and_loss_v2(
                student,
                images,
                seq,
                cass_prob=0.0,
                label_smoothing=ls,
                mtp_loss_weight=0.0,
                struct_token_loss_weight=3.0,
                pseudo_struct_rkl_weight=0.25,
                pseudo_ref_model=ref,
                pseudo_rkl_damp_struct_ce=False,
                domains=["printed", "real_hw_pseudo"],
                layer_masks=lm,
                device=torch.device("cpu"),
            )

            # Exact manual per-row CE reference
            logits = out_d["logits"].detach().float()
            tgt_out = seq[:, 1:]
            w_clean = build_ce_token_weights(cfg.vocab_size, struct_weight=3.0, dtype=torch.float32)
            w_pseudo = build_ce_token_weights(cfg.vocab_size, struct_weight=1.0, dtype=torch.float32)
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, tgt_out.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            valid = (tgt_out != pad_id).float()
            if use_bf:
                # bekern_full uses _active_class_label_smoothed_ce with build_layer_ce_masks
                # (which suppresses prompt-only <prev_state> / </prev_state> tokens).
                _, l_sup = bekern_full.build_layer_ce_masks(tgt_out, lm, vocab_size=cfg.vocab_size)
                sup_btv = l_sup.unsqueeze(1)
                lp_sup = F.log_softmax(logits.masked_fill(sup_btv, -1e30), dim=-1).masked_fill(sup_btv, 0.0)
                nll_sup = -lp_sup.gather(-1, tgt_out.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                n_act = (~sup_btv).sum(dim=-1).clamp(min=1).float()
                per_tok = (1.0 - ls) * nll_sup + ls * (-lp_sup.sum(dim=-1) / n_act)
                w_row0 = w_clean[tgt_out[0]] * valid[0]
                w_row1 = w_pseudo[tgt_out[1]] * valid[1]
                expected_ce = ((per_tok[0] * w_row0).sum() + (per_tok[1] * w_row1).sum()) / (w_row0.sum() + w_row1.sum())
            else:
                # standard F.cross_entropy: ((1-ls)*nll*w[y] + ls*(-(lp*w).mean(-1)))*valid / sum(w[y]*valid)
                w_row0 = w_clean[tgt_out[0]] * valid[0]
                w_row1 = w_pseudo[tgt_out[1]] * valid[1]
                num0 = ((1.0 - ls) * nll[0] * w_row0 + ls * (-(lp[0] * w_clean).mean(dim=-1)) * valid[0]).sum()
                num1 = ((1.0 - ls) * nll[1] * w_row1 + ls * (-(lp[1] * w_pseudo).mean(dim=-1)) * valid[1]).sum()
                expected_ce = (num0 + num1) / (w_row0.sum() + w_row1.sum())

            self.assertAlmostEqual(
                float(losses_damped["ce_loss"].item()),
                float(expected_ce.item()),
                places=5,
                msg=f"Per-row damped CE mismatch (use_bf={use_bf}, ls={ls})",
            )
            self.assertNotAlmostEqual(
                float(losses_damped["ce_loss"].item()),
                float(losses_undamped["ce_loss"].item()),
                places=4,
                msg=f"Mixed-batch pseudo_rkl_damp_struct_ce had no effect (use_bf={use_bf}, ls={ls})",
            )

    def test_c32_cass_rkl_conditions_ref_on_dec_in(self):
        """C3.2: When run_cass=True, KL-Lock must feed dec_in (not raw tgt_in) into the
        reference model so student and ref condition on identical prefixes (yielding rkl_loss==0
        when ref is an exact copy of student).
        """
        import copy
        import bekern_full

        torch.manual_seed(321)
        cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0)
        cfg.bekern_full = True
        cfg.vocab_size = bekern_full.FULL_VOCAB_SIZE
        student = UniOMRv2Net(cfg)
        student.eval()
        ref = copy.deepcopy(student)
        ref.eval()

        captured_ref_tgt_in = []
        orig_ref_fwd = ref.forward

        def _spy_ref_fwd(imgs, tgt_in, *args, **kwargs):
            captured_ref_tgt_in.append(tgt_in.detach().clone())
            return orig_ref_fwd(imgs, tgt_in, *args, **kwargs)

        ref.forward = _spy_ref_fwd

        bos_id = cfg.resolved_bos_id()
        images = torch.rand((1, 3, 64, 96), dtype=torch.float32)
        seq = torch.tensor([[bos_id, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)

        losses, out = forward_and_loss_v2(
            student,
            images,
            seq,
            cass_prob=1.0,
            cass_batch_prob=1.0,
            pseudo_struct_rkl_weight=0.25,
            pseudo_ref_model=ref,
            domains=["real_hw_pseudo"],
            device=torch.device("cpu"),
        )
        self.assertEqual(len(captured_ref_tgt_in), 1)
        dec_in = out["tgt_ids"]
        # Sanity: CASS actually perturbed at least one token vs raw tgt_in
        self.assertFalse(torch.equal(dec_in, seq[:, :-1]), "Expected CASS to corrupt at least 1 token")
        # Ref MUST receive dec_in (identical prefix to student)
        self.assertTrue(
            torch.equal(captured_ref_tgt_in[0], dec_in),
            "KL-Lock ref received raw tgt_in instead of CASS dec_in!",
        )
        # Since ref == student and prefixes match identically, RKL must be ~0
        self.assertAlmostEqual(float(losses["pseudo_struct_rkl_loss"].item()), 0.0, places=6)

    def test_c34_resume_preserves_pos2d_lr_scale(self):
        """C3.4: Restoring optimizer state dicts on --resume must preserve current lr_scale
        (e.g. --pos2d-lr-scale=0.1) instead of overwriting it with the checkpoint's lr_scale.
        """
        from train_uni_v2 import _restore_optimizer_states_preserving_lr_scale

        torch.manual_seed(340)
        cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0)
        model = UniOMRv2Net(cfg)

        # Checkpoint saved with pos2d_lr_scale=0.5 (same 2-group layout, different lr_scale)
        opt_ckpt = build_optimizer_v2(
            model, optimizer_name="adamw", lr=1e-4, device_type="cpu", pos2d_lr_scale=0.5
        )
        # Run 1 dummy step so optimizer state (exp_avg/exp_avg_sq) is populated
        loss = sum(p.sum() for p in model.parameters())
        loss.backward()
        opt_ckpt.step()
        opt_ckpt.zero_grad()
        saved_states = [o.state_dict() for o in opt_ckpt.optimizers]

        # Resume with a new CLI --pos2d-lr-scale=0.1
        opt_resumed = build_optimizer_v2(
            model, optimizer_name="adamw", lr=1e-4, device_type="cpu", pos2d_lr_scale=0.1
        )
        expected_scales = [
            [pg.get("lr_scale", 1.0) for pg in o.param_groups] for o in opt_resumed.optimizers
        ]
        _restore_optimizer_states_preserving_lr_scale(opt_resumed.optimizers, saved_states)
        restored_scales = [
            [pg.get("lr_scale", 1.0) for pg in o.param_groups] for o in opt_resumed.optimizers
        ]
        self.assertEqual(restored_scales, expected_scales)
        self.assertTrue(any(abs(sc - 0.1) < 1e-9 for grp in restored_scales for sc in grp))

        # Direct 2-group AdamW test guaranteeing lr_scale preservation even if tiny cfg lacks pos2d_proj
        p1 = torch.nn.Parameter(torch.randn(4, 4))
        p2 = torch.nn.Parameter(torch.randn(4, 4))
        o_old = torch.optim.AdamW([{"params": [p1], "lr": 1e-4, "lr_scale": 1.0}, {"params": [p2], "lr": 1e-4, "lr_scale": 1.0}])
        (p1.sum() + p2.sum()).backward()
        o_old.step()
        sd_old = [o_old.state_dict()]

        o_new = torch.optim.AdamW([{"params": [p1], "lr": 1e-4, "lr_scale": 1.0}, {"params": [p2], "lr": 1e-4, "lr_scale": 0.1}])
        _restore_optimizer_states_preserving_lr_scale([o_new], sd_old)
        self.assertEqual(o_new.param_groups[0]["lr_scale"], 1.0)
        self.assertEqual(o_new.param_groups[1]["lr_scale"], 0.1)
        # Verify optimizer state buffers (step) were genuinely restored
        self.assertGreater(len(o_new.state), 0)

    def test_c35b_logit_z_loss_masks_suppressed_layer3_columns(self):
        """C3.5(b): On bekern_full rows with suppressed Layer-3 (e.g. v2a layer_mask),
        compute_logit_z_loss must mask suppressed layer columns to -1e30 so z-loss leaks
        EXACT 0.0 gradient into suppressed Layer-3 lm_head weights.
        """
        import bekern_full

        torch.manual_seed(352)
        cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0)
        cfg.bekern_full = True
        cfg.vocab_size = bekern_full.FULL_VOCAB_SIZE
        student = UniOMRv2Net(cfg)
        student.train()

        v2a_bits = bekern_full.SCHEMA_LAYER_BITS["v2a"]
        lm = torch.tensor([v2a_bits], dtype=torch.long)
        _, suppress_mask = bekern_full.build_layer_ce_masks(
            torch.zeros((1, 1), dtype=torch.long), lm, vocab_size=cfg.vocab_size
        )
        l3_suppressed_ids = suppress_mask[0].nonzero(as_tuple=False).squeeze(-1).tolist()
        active_ids = (~suppress_mask[0]).nonzero(as_tuple=False).squeeze(-1).tolist()
        self.assertGreater(len(l3_suppressed_ids), 20, "Expected Layer-3 suppressed token IDs")

        bos_id = cfg.resolved_bos_id()
        # Use only active tokens in tgt_in so tied tok_emb doesn't touch suppressed L3 rows
        safe_active = [i for i in active_ids if i >= 4 and i < 100][:6]
        seq = torch.tensor([[bos_id] + safe_active], dtype=torch.long)
        images = torch.rand((1, 3, 64, 96), dtype=torch.float32)

        student.zero_grad(set_to_none=True)
        losses, _ = forward_and_loss_v2(
            student,
            images,
            seq,
            cass_prob=0.0,
            label_smoothing=0.0,
            mtp_loss_weight=0.0,
            logit_z_loss_weight=1.0,
            layer_masks=lm,
            device=torch.device("cpu"),
        )
        self.assertIn("logit_z_loss", losses)
        self.assertTrue(torch.isfinite(losses["logit_z_loss"]).item())
        losses["logit_z_loss"].backward()
        assert student.lm_head.weight.grad is not None
        l3_grad_max = float(student.lm_head.weight.grad[l3_suppressed_ids].abs().max().item())
        active_grad_max = float(student.lm_head.weight.grad[safe_active].abs().max().item())
        self.assertEqual(
            l3_grad_max,
            0.0,
            f"Expected exact 0.0 logit_z_loss grad on suppressed L3 columns, got {l3_grad_max}",
        )
        self.assertGreater(active_grad_max, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
