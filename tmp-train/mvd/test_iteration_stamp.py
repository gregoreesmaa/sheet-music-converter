"""CPU-only unit tests for model iteration-number stamping (``train_uni_v2.py``).

Every model change increments the iteration number: presets stamp it into
``UniOMRv2Config.iteration``, every checkpoint payload carries top-level
``iteration`` + ``preset``, and ``--resume`` refuses cross-iteration
continuation (warm-start via ``--init-from`` instead).
"""

from __future__ import annotations

import os

# Force strict CPU-only execution (never touch GPU while training runs).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from train_uni_v2 import (  # noqa: E402
    atomic_save_v2_ema_milestone,
    atomic_save_v2_latest,
    build_v2_config,
    check_iteration_compatible,
    load_v2_checkpoint,
)
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _make_stamped_tiny(iteration: int) -> UniOMRv2Net:
    cfg = build_v2_config("tiny", grad_checkpoint=False, dropout=0.0, iteration=iteration)
    return UniOMRv2Net(cfg)


class TestIterationStamp(unittest.TestCase):
    def test_presets_carry_iteration(self) -> None:
        self.assertEqual(build_v2_config("iter15_pro200m").iteration, 15)
        self.assertEqual(build_v2_config("iter16_pro200m").iteration, 16)
        self.assertEqual(build_v2_config("iter16_edge85m").iteration, 16)
        self.assertEqual(build_v2_config("tiny").iteration, 0)
        self.assertIsInstance(build_v2_config("tiny"), UniOMRv2Config)

    def test_asdict_carries_iteration(self) -> None:
        cfg = build_v2_config("iter15_pro200m")
        self.assertEqual(asdict(cfg)["iteration"], 15)

    def test_milestone_stamps_iteration_and_preset(self) -> None:
        from train_uni_v2 import GPUEmaShadow

        student = _make_stamped_tiny(15)
        gpu_ema = GPUEmaShadow(student, decay=0.997, update_every=1)
        with tempfile.TemporaryDirectory() as td:
            mp = atomic_save_v2_ema_milestone(
                Path(td),
                student,
                student.cfg,
                step=8,
                gpu_ema=gpu_ema,
                best_ema_ser=1.0,
                zero_pad_step=True,
                preset="iter15_pro200m",
            )
            self.assertIsNotNone(mp)
            assert mp is not None
            self.assertTrue(mp.name.startswith("uni_omr_v2_ema_step000008"))
            ck = torch.load(str(mp), map_location="cpu", weights_only=False)
            self.assertEqual(ck["iteration"], 15)
            self.assertEqual(ck["preset"], "iter15_pro200m")
            self.assertEqual(ck["cfg"]["iteration"], 15)

    def test_latest_stamps_iteration(self) -> None:
        student = _make_stamped_tiny(16)
        with tempfile.TemporaryDirectory() as td:
            lp, _ = atomic_save_v2_latest(
                Path(td), student, student.cfg, step=3, preset="iter16_pro200m"
            )
            ck = torch.load(str(lp), map_location="cpu", weights_only=False)
            self.assertEqual(ck["iteration"], 16)
            self.assertEqual(ck["preset"], "iter16_pro200m")

    def test_check_compatible_match(self) -> None:
        cfg = build_v2_config("tiny", iteration=15)
        got = check_iteration_compatible({"iteration": 15}, cfg, context="--resume")
        self.assertEqual(got, 15)

    def test_check_compatible_nested_cfg(self) -> None:
        cfg = build_v2_config("tiny", iteration=15)
        got = check_iteration_compatible(
            {"cfg": {"iteration": 15}}, cfg, context="--resume"
        )
        self.assertEqual(got, 15)

    def test_check_compatible_mismatch_raises(self) -> None:
        cfg = build_v2_config("tiny", iteration=16)
        with self.assertRaises(RuntimeError):
            check_iteration_compatible({"iteration": 15}, cfg, context="--resume")

    def test_check_compatible_legacy_warns_and_passes(self) -> None:
        cfg = build_v2_config("tiny", iteration=15)
        got = check_iteration_compatible({"step": 100}, cfg, context="--resume")
        self.assertEqual(got, 0)

    def test_check_compatible_warm_start_allows(self) -> None:
        cfg = build_v2_config("tiny", iteration=16)
        got = check_iteration_compatible(
            {"iteration": 15}, cfg, context="--init-from", warm_start=True
        )
        self.assertEqual(got, 15)

    def test_iteration_is_last_dataclass_field(self) -> None:
        # Positional-construction safety: new field appended at the END.
        import dataclasses

        names = [f.name for f in dataclasses.fields(UniOMRv2Config)]
        self.assertEqual(names[-1], "iteration")
        self.assertEqual(names[0], "d_model")

    def test_config_keyword_roundtrip_legacy_dict(self) -> None:
        # Checkpoint cfg dicts deserialize by keyword; legacy (no iteration) loads as 0.
        d = asdict(build_v2_config("tiny"))
        d.pop("iteration")
        self.assertEqual(UniOMRv2Config(**d).iteration, 0)
        d["iteration"] = 15
        self.assertEqual(UniOMRv2Config(**d).iteration, 15)

    def test_preset_mismatch_on_resume_raises(self) -> None:
        from train_uni_v2 import check_preset_compatible

        with self.assertRaises(RuntimeError):
            check_preset_compatible(
                {"preset": "iter16_pro200m"}, "iter16_edge85m", context="--resume"
            )

    def test_preset_match_or_unstamped_passes(self) -> None:
        from train_uni_v2 import check_preset_compatible

        self.assertEqual(
            check_preset_compatible({"preset": "Tiny "}, "tiny", context="--resume"), "tiny"
        )
        # legacy checkpoint (no preset) or unspecified current preset: permissive
        self.assertEqual(check_preset_compatible({"step": 1}, "tiny", context="--resume"), "")
        self.assertEqual(
            check_preset_compatible({"preset": "tiny"}, "", context="--resume"), "tiny"
        )

    def test_preset_mismatch_warm_start_permissive(self) -> None:
        from train_uni_v2 import check_preset_compatible

        got = check_preset_compatible(
            {"preset": "iter15_pro200m"}, "iter16_pro200m", context="--init-from", warm_start=True
        )
        self.assertEqual(got, "iter15_pro200m")

    def test_load_reports_src_iteration(self) -> None:
        student = _make_stamped_tiny(15)
        with tempfile.TemporaryDirectory() as td:
            lp, _ = atomic_save_v2_latest(
                Path(td), student, student.cfg, step=1, preset="iter15_pro200m"
            )
            fresh = _make_stamped_tiny(16)
            info = load_v2_checkpoint(fresh, lp, encoder_only=False)
            self.assertEqual(info["src_iteration"], 15)


if __name__ == "__main__":
    unittest.main()
