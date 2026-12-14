#!/usr/bin/env python3
"""CPU unit tests for classical-CV and neural GOLD staff/system count rescue."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import modelfree_slicer as mfs  # noqa: E402


def _render_synthetic_score(
    *,
    n_systems: int,
    staves_per_sys: int,
    intra_gap: int = 34,
    inter_gap: int = 41,
    draw_brace: bool = False,
    brace_systems: tuple[int, ...] = (),
    line_darkness: int = 60,
    rotate_deg: float = 0.0,
    width: int = 1200,
    height: int = 1600,
) -> Image.Image:
    """Render a clean synthetic grayscale score with controllable braces, gaps, and skew."""
    img = np.full((height, width), 245, dtype=np.uint8)
    d_line = 8
    staff_h = 4 * d_line  # 32 px
    x0, x1 = 100, width - 100

    # Compute total vertical height to center nicely
    total_h = (
        n_systems * staves_per_sys * staff_h
        + n_systems * max(0, staves_per_sys - 1) * intra_gap
        + max(0, n_systems - 1) * inter_gap
    )
    y_cur = max(60, (height - total_h) // 2)

    for si in range(n_systems):
        sys_top = y_cur
        for ki in range(staves_per_sys):
            for li in range(5):
                y = y_cur + li * d_line
                if 0 <= y < height:
                    img[y : y + 2, x0:x1] = line_darkness
            # Add some notehead/stem vertical ink inside each staff so blank-staff filter keeps it
            for nx in range(x0 + 60, x1 - 40, 85):
                img[y_cur + 4 : y_cur + staff_h - 4, nx : nx + 3] = line_darkness
                cv2.circle(img, (nx - 3, y_cur + 16), 4, line_darkness, -1)
            y_cur += staff_h
            if ki < staves_per_sys - 1:
                y_cur += intra_gap
        sys_bot = y_cur
        if draw_brace or (si in brace_systems):
            # Left system brace + 2 interior barlines spanning the whole system
            img[sys_top:sys_bot, x0 - 2 : x0 + 2] = line_darkness
            for bx in (x0 + (x1 - x0) // 3, x0 + 2 * (x1 - x0) // 3):
                img[sys_top:sys_bot, bx : bx + 2] = line_darkness
        if si < n_systems - 1:
            y_cur += inter_gap

    if abs(rotate_deg) > 1e-3:
        M = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), rotate_deg, 1.0)
        img = cv2.warpAffine(
            img,
            M,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=245,
        )
    return Image.fromarray(img, mode="L")


class TestGoldStaffRescue(unittest.TestCase):
    def test_broken_brace_grand_staff_classical_rescue(self) -> None:
        """12-staff grand-staff page (6 systems x 2 staves) with faded braces & 1.20x gap ratio."""
        im = _render_synthetic_score(
            n_systems=6,
            staves_per_sys=2,
            intra_gap=35,
            inter_gap=43,  # ratio ~1.23: below strict 1.35, above tolerant 1.12
            draw_brace=False,
            height=1500,
        )
        vis = mfs.detect_staves_and_systems(im, force_single_staff=False)
        # Confirm baseline classical CV failed to group into 2-staff systems
        self.assertEqual(vis["n_staves_total"], 12)
        self.assertNotEqual(vis["visual_n_staves"], 2)

        rescued, tag = mfs.rescue_staves_and_systems(im, vis, target_staves=2)
        self.assertTrue(tag.startswith("classical_tolerant_brace_group"))
        self.assertEqual(rescued["visual_n_staves"], 2)
        self.assertEqual(rescued["visual_n_systems"], 6)
        self.assertTrue(rescued["all_systems_uniform"])
        self.assertEqual(len(rescued["system_crops"]), 6)
        self.assertTrue(all(len(c["staves"]) == 2 for c in rescued["system_crops"]))

    def test_broken_brace_quartet_classical_rescue(self) -> None:
        """8-staff quartet page (2 systems x 4 staves) with faded braces & 1.22x gap ratio."""
        im = _render_synthetic_score(
            n_systems=2,
            staves_per_sys=4,
            intra_gap=36,
            inter_gap=45,  # ratio ~1.25: below strict 1.35, above tolerant 1.12
            draw_brace=False,
            height=1200,
        )
        vis = mfs.detect_staves_and_systems(im, force_single_staff=False)
        self.assertEqual(vis["n_staves_total"], 8)
        self.assertNotEqual(vis["visual_n_staves"], 4)

        rescued, tag = mfs.rescue_staves_and_systems(im, vis, target_staves=4)
        self.assertEqual(tag, "classical_tolerant_brace_group")
        self.assertEqual(rescued["visual_n_staves"], 4)
        self.assertEqual(rescued["visual_n_systems"], 2)
        self.assertTrue(rescued["all_systems_uniform"])
        self.assertEqual(len(rescued["system_crops"]), 2)

    def test_partial_brace_quartet_on_equally_ruled_paper(self) -> None:
        """Equally-ruled 8-staff paper where system 0 has a brace and system 1 lost its brace."""
        im = _render_synthetic_score(
            n_systems=2,
            staves_per_sys=4,
            intra_gap=40,
            inter_gap=40,
            draw_brace=False,
            brace_systems=(0,),
            height=1200,
        )
        vis = mfs.detect_staves_and_systems(im, force_single_staff=False)
        self.assertFalse(vis["all_systems_uniform"])
        self.assertIn(4, vis["system_staff_counts"])

        rescued, tag = mfs.rescue_staves_and_systems(im, vis, target_staves=4)
        self.assertEqual(tag, "classical_partial_brace_group")
        self.assertEqual(rescued["visual_n_staves"], 4)
        self.assertEqual(rescued["visual_n_systems"], 2)
        self.assertTrue(rescued["all_systems_uniform"])

    def test_genuine_1staff_partbook_not_falsely_grouped_as_quartet(self) -> None:
        """8 evenly-spaced 1-staff lines (no braces, g_out == g_in) MUST stay rejected for target=4."""
        im = _render_synthetic_score(
            n_systems=8,
            staves_per_sys=1,
            intra_gap=44,
            inter_gap=44,
            draw_brace=False,
            height=1200,
        )
        vis = mfs.detect_staves_and_systems(im, force_single_staff=False)
        self.assertEqual(vis["visual_n_staves"], 1)

        rescued, tag = mfs.rescue_staves_and_systems(im, vis, target_staves=4)
        self.assertEqual(tag, "")
        self.assertEqual(rescued["visual_n_staves"], 1)

    def test_heavy_skew_multi_angle_deskew_rescue(self) -> None:
        """9.5-degree skewed grand-staff page exceeds default +-6 deg deskew and is rescued by +-12 deg."""
        im = _render_synthetic_score(
            n_systems=3,
            staves_per_sys=2,
            intra_gap=32,
            inter_gap=55,
            draw_brace=True,
            rotate_deg=9.5,
            height=1300,
        )
        vis = mfs.detect_staves_and_systems(im, force_single_staff=False)
        # Default +-6 deg fails to get clean 3x2 grand-staff layout
        self.assertTrue(
            vis["visual_n_systems"] < 1
            or not vis["all_systems_uniform"]
            or vis["visual_n_staves"] != 2
        )

        rescued, tag = mfs.rescue_staves_and_systems(im, vis, target_staves=2)
        self.assertIn("classical_multi_angle", tag)
        self.assertEqual(rescued["visual_n_staves"], 2)
        self.assertEqual(rescued["visual_n_systems"], 3)
        self.assertTrue(rescued["all_systems_uniform"])

    def test_neural_override_hook_rescues_skewed_and_rejects_mismatch(self) -> None:
        """neural_staff_fn rescues failed classical detection when staves match, rejects 1-vs-4 mismatch."""
        im = _render_synthetic_score(
            n_systems=3,
            staves_per_sys=2,
            intra_gap=36,
            inter_gap=36,
            draw_brace=False,
            line_darkness=215,  # very faint ink
            height=1200,
        )
        empty_vis = {
            "n_staves_total": 0,
            "visual_n_systems": 0,
            "visual_n_staves": 0,
            "all_systems_uniform": False,
            "system_staff_counts": [],
            "system_crops": [],
            "reason": "no_valid_staves",
        }

        # Matching neural prediction (target=2, pred=2 staves x 3 systems) -> RESCUED
        def _neural_ok(_im: Image.Image, _target: int, _vis: dict) -> dict:
            return {"n_systems": 3, "n_staves_per_sys": 2, "source": "mock_uniomr"}

        rescued, tag = mfs.rescue_staves_and_systems(
            im,
            empty_vis,
            target_staves=2,
            enable_classical_rescue=False,
            neural_staff_fn=_neural_ok,
        )
        self.assertEqual(tag, "neural_override:mock_uniomr")
        self.assertEqual(rescued["visual_n_staves"], 2)
        self.assertEqual(rescued["visual_n_systems"], 3)
        self.assertTrue(rescued["all_systems_uniform"])
        self.assertEqual(len(rescued["system_crops"]), 3)
        self.assertIsInstance(rescued["deskewed"], np.ndarray)
        self.assertIsInstance(rescued["ink_vert"], np.ndarray)

        # Genuine 1-staff vs 4-staff mismatch -> MUST REJECT
        def _neural_mismatch(_im: Image.Image, _target: int, _vis: dict) -> dict:
            return {"n_systems": 8, "n_staves_per_sys": 1, "source": "mock_uniomr"}

        rejected, tag_rej = mfs.rescue_staves_and_systems(
            im,
            empty_vis,
            target_staves=4,
            enable_classical_rescue=False,
            neural_staff_fn=_neural_mismatch,
        )
        self.assertEqual(tag_rej, "")
        self.assertEqual(rejected["visual_n_staves"], 0)

    def test_uniomr_bekern_cache_rescue_and_mismatch_guard(self) -> None:
        """Cached UniOMR bekern rescues matching quartet and rejects 1-staff vs 4-staff."""
        im = _render_synthetic_score(n_systems=2, staves_per_sys=4, draw_brace=False, height=1100)
        empty_vis = {
            "n_staves_total": 0,
            "visual_n_systems": 0,
            "visual_n_staves": 0,
            "all_systems_uniform": False,
            "system_staff_counts": [],
            "system_crops": [],
        }
        quartet_bk = (
            "<sys> <staff> 4c = <staff> 4e = <staff> 4g = <staff> 4cc = "
            "<sys> <staff> 4d = <staff> 4f = <staff> 4a = <staff> 4dd ="
        )
        partbook_bk = "<sys> <staff> 4c = <sys> <staff> 4d = <sys> <staff> 4e ="
        cache = {"quartet_p1": quartet_bk, "partbook_p1": partbook_bk}

        parsed = mfs.parse_bekern_staff_system_counts(quartet_bk)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["n_systems"], 2)
        self.assertEqual(parsed["n_staves_per_sys"], 4)

        rescued, tag = mfs.rescue_staves_and_systems(
            im,
            empty_vis,
            target_staves=4,
            enable_classical_rescue=False,
            neural_mode="uniomr",
            uniomr_bekern_cache=cache,
            page_stem="quartet_p1",
        )
        self.assertEqual(tag, "neural_override:uniomr_bekern")
        self.assertEqual(rescued["visual_n_staves"], 4)
        self.assertEqual(rescued["visual_n_systems"], 2)

        # 1-staff cached bekern must NOT rescue target_staves=4
        rejected, tag_rej = mfs.rescue_staves_and_systems(
            im,
            empty_vis,
            target_staves=4,
            enable_classical_rescue=False,
            neural_mode="uniomr",
            uniomr_bekern_cache=cache,
            page_stem="partbook_p1",
        )
        self.assertEqual(tag_rej, "")
        self.assertEqual(rejected["visual_n_staves"], 0)

    def test_rownet_cpu_end_to_end_rescue(self) -> None:
        """RowNet (rownet_v2.onnx on CPU) detects staves and rescues grand-staff page."""
        if not mfs.DEFAULT_ROWNET_WEIGHTS.is_file():
            self.skipTest("rownet_v2.onnx not present on disk")
        im = _render_synthetic_score(
            n_systems=4,
            staves_per_sys=2,
            intra_gap=34,
            inter_gap=44,
            draw_brace=False,
            height=1300,
        )
        empty_vis = {
            "n_staves_total": 0,
            "visual_n_systems": 0,
            "visual_n_staves": 0,
            "all_systems_uniform": False,
            "system_staff_counts": [],
            "system_crops": [],
        }
        rescued, tag = mfs.rescue_staves_and_systems(
            im,
            empty_vis,
            target_staves=2,
            enable_classical_rescue=False,
            neural_mode="rownet",
        )
        self.assertIn("rownet_v2", tag)
        self.assertEqual(rescued["visual_n_staves"], 2)
        self.assertEqual(rescued["visual_n_systems"], 4)
        self.assertTrue(rescued["all_systems_uniform"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
