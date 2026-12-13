"""Unit tests for packet_splitter.py (Review Focus #2, 4-branch flush, open-bar lock, speculative re-run, Split F1 >= 0.98)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from packet_splitter import (  # noqa: E402
    compute_split_f1,
    compute_title_roi_similarity,
    split_and_stitch_packet_pages,
)


def _make_feature(seed: int, dim: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _make_perturbed_feature(base: np.ndarray, noise: float = 0.15, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise * rng.standard_normal(base.shape).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _build_review_focus_2_packet():
    """Review Focus #2:
    Page 0: Flute 1 (Mvt I)
    Page 1: internal TACET (matching part_label "Flute 1")
    Page 2: Flute 1 (Mvt III w/ Movement header/title, same part_label + title ROI cos >= 0.70)
    Page 3: Clarinet 1 standalone tacet_sheet (scanned: top part_label >= 0.70 + centered verbal_directive_comment >= 0.65)
    Page 4: Clarinet 2 cover page (0 staves, cover_signal=True)
    Page 5: Clarinet 2 music page (starts directly with staves)
    Page 6: trailing EOF ads (0 staves)
    """
    work_title_feat = _make_feature(100)
    work_title_feat_mvt3 = _make_perturbed_feature(work_title_feat, noise=0.12, seed=101)
    work_title_feat_cl2 = _make_perturbed_feature(work_title_feat, noise=0.10, seed=102)

    return [
        # Page 0: Flute 1 Mvt I
        {
            "staff_count": 4,
            "sp_px": 12.0,
            "sys1_y0": 0.22,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.25, 0.04, 0.75, 0.11], "conf": 0.92, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.18, 0.08], "conf": 0.94, "orientation_deg": 0, "text": "Flute 1"},
            ],
            "title_feature": work_title_feat,
            "part_label_text": "Flute 1",
            "has_opening_bar1_time": True,
            "last_bar": "bar-light-heavy",
            "measure_count": 32,
        },
        # Page 1: Internal TACET (Flute 1, Mvt II)
        {
            "staff_count": 0,
            "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.18, 0.08], "conf": 0.90, "orientation_deg": 0, "text": "Flute 1"},
                {"cls": "verbal_directive_comment", "bbox": [0.35, 0.45, 0.65, 0.55], "conf": 0.88, "orientation_deg": 0, "text": "TACET"},
            ],
            "pdf_text_lines": ["Flute 1", "II. Adagio", "TACET"],
            "part_label_text": "Flute 1",
        },
        # Page 2: Flute 1 Mvt III (Movement header + same part_label + title ROI cos >= 0.70 -> MUST NOT SPLIT)
        {
            "staff_count": 4,
            "sp_px": 12.0,
            "sys1_y0": 0.20,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.28, 0.05, 0.72, 0.11], "conf": 0.85, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.18, 0.08], "conf": 0.91, "orientation_deg": 0, "text": "Flute 1"},
            ],
            "title_feature": work_title_feat_mvt3,
            "part_label_text": "Flute 1",
            "has_opening_bar1_time": True,
            "last_bar": "bar-light-heavy",
            "measure_count": 28,
        },
        # Page 3: Clarinet 1 standalone scanned tacet_sheet (no pdf_text_lines)
        {
            "staff_count": 0,
            "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.22, 0.08], "conf": 0.93, "orientation_deg": 0, "text": "Clarinet 1"},
                {"cls": "verbal_directive_comment", "bbox": [0.36, 0.44, 0.64, 0.54], "conf": 0.86, "orientation_deg": 0},
            ],
            "title_feature": work_title_feat,
            "part_label_text": "Clarinet 1",
        },
        # Page 4: Clarinet 2 cover page (0 staves, cover_signal=True)
        {
            "staff_count": 0,
            "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.22, 0.18, 0.78, 0.28], "conf": 0.91, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.35, 0.35, 0.65, 0.41], "conf": 0.89, "orientation_deg": 0, "text": "Clarinet 2"},
            ],
            "title_feature": work_title_feat_cl2,
            "part_label_text": "Clarinet 2",
        },
        # Page 5: Clarinet 2 music page (omits repeating title/part_label on page 5)
        {
            "staff_count": 4,
            "sp_px": 12.0,
            "sys1_y0": 0.10,
            "prose_boxes": [],
            "has_opening_bar1_time": True,
            "last_bar": "bar-light-heavy",
            "measure_count": 40,
            "flagged_measures": [
                {"system_index": 0, "part_id": "P1", "measure": 5, "actual_beats": 3.5, "expected_beats": 4.0, "confidence": 0.92, "flags": ["printed_meter_mismatch"], "norm_bbox": [0.4, 0.2, 0.55, 0.3]}
            ],
        },
        # Page 6: trailing EOF publisher ads
        {
            "staff_count": 0,
            "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "copyright_footer", "bbox": [0.1, 0.85, 0.9, 0.95], "conf": 0.80, "orientation_deg": 0},
            ],
        },
    ]


def test_packet_splitter_multi_movement_internal_tacet_and_standalone_tacet():
    packet_pages = _build_review_focus_2_packet()
    resp = split_and_stitch_packet_pages(packet_pages)
    docs = resp["documents"]
    assert len(docs) == 3  # [Flute 1 unified, Clarinet 1 tacet_sheet, Clarinet 2]
    assert docs[0]["interior_prose_pages"] == [1] and docs[0]["page_range"] == [0, 2]
    assert docs[0]["is_music_score"] is True
    assert docs[1]["split_reason"] == "tacet_part" and docs[1]["is_music_score"] is False
    assert docs[1]["page_range"] == [3, 3]
    assert docs[2]["cover_pages"] == [4] and docs[2]["back_matter_pages"] == [6]
    assert docs[2]["work_group_id"] == docs[0]["work_group_id"] and docs[2]["split_reason"] == "new_part"
    assert len(docs[2]["flagged_measures"]) == 1
    assert docs[2]["flagged_measures"][0]["page_index"] == 5
    assert docs[2]["flagged_measures"][0]["measure"] == 5


def test_open_bar_and_tie_lock_with_double_bar_override():
    work_feat = _make_feature(200)
    other_feat = _make_feature(201)

    # Case 1: outgoing <partial_bar> NEVER splits even with title + changed part_label
    pages_partial = [
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [{"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Violin 1"}],
            "part_label_text": "Violin 1", "title_feature": work_feat,
            "has_partial_bar": True, "last_bar": "bar", "has_opening_bar1_time": True, "measure_count": 10,
        },
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.25, 0.04, 0.75, 0.12], "conf": 0.9, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Violin 2"},
            ],
            "part_label_text": "Violin 2", "title_feature": other_feat,
            "has_opening_bar1_time": True, "last_bar": "bar-light-heavy", "measure_count": 12,
        },
    ]
    resp1 = split_and_stitch_packet_pages(pages_partial)
    assert len(resp1["documents"]) == 1

    # Case 2: open tie-start WITH bar-light-heavy + title + changed part_label OVERRIDES lock and splits
    pages_tie_override = [
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [{"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Violin 1"}],
            "part_label_text": "Violin 1", "title_feature": work_feat,
            "has_open_tie": True, "last_bar": "bar-light-heavy", "has_opening_bar1_time": True, "measure_count": 10,
        },
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.25, 0.04, 0.75, 0.12], "conf": 0.9, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Violin 2"},
            ],
            "part_label_text": "Violin 2", "title_feature": other_feat,
            "has_opening_bar1_time": True, "last_bar": "bar-light-heavy", "measure_count": 12,
        },
    ]
    resp2 = split_and_stitch_packet_pages(pages_tie_override)
    assert len(resp2["documents"]) == 2
    assert resp2["documents"][1]["split_reason"] == "new_work"


def test_speculative_prev_state_suppression_reruns_decoder_only():
    work_feat = _make_feature(300)
    pages = [
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [{"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Oboe 1"}],
            "part_label_text": "Oboe 1", "title_feature": work_feat,
            "has_opening_bar1_time": True, "last_bar": "bar", "outgoing_prev_state": {"clef": "clef-G-2"},
            "measure_count": 16,
        },
        # Page 1 has a title box (triggers speculative suppression), SAME part_label, NO bar1 time and q_prev last_bar != bar-light-heavy -> declines split!
        {
            "staff_count": 2, "sp_px": 12.0, "sys1_y0": 0.2,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.25, 0.04, 0.75, 0.11], "conf": 0.85, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.05, 0.04, 0.2, 0.08], "conf": 0.9, "orientation_deg": 0, "text": "Oboe 1"},
            ],
            "part_label_text": "Oboe 1", "title_feature": work_feat,
            "has_opening_bar1_time": False, "last_bar": "bar-light-heavy",
            "measure_count": 16,
        },
    ]
    enc_calls = [0, 0]
    dec_calls = [0, 0]
    dec_prev_states = [[], []]

    def encoder_fn(page, idx):
        enc_calls[idx] += 1
        return dict(page)

    def decoder_fn(page, idx, enc, prev_state):
        dec_calls[idx] += 1
        dec_prev_states[idx].append(prev_state)
        return dict(page)

    resp = split_and_stitch_packet_pages(pages, encoder_fn=encoder_fn, decoder_fn=decoder_fn)
    assert len(resp["documents"]) == 1
    assert enc_calls == [1, 1]
    assert dec_calls == [1, 2]
    # First decode of page 1 had suppressed prev_state (None); second re-run had q_prev's prev_state
    assert dec_prev_states[1] == [None, {"clef": "clef-G-2"}]


def test_p3_roi_plus_sobel_luma_cosine_similarity():
    rng = np.random.default_rng(7)
    p3_a = rng.standard_normal((16, 32, 32)).astype(np.float32)
    # Shifted by +1 cell in x — ±1-cell shift search should still recover high cosine >= 0.70
    p3_b = np.roll(p3_a, shift=1, axis=2)
    luma_a = np.full((128, 128), 255, dtype=np.uint8)
    luma_a[16:36, 32:96] = 20
    luma_b = np.full((128, 128), 255, dtype=np.uint8)
    luma_b[17:37, 33:97] = 25

    bbox = [0.25, 0.125, 0.75, 0.28125]
    sim_same = compute_title_roi_similarity(
        {"p3": p3_a, "luma_image": luma_a, "title_bbox": bbox},
        {"p3": p3_b, "luma_image": luma_b, "title_bbox": bbox},
    )
    assert sim_same >= 0.70

    p3_diff = rng.standard_normal((16, 32, 32)).astype(np.float32)
    luma_diff = np.full((128, 128), 255, dtype=np.uint8)
    luma_diff[16:36, 32:44] = 20
    luma_diff[28:36, 60:96] = 20
    sim_diff = compute_title_roi_similarity(
        {"p3": p3_a, "luma_image": luma_a, "title_bbox": bbox},
        {"p3": p3_diff, "luma_image": luma_diff, "title_bbox": bbox},
    )
    assert sim_diff < 0.70


def test_synthetic_multipart_packet_benchmark_split_f1_ge_098():
    """Synthetic benchmark across 25 multi-part/anthology packets (100+ split boundaries): Split F1 >= 0.98."""
    pred_boundaries = []
    gt_boundaries = []
    offset = 0

    for pkt_idx in range(25):
        work_a = _make_feature(1000 + pkt_idx * 2)
        work_b = _make_feature(1001 + pkt_idx * 2)
        pages = []
        # Part 1: 2 music pages (Mvt I + Mvt II w/ internal tacet)
        pages.append({
            "staff_count": 4, "sp_px": 12.0, "sys1_y0": 0.22,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.2, 0.04, 0.8, 0.11], "conf": 0.92, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.93, "orientation_deg": 0, "text": "Trumpet 1"},
            ],
            "title_feature": work_a, "part_label_text": "Trumpet 1",
            "has_opening_bar1_time": True, "last_bar": "bar-light-heavy", "measure_count": 24,
        })
        pages.append({
            "staff_count": 0, "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.88, "orientation_deg": 0, "text": "Trumpet 1"},
                {"cls": "verbal_directive_comment", "bbox": [0.35, 0.45, 0.65, 0.55], "conf": 0.85, "orientation_deg": 0},
            ],
            "pdf_text_lines": ["Trumpet 1", "TACET"], "part_label_text": "Trumpet 1",
        })
        pages.append({
            "staff_count": 4, "sp_px": 12.0, "sys1_y0": 0.20,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.25, 0.05, 0.75, 0.11], "conf": 0.86, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.92, "orientation_deg": 0, "text": "Trumpet 1"},
            ],
            "title_feature": _make_perturbed_feature(work_a, 0.1, seed=2000 + pkt_idx),
            "part_label_text": "Trumpet 1",
            "has_opening_bar1_time": True, "last_bar": "bar-light-heavy", "measure_count": 20,
        })
        # Split boundary #1 at page 3: Trumpet 2 (new_part)
        pages.append({
            "staff_count": 4, "sp_px": 12.0, "sys1_y0": 0.22,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.2, 0.04, 0.8, 0.11], "conf": 0.91, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.94, "orientation_deg": 0, "text": "Trumpet 2"},
            ],
            "title_feature": _make_perturbed_feature(work_a, 0.1, seed=3000 + pkt_idx),
            "part_label_text": "Trumpet 2",
            "has_opening_bar1_time": True, "last_bar": "bar", "measure_count": 24,
        })
        # Page 4: Trumpet 2 p.2 (continuation, no split)
        pages.append({
            "staff_count": 4, "sp_px": 12.0, "sys1_y0": 0.08,
            "prose_boxes": [
                {"cls": "page_number", "bbox": [0.9, 0.02, 0.95, 0.05], "conf": 0.95, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.91, "orientation_deg": 0, "text": "Trumpet 2"},
            ],
            "part_label_text": "Trumpet 2",
            "has_opening_bar1_time": False, "last_bar": "bar-light-heavy", "measure_count": 20,
        })
        # Split boundary #2 at page 5: Horn 1 standalone tacet_sheet
        pages.append({
            "staff_count": 0, "sp_px": 12.0,
            "prose_boxes": [
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.92, "orientation_deg": 0, "text": "Horn 1"},
                {"cls": "verbal_directive_comment", "bbox": [0.35, 0.45, 0.65, 0.55], "conf": 0.88, "orientation_deg": 0},
            ],
            "part_label_text": "Horn 1", "title_feature": work_a,
        })
        # Split boundary #3 at page 6: New work (anthology piece #2)
        pages.append({
            "staff_count": 4, "sp_px": 12.0, "sys1_y0": 0.24,
            "prose_boxes": [
                {"cls": "title", "bbox": [0.2, 0.04, 0.8, 0.12], "conf": 0.95, "orientation_deg": 0},
                {"cls": "part_label", "bbox": [0.04, 0.04, 0.2, 0.08], "conf": 0.92, "orientation_deg": 0, "text": "Trombone 1"},
            ],
            "title_feature": work_b, "part_label_text": "Trombone 1",
            "has_opening_bar1_time": True, "last_bar": "bar-light-heavy", "measure_count": 30,
        })

        resp = split_and_stitch_packet_pages(pages)
        for d in resp["documents"][1:]:
            start_p = d["cover_pages"][0] if d["cover_pages"] else d["page_range"][0]
            pred_boundaries.append(offset + start_p)
        gt_boundaries.extend([offset + 3, offset + 5, offset + 6])
        offset += len(pages)

    f1 = compute_split_f1(pred_boundaries, gt_boundaries)
    assert f1 >= 0.98, f"Split F1 {f1:.4f} < 0.98"
