"""CPU-only unit tests for VARIANCE.md v3 trainer guards (§4.2 P0 do_archival, §4.4 aug ramp, §5.1 repeat cap)."""

from __future__ import annotations

from collections import Counter
import random
import sys
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_uni_v2  # noqa: E402
import uni_omr  # noqa: E402


def _make_staff_page(width: int = 192, height: int = 256, parchment: bool = False) -> Image.Image:
    bg = (232, 218, 192) if parchment else (248, 246, 242)
    ink = (92, 74, 58) if parchment else (30, 30, 30)
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    for sys_y in (48, 112, 176):
        for line_i in range(5):
            y = sys_y + line_i * 5
            arr[y : y + 2, 16 : width - 16] = ink
    return Image.fromarray(arr, mode="RGB")


def _write_dummy_bekern(path: Path) -> Path:
    path.write_text(
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# (a) [P0] VARIANCE.md §4.2: do_archival NEVER called on synth_hw or real_hw_*
# ---------------------------------------------------------------------------


def test_real_hw_photo_aug_domains_includes_gold_and_aliases():
    for dom in (
        "real_hw_gold",
        "real_hw_archival",
        "real_hw_stitched",
        "real_hw_pseudo",
        "real_hw",
        "rism_pseudo",
        "pseudo_hw",
    ):
        assert dom in uni_omr._REAL_HW_PHOTO_AUG_DOMAINS, f"Missing {dom} from _REAL_HW_PHOTO_AUG_DOMAINS"
    assert uni_omr.classify_fullpage_bucket("D:/tmp/gold/ms_001.png", "real_hw_gold") == "real_hw"
    assert uni_omr.classify_fullpage_bucket("D:/tmp/sim/p_001.png", "hw_sim") == "synth_hw"


@pytest.mark.parametrize(
    "domain",
    ["real_hw_gold", "real_hw_archival", "real_hw_stitched", "real_hw_pseudo", "real_hw", "rism_pseudo", "pseudo_hw"],
)
def test_p0_real_hw_domains_never_call_apply_online_augment_or_do_archival(tmp_path: Path, domain: str):
    img_path = tmp_path / f"{domain}_page_001.png"
    _make_staff_page(parchment=True).save(img_path)
    bek_path = _write_dummy_bekern(tmp_path / f"{domain}_s00.txt")

    ds = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], domain)],
        fullpage_max_dim=192,
        augment=True,
        aug_prob=1.0,
        real_hw_photo_aug_prob=1.0,
    )
    with mock.patch.object(
        uni_omr, "apply_real_hw_phone_photo_augment", wraps=uni_omr.apply_real_hw_phone_photo_augment
    ) as m_hw_photo, mock.patch.object(
        uni_omr, "apply_online_augment", wraps=uni_omr.apply_online_augment
    ) as m_online:
        random.seed(123)
        for _ in range(15):
            item = ds[0]
            assert item["domain"] == domain
        assert m_hw_photo.call_count == 15
        assert m_online.call_count == 0


@pytest.mark.parametrize("domain", ["synth_hw", "hw_sim", "hw"])
def test_p0_synth_hw_passes_hw_archival_prob_zero_and_never_runs_do_archival(tmp_path: Path, domain: str):
    img_path = tmp_path / f"{domain}_page_001.png"
    _make_staff_page(parchment=True).save(img_path)
    bek_path = _write_dummy_bekern(tmp_path / f"{domain}_s00.txt")

    ds = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], domain)],
        fullpage_max_dim=192,
        augment=True,
        aug_prob=1.0,
    )
    seen_hw_archival_probs = []
    orig_fn = uni_omr.apply_online_augment

    def _spy_apply(*args, **kwargs):
        seen_hw_archival_probs.append(kwargs.get("hw_archival_prob"))
        return orig_fn(*args, **kwargs)

    with mock.patch.object(uni_omr, "apply_online_augment", side_effect=_spy_apply), mock.patch.object(
        uni_omr, "_apply_archival_verse_block"
    ) as m_verse, mock.patch.object(
        uni_omr, "_apply_archival_watermark_stain"
    ) as m_stain, mock.patch.object(
        uni_omr, "_apply_archival_border_and_colorbar"
    ) as m_border:
        random.seed(2026)
        for _ in range(40):
            _ = ds[0]

    assert len(seen_hw_archival_probs) == 40
    assert all(p == 0.0 for p in seen_hw_archival_probs), f"Expected hw_archival_prob=0.0, got {set(seen_hw_archival_probs)}"
    assert m_verse.call_count == 0
    assert m_stain.call_count == 0
    assert m_border.call_count == 0


def test_p0_hw_strip_dataset_passes_hw_archival_prob_zero(tmp_path: Path):
    img_path = tmp_path / "hw_strip_001.png"
    _make_staff_page(width=256, height=96, parchment=True).save(img_path)
    bek_path = _write_dummy_bekern(tmp_path / "hw_strip_001-bekern.txt")

    ds = uni_omr.UniStripDataset(
        [(img_path, bek_path)],
        strip_height=96,
        max_strip_width=256,
        augment=True,
        aug_prob=1.0,
        kind="hw_strip",
    )
    seen_probs = []
    orig_fn = uni_omr.apply_online_augment

    def _spy(*args, **kwargs):
        seen_probs.append(kwargs.get("hw_archival_prob"))
        return orig_fn(*args, **kwargs)

    with mock.patch.object(uni_omr, "apply_online_augment", side_effect=_spy):
        random.seed(99)
        for _ in range(15):
            _ = ds[0]

    assert len(seen_probs) == 15
    assert all(p == 0.0 for p in seen_probs)


# ---------------------------------------------------------------------------
# (b) [P1] VARIANCE.md §4.4: Step-based augmentation curriculum ramp
# ---------------------------------------------------------------------------


def test_aug_curriculum_ramp_schedule_math_across_milestones():
    # Stage 2 full-page milestones: 0%, 20%, 50%, 85%, 100%
    st0 = uni_omr.compute_aug_curriculum_state(0.00, base_aug_prob=0.75, stage="fullpage")
    st20 = uni_omr.compute_aug_curriculum_state(0.20, base_aug_prob=0.75, stage="fullpage")
    st50 = uni_omr.compute_aug_curriculum_state(0.50, base_aug_prob=0.75, stage="fullpage")
    st85 = uni_omr.compute_aug_curriculum_state(0.85, base_aug_prob=0.75, stage="fullpage")
    st100 = uni_omr.compute_aug_curriculum_state(1.00, base_aug_prob=0.75, stage="fullpage")

    assert st0["severity"] == pytest.approx(0.0)
    assert st20["severity"] == pytest.approx(0.0)
    assert st50["severity"] == pytest.approx((0.50 - 0.20) / (0.85 - 0.20))
    assert st85["severity"] == pytest.approx(1.0)
    assert st100["severity"] == pytest.approx(0.50)

    # Monotonic linear ramp 20% -> 85% and 0.5x cooldown 85% -> 100%
    assert 0.0 < st50["severity"] < st85["severity"]
    assert st100["severity"] == pytest.approx(0.5 * st85["severity"])

    # Clean fraction ALWAYS >= 0.35 (even when base_aug_prob=0.95)
    for sf in (0.0, 0.10, 0.20, 0.50, 0.70, 0.85, 0.925, 1.0):
        st = uni_omr.compute_aug_curriculum_state(sf, base_aug_prob=0.95, stage="fullpage")
        assert st["clean_frac"] >= 0.35 - 1e-9, f"clean_frac violated at sf={sf}: {st}"
        assert st["aug_prob"] <= 0.65 + 1e-9

    # Warmup (<=20%) holds aug_prob <= 0.50
    assert st0["aug_prob"] <= 0.50 + 1e-9
    assert st20["aug_prob"] <= 0.50 + 1e-9
    # Peak at 85% reaches 0.65 (clean=0.35)
    assert st85["aug_prob"] == pytest.approx(0.65)
    assert st85["clean_frac"] == pytest.approx(0.35)

    # Stage 1 (strip) always stays mild (severity=0.0, aug_prob <= 0.50)
    for sf in (0.0, 0.5, 1.0):
        st_s1 = uni_omr.compute_aug_curriculum_state(sf, base_aug_prob=0.75, stage="strip")
        assert st_s1["severity"] == pytest.approx(0.0)
        assert st_s1["aug_prob"] <= 0.50 + 1e-9
        assert st_s1["clean_frac"] >= 0.50 - 1e-9


def test_aug_curriculum_severity_zero_blocks_extreme_clutter_and_low_jpeg():
    arr = np.asarray(_make_staff_page(256, 320, parchment=False), dtype=np.uint8)
    seen_jpeg_qs = []
    orig_jpeg = uni_omr._fast_jpeg_roundtrip

    def _spy_jpeg(im, q):
        seen_jpeg_qs.append(int(q))
        return orig_jpeg(im, q)

    with mock.patch.object(uni_omr, "_apply_composer_scratchouts") as m_scratch, mock.patch.object(
        uni_omr, "_apply_corner_sticky_note"
    ) as m_sticky, mock.patch.object(uni_omr, "_fast_jpeg_roundtrip", side_effect=_spy_jpeg):
        for s in range(40):
            _ = uni_omr.apply_online_augment(
                arr,
                rng=random.Random(1000 + s),
                is_hw=True,
                hw_archival_prob=0.0,
                aug_severity=0.0,
            )

    assert m_scratch.call_count == 0, "Stage 1 / sev=0 must have 0% scratch-outs"
    assert m_sticky.call_count == 0, "Stage 1 / sev=0 must have 0% heavy corner occluders"
    assert seen_jpeg_qs, "Expected some JPEG calls"
    assert min(seen_jpeg_qs) >= 72, f"Stage 1 / sev=0 must keep JPEG q >= 72, got min={min(seen_jpeg_qs)}"


def test_dataset_aug_curriculum_step_updates_shared_state(tmp_path: Path):
    img_path = tmp_path / "printed_p01.png"
    _make_staff_page(parchment=False).save(img_path)
    bek_path = _write_dummy_bekern(tmp_path / "printed_s00.txt")

    ds = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], "printed")],
        fullpage_max_dim=192,
        augment=True,
        aug_prob=0.75,
        aug_curriculum_ramp=True,
    )
    ds.set_aug_curriculum_step(0.85)
    assert ds._aug_severity == pytest.approx(1.0)
    assert ds.aug_prob == pytest.approx(0.65)

    seen_sevs = []
    orig_fn = uni_omr.apply_online_augment

    def _spy(*args, **kwargs):
        seen_sevs.append(kwargs.get("aug_severity"))
        return orig_fn(*args, **kwargs)

    ds.set_aug_curriculum_step(1.0)
    with mock.patch.object(uni_omr, "apply_online_augment", side_effect=_spy):
        random.seed(7)
        for _ in range(30):
            _ = ds[0]

    assert seen_sevs, "Expected apply_online_augment to fire"
    assert all(s == pytest.approx(0.50) for s in seen_sevs)


# ---------------------------------------------------------------------------
# (c) [P1] VARIANCE.md §5.1: Post-sampler repeat cap & repeat-stats logging
# ---------------------------------------------------------------------------


def test_repeat_cap_prevents_extreme_repeat_collapse():
    # Build an imbalanced corpus mimicking 65x-144x real_hw_archival repeat collapse:
    # 10 archival real_hw images vs 5000 synth_hw & printed images in a 10,000-row epoch.
    pairs = []
    for i in range(10):
        pairs.append((Path(f"D:/tmp/gold/arch_{i}.png"), [], "real_hw_gold"))
    for i in range(500):
        pairs.append((Path(f"D:/tmp/stitched/real_hw_stitched_{i}.png"), [], "real_hw_stitched"))
    for i in range(4000):
        pairs.append((Path(f"D:/tmp/hw-sim-v05/shw_{i}.png"), [], "synth_hw"))
    for i in range(2000):
        pairs.append((Path(f"D:/tmp/verovio/mr_{i}.png"), [], "multi_renderer_printed"))
    for i in range(300):
        pairs.append((Path(f"D:/tmp/c-8vb/rare_{i}.png"), [], "rare_printed"))
    for i in range(100):
        pairs.append((Path(f"D:/tmp/neg_control/nc_{i}.png"), [], "neg_control"))

    # 1. Uncapped (default max_image_repeats=0): preserves legacy behavior & detects 140x collapse
    s_uncapped = train_uni_v2.ArchivalStratifiedFullPageSampler(
        pairs, epoch_size=10000, preset="v7_hw85_full", max_image_repeats=0
    )
    stats_u = s_uncapped.compute_repeat_stats()
    assert stats_u["max_image_repeats_cap"] == 0
    assert stats_u["uncapped_max_repeats"] >= 100
    assert stats_u["capped_buckets"] == {}
    ep_u = s_uncapped.sample_epoch(random.Random(42))
    assert len(ep_u) == 10000
    assert uni_omr.compute_epoch_repeat_stats(ep_u)["max_repeats"] >= 100

    # 2. Capped (max_image_repeats=4 per VARIANCE.md §5.1): NO unique image exceeds 4x!
    s_capped = train_uni_v2.ArchivalStratifiedFullPageSampler(
        pairs, epoch_size=10000, preset="v7_hw85_full", max_image_repeats=4
    )
    stats_c = s_capped.compute_repeat_stats()
    assert stats_c["max_image_repeats_cap"] == 4
    assert stats_c["effective_max_repeats"] <= 4
    assert "real_hw_archival" in stats_c["capped_buckets"]
    assert stats_c["capped_buckets"]["real_hw_archival"]["effective_quota"] == 40

    ep_c = s_capped.sample_epoch(random.Random(42))
    assert len(ep_c) == s_capped.epoch_size == stats_c["effective_epoch_size"]
    ep_stats = uni_omr.compute_epoch_repeat_stats(ep_c)
    assert ep_stats["max_repeats"] <= 4
    assert ep_stats["over_4x_images"] == 0

    counts = Counter(ep_c)
    assert max(counts.values()) <= 4

    # 3. MultiScaleBatchSampler respects capped epoch_size cleanly
    bs = uni_omr.MultiScaleBatchSampler(
        num_samples=len(pairs),
        batch_size=8,
        base_dim=1280,
        shuffle=True,
        seed=42,
        stratified_sampler=s_capped,
    )
    flat_idxs = [idx for batch in bs for idx, _dim in batch]
    assert len(flat_idxs) == s_capped.epoch_size
    assert max(Counter(flat_idxs).values()) <= 4


def test_cli_flags_default_off_and_opt_in():
    p_v2 = train_uni_v2.build_arg_parser()
    a_v2_def = p_v2.parse_args([])
    assert a_v2_def.aug_curriculum_ramp is False
    assert a_v2_def.max_image_repeats == 0

    a_v2_on = p_v2.parse_args(["--aug-curriculum-ramp", "--max-image-repeats", "4"])
    assert a_v2_on.aug_curriculum_ramp is True
    assert a_v2_on.max_image_repeats == 4

    p_v1 = uni_omr.build_arg_parser()
    a_v1_def = p_v1.parse_args([])
    assert a_v1_def.aug_curriculum_ramp is False
    assert a_v1_def.max_image_repeats == 0

    a_v1_on = p_v1.parse_args(["--aug-curriculum-ramp", "--max-image-repeats", "4"])
    assert a_v1_on.aug_curriculum_ramp is True
    assert a_v1_on.max_image_repeats == 4


# ---------------------------------------------------------------------------
# (d) R1 Review Fixes: uni_omr_v2, uni_omr, eval_uni_suite31, struct_mbr, GRPO
# ---------------------------------------------------------------------------


def test_v2_generate_vocab_746_filters_text_open_ids_and_skips_dead_mtp_draft():
    import torch
    import bekern_full
    from uni_omr_v2 import UniOMRv2Net

    cfg = train_uni_v2.uni_omr_v2_tiny(
        bekern_full=True,
        vocab_size=746,
        pad_id=bekern_full.PAD_ID,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        sys_id=bekern_full.SYS_ID,
        music_vocab_end=bekern_full.MUSIC_VOCAB_END,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        mode_gate_conf_thresh=0.99,
    )
    model = UniOMRv2Net(cfg).eval()
    assert model.text_mode_gate is not None
    # Force gate_block=True so scatter_ is exercised on vocab_size=746 (<part_name>=746 must be filtered).
    with torch.no_grad():
        model.text_mode_gate.weight.zero_()
        model.text_mode_gate.bias.fill_(-10.0)

    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    with mock.patch.object(model, "draft_mtp_tokens", wraps=model.draft_mtp_tokens) as m_draft:
        seq = model.generate(img, max_len=4, use_mtp_draft=True)
    assert seq.shape[0] == 1 and seq.shape[1] >= 2
    assert m_draft.call_count == 0


def test_apply_online_augment_hw_default_archival_zero_and_empty_domain_hw_path(tmp_path: Path):
    arr = np.asarray(_make_staff_page(256, 320, parchment=True), dtype=np.uint8)
    with mock.patch.object(uni_omr, "_apply_archival_verse_block") as m_verse, mock.patch.object(
        uni_omr, "_apply_archival_watermark_stain"
    ) as m_stain, mock.patch.object(
        uni_omr, "_apply_archival_border_and_colorbar"
    ) as m_border:
        for s in range(40):
            _ = uni_omr.apply_online_augment(arr, rng=random.Random(500 + s), is_hw=True)
    assert m_verse.call_count == 0
    assert m_stain.call_count == 0
    assert m_border.call_count == 0

    # Empty domain on a hw-sim path must still be detected as HW via classify_fullpage_bucket.
    hw_dir = tmp_path / "hw-sim-v05"
    hw_dir.mkdir()
    img_path = hw_dir / "page_001.png"
    _make_staff_page(parchment=True).save(img_path)
    bek_path = _write_dummy_bekern(hw_dir / "page_001_s00.txt")
    ds = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], "")],
        fullpage_max_dim=192,
        augment=True,
        aug_prob=1.0,
    )
    seen = []
    orig_fn = uni_omr.apply_online_augment

    def _spy(*args, **kwargs):
        seen.append((kwargs.get("is_hw"), kwargs.get("hw_archival_prob")))
        return orig_fn(*args, **kwargs)

    with mock.patch.object(uni_omr, "apply_online_augment", side_effect=_spy):
        random.seed(11)
        for _ in range(10):
            _ = ds[0]
    assert len(seen) == 10
    assert all(is_hw is True and p == 0.0 for is_hw, p in seen)


def test_eval_decoders_sys_id_265_and_fsa_beat_metrics_and_nc_mbr_guard():
    import torch
    import bekern_full
    import decode_flags
    import eval_uni_suite31 as E
    import struct_mbr

    # 1. _vocab_spec(265) unpacks sys_id=264 even though tok_to_id does not contain "<sys>".
    _, _, _, sys_id_265, tok_to_id_265, _ = E._vocab_spec(265)
    assert sys_id_265 == 264
    assert "<sys>" not in tok_to_id_265

    # 2. compute_fsa_beat_metrics mirrors trim_truncated_tokens (text spans, tup-open, <multirest>).
    toks_l3 = [
        "<schema:full>",
        "clef-G-2",
        "key+0",
        "time-4-4",
        "<dir>",
        "Allegro",
        "ma",
        "non",
        "troppo",
        "</text_span>",
        "tup-open-3:2",
        "quarter",
        "C",
        "4",
        "quarter",
        "D",
        "4",
        "quarter",
        "E",
        "4",
        "tup-close",
        "half",
        "F",
        "4",
        "bar",
        "multirest-4",
        "bar",
    ]
    m = E.compute_fsa_beat_metrics(toks_l3, hit_eos=True, bekern_decode_ok=True)
    assert m["broken_steps"] == 0
    assert m["n_bars"] == 2

    # 3. Clean NC abstention ([BOS, EOS]) returns acceptance_rate=None in generate_mtp_spec
    #    and does NOT trigger 3x MBR in struct_mbr.should_trigger_struct_mbr.
    class _DummyEosModel:
        def __init__(self, vocab_size: int = 265):
            self.cfg = type("Cfg", (), {"vocab_size": vocab_size, "bekern_full": False})()
            self.mtp_heads = [object(), object()]
            _, _, self.eos_id, _, _, _ = E._vocab_spec(vocab_size)

        def encode_image(self, images, keep_ratio_override=None, return_aux=False):
            return torch.zeros((images.shape[0], 4, 8)), None, {}

        def decode_tokens(self, ids, memory=None, return_mtp=False, past_kvs=None, use_cache=True, **kw):
            B, T = ids.shape
            logits = torch.full((B, T, self.cfg.vocab_size), -10.0)
            logits[:, :, self.eos_id] = 10.0
            mtp = [logits.clone() for _ in self.mtp_heads] if return_mtp else []
            return logits, mtp, past_kvs

    seq, stats = E.generate_mtp_spec(_DummyEosModel(265), torch.zeros((1, 3, 32, 32)), max_len=16)
    assert stats["draft_proposed"] == 0
    assert stats["acceptance_rate"] is None

    nc_meta = {
        "hit_eos": True,
        "mean_logprob": -0.01,
        "mtp_acc": stats["acceptance_rate"],
        "sys_count_pred": 0.05,
        "emitted_sys": 0,
        "rest_bar_excess": 0,
        "toks": [],
    }
    assert struct_mbr.should_trigger_struct_mbr(nc_meta) is False
    # Even legacy callers passing mtp_acc=0.0 on clean NC abstention must not trigger 3x MBR.
    assert struct_mbr.should_trigger_struct_mbr({**nc_meta, "mtp_acc": 0.0}) is False

    # 4. text_mode_gate blocks text-span open tokens in generate_constrained & generate_mtp_spec.
    open_tid = sorted(t for t in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS if t < 746)[0]

    class _DummyGatedModel:
        def __init__(self):
            self.cfg = type(
                "Cfg",
                (),
                {"vocab_size": 746, "bekern_full": True, "mode_gate_conf_thresh": 0.80},
            )()
            self.mtp_heads = [object()]
            self.text_mode_gate = object()
            self._last_text_gate_prob = None
            self._last_text_gate_probs_seq = None
            self.step = 0

        def encode_image(self, images, keep_ratio_override=None, return_aux=False):
            self.step = 0
            return torch.zeros((images.shape[0], 4, 8)), None, {}

        def decode_tokens(self, ids, memory=None, return_mtp=False, past_kvs=None, use_cache=True, **kw):
            B, T = ids.shape
            logits = torch.full((B, T, 746), -10.0)
            # Prefer text-span open token, with EOS as second choice.
            logits[:, :, open_tid] = 10.0
            logits[:, :, bekern_full.EOS_ID] = 5.0
            # Gate prob 0.10 < 0.80 => must mask out open_tid and fall back to EOS!
            self._last_text_gate_probs_seq = torch.full((B, T), 0.10)
            self._last_text_gate_prob = torch.full((B,), 0.10)
            mtp = [logits.clone()] if return_mtp else []
            return logits, mtp, past_kvs

    gm = _DummyGatedModel()
    seq_c = E.generate_constrained(gm, torch.zeros((1, 3, 32, 32)), max_len=4)
    assert open_tid not in seq_c[0].tolist()
    seq_m, _ = E.generate_mtp_spec(gm, torch.zeros((1, 3, 32, 32)), max_len=4, use_grammar=True)
    assert open_tid not in seq_m[0].tolist()

    # 5. DecodeGuard max_sys_overrun applies on 265-vocab models (sys_id=264).
    class _DummySysModel:
        def __init__(self):
            self.cfg = type("Cfg", (), {"vocab_size": 265, "bekern_full": False})()
            self.mtp_heads = []

        def encode_image(self, images, keep_ratio_override=None, return_aux=False):
            return torch.zeros((images.shape[0], 4, 8)), None, {}

        def decode_tokens(self, ids, memory=None, return_mtp=False, past_kvs=None, use_cache=True, **kw):
            B, T = ids.shape
            logits = torch.full((B, T, 265), -10.0)
            logits[:, :, 264] = 10.0  # <sys>
            logits[:, :, 263] = 5.0   # <eos>
            if past_kvs is None:
                k = torch.zeros((B, 1, 4, 8))
                v = torch.zeros((B, 1, 4, 8))
                past_kvs = [(None, (k, v))]
            return logits, [], past_kvs

    dguard = decode_flags.DecodeGuardConfig(max_sys_overrun=0)
    sm = _DummySysModel()
    seq_g = E.generate_constrained(sm, torch.zeros((1, 3, 32, 32)), max_len=6, decode_guard_cfg=dguard, expected_sys_count=1.0)
    assert 264 not in seq_g[0].tolist()
    seq_ilms, _ = E.generate_conf_gated_ilms(sm, torch.zeros((1, 3, 32, 32)), mem_blank=None, max_len=6, decode_guard_cfg=dguard, expected_sys_count=1.0)
    assert 264 not in seq_ilms[0].tolist()
    seq_mtp, _ = E.generate_mtp_spec(sm, torch.zeros((1, 3, 32, 32)), max_len=6, use_grammar=True, decode_guard_cfg=dguard, expected_sys_count=1.0)
    assert 264 not in seq_mtp[0].tolist()
    seq_bm = E.generate_beam(sm, torch.zeros((1, 3, 32, 32)), max_len=6, beam_size=1, use_grammar=True, decode_guard_cfg=dguard, expected_sys_count=1.0)
    assert 264 not in seq_bm[0].tolist()


def test_grpo_rlvr_vocab_autodetect_deterministic_logprobs_and_schema_nc(tmp_path: Path):
    import torch
    import bekern_full
    import train_grpo_rlvr as grpo
    from uni_omr_v2 import UniOMRv2Net

    # 1. Auto-detect vocab_size=746 from --init-from so it is NOT expanded to 747.
    ckpt_746 = tmp_path / "init_746.pt"
    torch.save({"cfg": {"vocab_size": 746, "bekern_full": True}, "model": {}}, str(ckpt_746))
    args = grpo.build_arg_parser().parse_args(
        ["--preset", "tiny", "--bekern-full", "--init-from", str(ckpt_746)]
    )
    cfg_746 = grpo.build_config_from_args(args)
    assert cfg_746.vocab_size == 746
    assert cfg_746.bekern_full is True

    # 2. _prepare_ref honors is_neg_control=True even when ref_clean is ["<schema:full>"].
    pr1 = grpo._prepare_ref(["<schema:full>"], is_neg_control=True)
    assert pr1.is_neg_control is True
    pr2 = grpo._prepare_ref(["<schema:full>"])
    assert pr2.is_neg_control is True
    rew_ok = grpo.compute_omr_sequence_reward(["<schema:full>"], ["<schema:full>"], is_neg_control=True)
    assert rew_ok["reward"] == pytest.approx(1.0)
    rew_fp = grpo.compute_omr_sequence_reward(["<schema:full>", "quarter", "C", "4"], ["<schema:full>"], is_neg_control=True)
    assert rew_fp["reward"] < 0.0

    # 3. compute_v2_sequence_logprobs eliminates train/eval dropout/RoPE-jitter/mixstyle mismatch
    #    and preserves gradients when model is in train() mode.
    torch.manual_seed(7)
    cfg_t = train_uni_v2.uni_omr_v2_tiny(
        dropout=0.3,
        rope_jitter=0.15,
        mixstyle_prob=0.8,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = UniOMRv2Net(cfg_t)
    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    seq_ids = torch.tensor([[[cfg_t.resolved_bos_id(), 1, 2, cfg_t.resolved_eos_id()]]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        lp_eval = grpo.compute_v2_sequence_logprobs(model, images, seq_ids)

    model.train()
    lp_train = grpo.compute_v2_sequence_logprobs(model, images, seq_ids)
    assert model.training is True
    assert torch.allclose(lp_train, lp_eval, atol=1e-5, rtol=1e-5)
    lp_train.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def test_r2_fixes_resume_vocab_grad_ckpt_eval_mbr_part_name_and_grpo_resume(tmp_path: Path, monkeypatch):
    import json
    import types
    import torch
    from PIL import Image
    import bekern_full
    import eval_uni_suite31 as E
    import eval_sys_gate
    import dual_verifier
    import struct_mbr
    import train_grpo_rlvr as grpo
    import uni_omr_v2
    from uni_omr_v2 import UniOMRv2Net

    # 1. train_uni_v2._build_cfg_from_args preserves 746-vocab from --resume (cfg and tok_emb fallback)
    cfg_746_ref = train_uni_v2._build_cfg_from_args(
        train_uni_v2.build_arg_parser().parse_args(["--preset", "tiny", "--bekern-full"])
    )
    cfg_746_ref.vocab_size = 746
    m_746 = UniOMRv2Net(cfg_746_ref)
    ckpt_746_cfg = tmp_path / "resume_746_cfg.pt"
    torch.save({"cfg": {"vocab_size": 746, "bekern_full": True}, "model": m_746.state_dict()}, str(ckpt_746_cfg))
    ckpt_746_sd = tmp_path / "resume_746_sd_only.pt"
    torch.save({"model": m_746.state_dict()}, str(ckpt_746_sd))

    for ckpt_p in (ckpt_746_cfg, ckpt_746_sd):
        args_res = train_uni_v2.build_arg_parser().parse_args(
            ["--preset", "tiny", "--bekern-full", "--resume", str(ckpt_p)]
        )
        cfg_res = train_uni_v2._build_cfg_from_args(args_res)
        assert cfg_res.vocab_size == 746
        assert cfg_res.bekern_full is True
        m_loaded = UniOMRv2Net(cfg_res)
        m_loaded.load_state_dict(m_746.state_dict(), strict=True)

    # 2. uni_omr_v2 grad_checkpoint stays active inside model.eval() during GRPO compute_v2_sequence_logprobs
    ckpt_calls = []
    real_grad_ckpt = uni_omr_v2._grad_ckpt

    def _spy_grad_ckpt(*args, **kwargs):
        ckpt_calls.append(1)
        return real_grad_ckpt(*args, **kwargs)

    monkeypatch.setattr(uni_omr_v2, "_grad_ckpt", _spy_grad_ckpt)
    cfg_gc = train_uni_v2.uni_omr_v2_tiny(
        grad_checkpoint=True,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    m_gc = UniOMRv2Net(cfg_gc)
    imgs_gc = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    seq_gc = torch.tensor([[[cfg_gc.resolved_bos_id(), 1, 2, cfg_gc.resolved_eos_id()]]], dtype=torch.long)
    m_gc.train()
    lp_gc = grpo.compute_v2_sequence_logprobs(m_gc, imgs_gc, seq_gc)
    assert len(ckpt_calls) > 0, "Expected _grad_ckpt to fire inside compute_v2_sequence_logprobs even under model.eval()"
    lp_gc.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_gc.parameters())
    monkeypatch.setattr(uni_omr_v2, "_grad_ckpt", real_grad_ckpt)

    # 3a. compute_fsa_beat_metrics and trim_truncated_tokens detect bekern-full-only tokens without <schema:full>
    full_only_toks = ["clef-G-2", "time-4-4", "quarter", "C", "4", "fing-1", "quarter", "D", "4", "half", "E", "4", "bar"]
    fsa_m = E.compute_fsa_beat_metrics(full_only_toks, hit_eos=True, bekern_decode_ok=True)
    assert fsa_m["broken_steps"] == 0
    trimmed = E.trim_truncated_tokens(full_only_toks + ["quarter", "F"])
    assert trimmed == full_only_toks

    # 3b. generate_beam, generate_conf_gated_ilms, and _decode_single_view wire text_mode_gate + _decode_utf8_text_span + router_info
    open_id = bekern_full.FULL_TOKEN_TO_ID["<tempo>"]
    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    eos_id = bekern_full.EOS_ID

    class _DummyTextSpanModel:
        def __init__(self, gate_prob_val: float):
            self.cfg = types.SimpleNamespace(
                vocab_size=bekern_full.FULL_VOCAB_SIZE,
                bekern_full=True,
                mode_gate_conf_thresh=0.70,
            )
            self.tok_emb_text = object()
            self.lm_head_text = object()
            self.text_mode_gate = object()
            self.sys_count_head = object()
            self._gate_prob_val = gate_prob_val
            self._last_text_gate_prob = None
            self.span_calls = []

        def encode_image(self, images, keep_ratio_override=None, return_aux=False):
            B = int(images.shape[0])
            aux = {"sys_count_pred": torch.full((B, 1), 2.5)} if return_aux else None
            return torch.zeros((B, 4, 8)), aux, {}

        def _slice_mem_batch(self, mem, b):
            return mem[b : b + 1]

        def _slice_past_kvs_batch(self, past_kvs, b):
            return past_kvs

        def _decode_utf8_text_span(self, mem_b, coord_b, max_len=128, past_kvs_b=None, open_tok_id=None):
            self.span_calls.append(int(open_tok_id))
            return [bekern_full.TEXT_BOS_ID, ord("A"), ord("l"), ord("l"), bekern_full.TEXT_EOS_ID]

        def decode_tokens(self, ids, memory=None, return_mtp=False, past_kvs=None, use_cache=True, **kw):
            B, T = ids.shape
            logits = torch.full((B, T, bekern_full.FULL_VOCAB_SIZE), -10.0)
            for b in range(B):
                last_tok = int(ids[b, -1].item())
                if last_tok == bekern_full.BOS_ID:
                    logits[b, -1, open_id] = 10.0
                    logits[b, -1, eos_id] = 5.0
                elif last_tok == open_id:
                    logits[b, -1, close_id] = 10.0
                else:
                    logits[b, -1, eos_id] = 10.0
            self._last_text_gate_prob = torch.full((B,), self._gate_prob_val)
            if past_kvs is None:
                k = torch.zeros((B, 1, 4, 8))
                v = torch.zeros((B, 1, 4, 8))
                past_kvs = [(None, (k, v))]
            return logits, [], past_kvs

    # Gate blocks <tempo> when gate_prob < 0.70
    m_block = _DummyTextSpanModel(gate_prob_val=0.20)
    seq_b_blk, info_b_blk = E.generate_beam(m_block, torch.zeros((1, 3, 32, 32)), max_len=6, beam_size=2, use_grammar=False, return_info=True)
    assert open_id not in seq_b_blk[0].tolist()
    assert info_b_blk["text_spans"] == []

    m_block2 = _DummyTextSpanModel(gate_prob_val=0.20)
    seq_i_blk, st_i_blk = E.generate_conf_gated_ilms(m_block2, torch.zeros((1, 3, 32, 32)), mem_blank=None, max_len=6, use_grammar=False, return_stats=True)
    assert open_id not in seq_i_blk[0].tolist()
    assert st_i_blk["router_info"]["text_spans"] == []

    # Gate allows <tempo> when gate_prob >= 0.70, decodes span and forces </text_span>
    m_allow = _DummyTextSpanModel(gate_prob_val=0.90)
    seq_b_ok, info_b_ok = E.generate_beam(m_allow, torch.zeros((1, 3, 32, 32)), max_len=6, beam_size=2, use_grammar=False, return_info=True)
    assert open_id in seq_b_ok[0].tolist() and close_id in seq_b_ok[0].tolist()
    assert len(info_b_ok["text_spans"]) == 1
    assert m_allow.span_calls == [open_id]

    m_allow2 = _DummyTextSpanModel(gate_prob_val=0.90)
    aux_out: dict = {}
    dummy_args = types.SimpleNamespace(
        max_len=6,
        use_grammar=False,
        strict_grammar=False,
        use_mtp_spec=False,
        eos_min_sys_ratio=0.0,
        max_rest_run=0,
        max_sys_overrun=-1,
        rest_penalty=0.0,
        no_sys_head_for_guard=False,
    )
    seq_sv, _, _, _ = E._decode_single_view(
        m_allow2,
        m_allow2.cfg,
        torch.zeros((1, 3, 32, 32)),
        dummy_args,
        torch.device("cpu"),
        use_bf16=False,
        beam_size=1,
        beam_length_penalty=0.6,
        measure_beam_size=1,
        ilms_alpha=0.40,
        ilms_conf_thr=0.85,
        mem_blank=torch.zeros((1, 4, 8)),
        aux_out=aux_out,
    )
    assert open_id in seq_sv[0].tolist() and close_id in seq_sv[0].tolist()
    assert aux_out["sys_count_pred"] == pytest.approx(2.5)
    assert len(aux_out["text_spans"]) == 1

    # 4. struct_mbr._score_candidate uses excess consecutive rest bars when rest_bar_excess_unreferenced=True
    scattered_toks = ["bar-rest", "bar", "quarter", "C", "4", "bar", "bar-rest", "bar", "quarter", "D", "4", "bar", "bar-rest", "bar"]
    sc_scattered = struct_mbr._score_candidate(
        {"toks": scattered_toks, "hit_eos": True, "rest_bar_excess": 8, "rest_bar_excess_unreferenced": True},
        mean_pairwise_lcs=1.0,
    )
    assert sc_scattered["rbe_penalty"] == 0.0

    consec5_toks = ["bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar"]
    sc_consec = struct_mbr._score_candidate(
        {"toks": consec5_toks, "hit_eos": True, "rest_bar_excess": 0, "rest_bar_excess_unreferenced": True},
        mean_pairwise_lcs=1.0,
    )
    expected_pen = struct_mbr.WEIGHT_RBE_PENALTY * (5 - (struct_mbr.TRIGGER_CONSEC_REST_BARS_MIN - 1))
    assert sc_consec["rbe_penalty"] == pytest.approx(expected_pen)

    # 5. <part_name> in eval_sys_gate._TEXT_SPAN_OPEN_TOKENS & dual_verifier._DV_TEXT_SPAN_OPENS
    assert "<part_name>" in eval_sys_gate._TEXT_SPAN_OPEN_TOKENS
    assert "<part_name>" in eval_sys_gate._NON_TAIL_EXACT
    assert "<part_name>" in dual_verifier._DV_TEXT_SPAN_OPENS
    assert dual_verifier._count_chunk_measures(["clef-G2", "quarter", "C", "4", "bar", "<part_name>", "Violin", "I", "</text_span>"]) == 1

    # 6. train_grpo_rlvr --resume-from continues from start_step + 1 and preserves vocab_size=746
    img_path = tmp_path / "page.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(str(img_path))
    bk_path = tmp_path / "page.bekern"
    bk_path.write_text("clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps({"image": str(img_path), "bekerns": [str(bk_path)]}) + "\n", encoding="utf-8")

    out_dir = tmp_path / "grpo_out"
    args_save = grpo.build_arg_parser().parse_args(
        ["--preset", "tiny", "--max-mem-tokens", "64", "--manifest", str(manifest_path), "--out-dir", str(out_dir)]
    )
    cfg_grpo = grpo.build_config_from_args(args_save)
    m_grpo = UniOMRv2Net(cfg_grpo)
    opt_grpo = torch.optim.AdamW(m_grpo.parameters(), lr=1e-5)
    saved_step5 = grpo.save_grpo_checkpoint(out_dir, m_grpo, opt_grpo, step=5, args=args_save)

    args_resume = grpo.build_arg_parser().parse_args(
        [
            "--preset", "tiny",
            "--max-mem-tokens", "64",
            "--manifest", str(manifest_path),
            "--out-dir", str(out_dir),
            "--resume-from", str(saved_step5),
            "--max-steps", "6",
            "--save-every", "1",
            "--group-size", "2",
            "--max-len", "8",
            "--max-width", "64",
            "--max-height", "64",
            "--no-grammar",
        ]
    )
    grpo.train_grpo_rlvr(args_resume)
    assert (out_dir / "step_000006.pt").is_file()
    assert not (out_dir / "step_000001.pt").is_file()
    ckpt6 = torch.load(str(out_dir / "step_000006.pt"), map_location="cpu", weights_only=False)
    assert int(ckpt6["step"]) == 6

    args_res_746 = grpo.build_arg_parser().parse_args(
        ["--preset", "tiny", "--bekern-full", "--resume-from", str(ckpt_746_cfg)]
    )
    assert grpo.build_config_from_args(args_res_746).vocab_size == 746


# ---------------------------------------------------------------------------
# (e) Pre-bekern-full runtime defense-in-depth (--require-bekern-full-gt & L3 clamp)
# ---------------------------------------------------------------------------


def test_runtime_require_bekern_full_gt_and_l3_poison_auto_clamp(tmp_path: Path, capsys):
    import json
    import bekern_full as bf

    # 1. CLI flags default False and opt-in True on both train_uni_v2 and uni_omr
    assert train_uni_v2.build_arg_parser().parse_args([]).require_bekern_full_gt is False
    assert train_uni_v2.build_arg_parser().parse_args(["--require-bekern-full-gt"]).require_bekern_full_gt is True
    assert uni_omr.build_arg_parser().parse_args([]).require_bekern_full_gt is False
    assert uni_omr.build_arg_parser().parse_args(["--require-bekern-full-gt"]).require_bekern_full_gt is True

    # Build 4 real fixture rows on disk
    img_full = tmp_path / "pure_full.png"
    img_poison = tmp_path / "poison_l3.png"
    img_v2a = tmp_path / "legacy_v2a.png"
    img_nc = tmp_path / "neg_control_001.png"
    for p in (img_full, img_poison, img_v2a, img_nc):
        _make_staff_page(width=128, height=128).save(p)

    bek_full = tmp_path / "pure_full_s00.txt"
    bek_full.write_text("<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")
    bek_poison = tmp_path / "poison_s00.txt"
    bek_poison.write_text("clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")
    bek_v2a = tmp_path / "legacy_v2a_s00.txt"
    bek_v2a.write_text("<schema:v2a> clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")

    mf = tmp_path / "mixed_manifest.jsonl"
    recs = [
        {"image": str(img_full), "bekerns": [str(bek_full)], "domain": "printed", "bekern_version": "full", "layer_mask": 15, "source_id": "src_full"},
        {"image": str(img_poison), "bekerns": [str(bek_poison)], "domain": "printed", "bekern_version": "full", "layer_mask": 15, "source_id": "src_poison"},
        {"image": str(img_v2a), "bekerns": [str(bek_v2a)], "domain": "hw_sim", "bekern_version": "v2a", "layer_mask": 14, "source_id": "src_legacy"},
        {"image": str(img_nc), "bekerns": [], "domain": "neg_control", "bekern_version": "full", "layer_mask": 15, "source_id": "src_nc"},
    ]
    mf.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # 2. train_uni_v2.load_fullpage_manifest_rows(require_bekern_full_gt=True) drops pre-full rows & logs by source
    rows_all = train_uni_v2.load_fullpage_manifest_rows(mf, require_bekern_full_gt=False)
    assert len(rows_all) == 4
    rows_strict = train_uni_v2.load_fullpage_manifest_rows(mf, require_bekern_full_gt=True)
    assert len(rows_strict) == 2
    kept_names = {p[0].name for p in rows_strict}
    assert kept_names == {"pure_full.png", "neg_control_001.png"}
    out_strict = capsys.readouterr().out
    assert "dropped 2 pre-bekern-full rows" in out_strict
    assert "src_poison" in out_strict and "src_legacy" in out_strict

    # 3. UniFullPageDataset(require_bekern_full_gt=True) filters pairs & logs exact dropped counts by source
    ds_strict = uni_omr.UniFullPageDataset(
        rows_all,
        fullpage_max_dim=128,
        augment=False,
        bekern_full=True,
        require_bekern_full_gt=True,
    )
    assert len(ds_strict) == 2
    assert sum(ds_strict.dropped_non_bekern_full_counts.values()) == 2

    # 4. Always-on L3 poison auto-clamp (even with require_bekern_full_gt=False):
    #    poisoned music row (layer_mask=15, bekern_version="full", lacking <schema:full>) MUST clamp to <= 14
    #    with a loud [WARN], while pure bekern-full and neg_control retain layer_mask=15.
    ds_guard = uni_omr.UniFullPageDataset(
        rows_all,
        fullpage_max_dim=128,
        augment=False,
        bekern_full=True,
        require_bekern_full_gt=False,
    )
    _ = capsys.readouterr()  # clear buffer
    item_full = ds_guard[0]
    item_poison = ds_guard[1]
    item_v2a = ds_guard[2]
    item_nc = ds_guard[3]

    assert item_full["layer_mask"] == 15
    assert item_poison["layer_mask"] == 14
    assert (item_poison["layer_mask"] & bf.LAYER_BIT_L3) == 0
    assert bf.FULL_TOKEN_TO_ID["<schema:full>"] not in item_poison["seq"].tolist()
    assert item_v2a["layer_mask"] == 14
    assert item_nc["layer_mask"] == 15
    assert ds_guard._l3_poison_clamped_count == 1
    out_guard = capsys.readouterr().out
    assert "[WARN]" in out_guard and "auto-clamped" in out_guard


# ---------------------------------------------------------------------------
# (f) text_mode_gate pos_weight=32.0 BCE & --mode-gate-thresh eval override
# ---------------------------------------------------------------------------


def test_text_mode_gate_bce_uses_pos_weight_32_for_positive_gradient():
    import torch
    import bekern_full as bf
    import uni_omr_v2

    cfg_pos = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        vocab_size=bf.FULL_VOCAB_SIZE,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bf.TEXT_VOCAB_SIZE,
        max_mem_tokens=64,
        n_bg_summary=2,
    )
    assert cfg_pos.text_mode_gate_pos_weight == pytest.approx(32.0)

    model_pos = uni_omr_v2.UniOMRv2Net(cfg_pos)
    assert model_pos.text_mode_gate is not None
    assert model_pos.text_mode_gate.bias.item() == pytest.approx(-2.0)

    cfg_unw = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        vocab_size=bf.FULL_VOCAB_SIZE,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bf.TEXT_VOCAB_SIZE,
        max_mem_tokens=64,
        n_bg_summary=2,
        text_mode_gate_pos_weight=1.0,
    )
    model_unw = uni_omr_v2.UniOMRv2Net(cfg_unw)

    open_tid = sorted(bf.TEXT_SPAN_OPEN_TOKEN_IDS)[0]
    non_open_tid = bf.FULL_TOKEN_TO_ID["bar"]
    targets = torch.tensor([[non_open_tid, open_tid, non_open_tid, non_open_tid]], dtype=torch.long)
    layer_masks = torch.tensor([15], dtype=torch.long)
    dummy_logits = torch.zeros((1, 4, bf.FULL_VOCAB_SIZE), dtype=torch.float32)

    gate_logits_pos = torch.full((1, 4), -2.0, dtype=torch.float32, requires_grad=True)
    losses_pos = model_pos.compute_loss(
        {"logits": dummy_logits, "text_gate_logits": gate_logits_pos, "router_info": {"saliency_loss": torch.tensor(0.0)}},
        targets,
        layer_masks=layer_masks,
        text_gate_loss_weight=1.0,
    )
    losses_pos["text_gate_loss"].backward()
    grad_pos = gate_logits_pos.grad.detach().clone()

    gate_logits_unw = torch.full((1, 4), -2.0, dtype=torch.float32, requires_grad=True)
    losses_unw = model_unw.compute_loss(
        {"logits": dummy_logits, "text_gate_logits": gate_logits_unw, "router_info": {"saliency_loss": torch.tensor(0.0)}},
        targets,
        layer_masks=layer_masks,
        text_gate_loss_weight=1.0,
    )
    losses_unw["text_gate_loss"].backward()
    grad_unw = gate_logits_unw.grad.detach().clone()

    # Positive (text-open) position gradient scales by exactly pos_weight=32.0; negative positions unchanged
    assert grad_pos[0, 1].item() < 0.0
    assert grad_unw[0, 1].item() < 0.0
    assert (grad_pos[0, 1] / grad_unw[0, 1]).item() == pytest.approx(32.0, rel=1e-4)
    assert grad_pos[0, 0].item() == pytest.approx(grad_unw[0, 0].item(), rel=1e-4)
    assert grad_pos[0, 2].item() == pytest.approx(grad_unw[0, 2].item(), rel=1e-4)


def test_northstar_infer_mode_gate_thresh_cli_and_context_manager():
    from types import SimpleNamespace
    import eval_uni_northstar_infer as nsi

    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.mode_gate_thresh is None

    args_zero = nsi.build_args(base + ["--mode-gate-thresh", "0.0"])
    assert args_zero.mode_gate_thresh == pytest.approx(0.0)

    args_low = nsi.build_args(base + ["--mode-gate-thresh", "0.15"])
    assert args_low.mode_gate_thresh == pytest.approx(0.15)

    model_cfg = SimpleNamespace(mode_gate_conf_thresh=0.75)
    standalone_cfg = SimpleNamespace(mode_gate_conf_thresh=0.75)
    model = SimpleNamespace(cfg=model_cfg)

    # None cleanly no-ops
    with nsi.override_eval_mode_gate_thresh(model, standalone_cfg, None):
        assert model_cfg.mode_gate_conf_thresh == pytest.approx(0.75)
        assert standalone_cfg.mode_gate_conf_thresh == pytest.approx(0.75)

    # 0.0 is a valid override (disables gate masking) and restores cleanly
    with nsi.override_eval_mode_gate_thresh(model, standalone_cfg, 0.0):
        assert model_cfg.mode_gate_conf_thresh == pytest.approx(0.0)
        assert standalone_cfg.mode_gate_conf_thresh == pytest.approx(0.0)
    assert model_cfg.mode_gate_conf_thresh == pytest.approx(0.75)
    assert standalone_cfg.mode_gate_conf_thresh == pytest.approx(0.75)

    # Restores cleanly even on exception
    with pytest.raises(RuntimeError, match="boom"):
        with nsi.override_eval_mode_gate_thresh(model, standalone_cfg, 0.15):
            assert model_cfg.mode_gate_conf_thresh == pytest.approx(0.15)
            assert standalone_cfg.mode_gate_conf_thresh == pytest.approx(0.15)
            raise RuntimeError("boom")
    assert model_cfg.mode_gate_conf_thresh == pytest.approx(0.75)
    assert standalone_cfg.mode_gate_conf_thresh == pytest.approx(0.75)

    summ = nsi.build_ns_flags_summary(
        {},
        n_pages=0,
        n_ok_rust=0,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
        mode_gate_thresh=0.15,
    )
    assert summ["mode_gate_thresh"] == pytest.approx(0.15)



