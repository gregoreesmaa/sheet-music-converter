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
