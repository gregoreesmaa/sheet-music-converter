#!/usr/bin/env python3
"""Automated Post-Hoc Inference Decode-Guard & Resolution/Router/Rewind HPO Sweep.

Implements ``EXP-HPO-01`` (7 decode guards) and ``EXP-HPO-04`` (resolution,
router threshold, Bar-KV-Rewind, and remaining decode guards) against
``eval_uni_northstar_infer.py`` with:
  * Deterministic anti-overfit split generator (``build_anti_overfit_splits``):
    stratified ``tune_split`` (~80 music pages + all 24/24 NC pages) vs.
    untouched ``holdout_split`` (~181 music pages) across CDR/ALS/RWP/HWM.
  * Stage-1 1D coordinate sweep + Stage-2 top-K interaction grid.
  * ``--dry-run`` mode printing exact trial commands and split stats without
    launching GPU work.
  * ``--shard-idx`` / ``--num-shards`` forwarding for Kaggle ``2xT4`` FP16
    sharded execution.
  * Ranked ``hpo_leaderboard.json`` enforcing ``24/24 NC PASS`` and
    ``holdout_split`` non-regression.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_INFER_SCRIPT = SCRIPT_DIR / "eval_uni_northstar_infer.py"

CANONICAL_DOMAINS: Tuple[str, ...] = ("CDR", "ALS", "RWP", "HWM")


@dataclass(frozen=True)
class KnobSpec:
    """Definition of one post-hoc inference knob mapped to ``eval_uni_northstar_infer.py``."""

    name: str
    cli_flag: str
    kind: str  # "float", "int", "bool"
    default: Any
    sweep_values: Tuple[Any, ...]
    suite: str  # "hpo01" or "hpo04"
    coupled_flags: Tuple[Tuple[str, Any], ...] = ()

    def to_cli_tokens(self, value: Any) -> List[str]:
        """Convert a knob value into exact ``eval_uni_northstar_infer.py`` CLI tokens."""
        tokens: List[str] = []
        if self.kind == "bool":
            if bool(value):
                tokens.append(self.cli_flag)
                for c_flag, c_val in self.coupled_flags:
                    if isinstance(c_val, bool):
                        if c_val:
                            tokens.append(c_flag)
                    elif c_val is not None:
                        tokens.extend([c_flag, str(c_val)])
            return tokens
        if value is None:
            # Special case: header_staff_cap_margin=None means disable (-1 on CLI).
            if self.name == "header_staff_cap_margin":
                return [self.cli_flag, "-1"]
            return []
        for c_flag, c_val in self.coupled_flags:
            if isinstance(c_val, bool):
                if c_val:
                    tokens.append(c_flag)
            elif c_val is not None:
                tokens.extend([c_flag, str(c_val)])
        if self.kind == "int":
            tokens.extend([self.cli_flag, str(int(value))])
        elif self.kind == "float":
            tokens.extend([self.cli_flag, f"{float(value):g}"])
        else:
            tokens.extend([self.cli_flag, str(value)])
        return tokens


SWEEP_KNOBS: Dict[str, KnobSpec] = {
    # ---- EXP-HPO-01: 7 primary decode guards ----
    "eos_penalty": KnobSpec(
        name="eos_penalty",
        cli_flag="--eos-penalty",
        kind="float",
        default=8.0,
        sweep_values=(4.0, 6.0, 8.0, 10.0, 12.0),
        suite="hpo01",
    ),
    "eos_retry_penalty": KnobSpec(
        name="eos_retry_penalty",
        cli_flag="--eos-retry-penalty",
        kind="float",
        default=20.0,
        sweep_values=(14.0, 20.0, 26.0),
        suite="hpo01",
    ),
    "eos_retry_min_frac": KnobSpec(
        name="eos_retry_min_frac",
        cli_flag="--eos-retry-min-frac",
        kind="float",
        default=0.15,
        sweep_values=(0.15, 0.25, 0.35, 0.45, 0.55),
        suite="hpo01",
    ),
    "max_consec_rest_bars": KnobSpec(
        name="max_consec_rest_bars",
        cli_flag="--max-consec-rest-bars",
        kind="int",
        default=8,
        sweep_values=(4, 6, 8, 12),
        suite="hpo01",
    ),
    "header_staff_cap_margin": KnobSpec(
        name="header_staff_cap_margin",
        cli_flag="--header-staff-cap-margin",
        kind="int",
        default=1,
        sweep_values=(0, 1, 2, -1),
        suite="hpo01",
    ),
    "mode_gate_conf_thresh": KnobSpec(
        name="mode_gate_conf_thresh",
        cli_flag="--mode-gate-thresh",
        kind="float",
        default=0.75,
        sweep_values=(0.55, 0.65, 0.75, 0.85),
        suite="hpo01",
    ),
    # ---- EXP-HPO-04: Resolution, router, Bar-KV-Rewind, remaining guards ----
    "max_dim": KnobSpec(
        name="max_dim",
        cli_flag="--max-dim",
        kind="int",
        default=1536,
        sweep_values=(1408, 1536, 1664, 1792),
        suite="hpo04",
    ),
    "min_max_dim": KnobSpec(
        name="min_max_dim",
        cli_flag="--min-max-dim",
        kind="int",
        default=1280,
        sweep_values=(1152, 1280),
        suite="hpo04",
    ),
    "area_budget": KnobSpec(
        name="area_budget",
        cli_flag="--area-budget",
        kind="bool",
        default=False,
        sweep_values=(False, True),
        suite="hpo04",
    ),
    "area_budget_max_edge": KnobSpec(
        name="area_budget_max_edge",
        cli_flag="--area-budget-max-edge",
        kind="int",
        default=2048,
        sweep_values=(1792, 2048, 2304),
        suite="hpo04",
        coupled_flags=(("--area-budget", True),),
    ),
    "router_eval_thr": KnobSpec(
        name="router_eval_thr",
        cli_flag="--router-eval-thr",
        kind="float",
        default=None,
        sweep_values=(0.03, 0.05, 0.07, 0.10),
        suite="hpo04",
    ),
    "max_mem_tokens": KnobSpec(
        name="max_mem_tokens",
        cli_flag="--max-mem-tokens",
        kind="int",
        default=8192,
        sweep_values=(6144, 8192, 10240),
        suite="hpo04",
    ),
    "router_percentile_border_thr": KnobSpec(
        name="router_percentile_border_thr",
        cli_flag="--router-percentile-border-thr",
        kind="bool",
        default=False,
        sweep_values=(False, True),
        suite="hpo04",
    ),
    "bar_kv_rewind": KnobSpec(
        name="bar_kv_rewind",
        cli_flag="--bar-kv-rewind",
        kind="bool",
        default=False,
        sweep_values=(False, True),
        suite="hpo04",
    ),
    "bar_kv_rewind_max_per_page": KnobSpec(
        name="bar_kv_rewind_max_per_page",
        cli_flag="--bar-kv-rewind-max-per-page",
        kind="int",
        default=3,
        sweep_values=(2, 3, 5),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "bar_kv_rewind_beam": KnobSpec(
        name="bar_kv_rewind_beam",
        cli_flag="--bar-kv-rewind-beam",
        kind="int",
        default=4,
        sweep_values=(2, 4, 6),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "bar_kv_rewind_max_bar_toks": KnobSpec(
        name="bar_kv_rewind_max_bar_toks",
        cli_flag="--bar-kv-rewind-max-bar-toks",
        kind="int",
        default=64,
        sweep_values=(48, 64, 96),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "bar_kv_rewind_visual_kl": KnobSpec(
        name="bar_kv_rewind_visual_kl",
        cli_flag="--bar-kv-rewind-visual-kl",
        kind="bool",
        default=False,
        sweep_values=(False, True),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "rewind_visual_kl_thr": KnobSpec(
        name="rewind_visual_kl_thr",
        cli_flag="--rewind-visual-kl-thr",
        kind="float",
        default=None,
        sweep_values=(0.15, 0.30, 0.50),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True), ("--bar-kv-rewind-visual-kl", True)),
    ),
    "loop_dice_thr": KnobSpec(
        name="loop_dice_thr",
        cli_flag="--bar-kv-rewind-loop-dice-thr",
        kind="float",
        default=0.90,
        sweep_values=(0.85, 0.90, 0.95),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "max_lp_drop": KnobSpec(
        name="max_lp_drop",
        cli_flag="--bar-kv-rewind-max-lp-drop",
        kind="float",
        default=1.8,
        sweep_values=(1.2, 1.8, 2.5),
        suite="hpo04",
        coupled_flags=(("--bar-kv-rewind", True),),
    ),
    "all_rest_gate": KnobSpec(
        name="all_rest_gate",
        cli_flag="--all-rest-gate",
        kind="bool",
        default=False,
        sweep_values=(False, True),
        suite="hpo04",
    ),
    "all_rest_max_bars": KnobSpec(
        name="all_rest_max_bars",
        cli_flag="--all-rest-max-bars",
        kind="int",
        default=3,
        sweep_values=(2, 3),
        suite="hpo04",
        coupled_flags=(("--all-rest-gate", True),),
    ),
    "all_rest_penalty": KnobSpec(
        name="all_rest_penalty",
        cli_flag="--all-rest-penalty",
        kind="float",
        default=10.0,
        sweep_values=(8.0, 10.0, 14.0),
        suite="hpo04",
        coupled_flags=(("--all-rest-gate", True),),
    ),
    "eos_min_sys_gap": KnobSpec(
        name="eos_min_sys_gap",
        cli_flag="--eos-min-sys-gap",
        kind="int",
        default=2,
        sweep_values=(1, 2, 3),
        suite="hpo04",
    ),
    "eos_min_tokens_per_sys": KnobSpec(
        name="eos_min_tokens_per_sys",
        cli_flag="--eos-min-tokens-per-sys",
        kind="int",
        default=180,
        sweep_values=(120, 180),
        suite="hpo04",
    ),
    "max_in_sys_measure_repeat": KnobSpec(
        name="max_in_sys_measure_repeat",
        cli_flag="--max-in-sys-measure-repeat",
        kind="int",
        default=3,
        sweep_values=(0, 2, 3, 4),
        suite="hpo04",
    ),
    "soft_sys_overrun_penalty": KnobSpec(
        name="soft_sys_overrun_penalty",
        cli_flag="--soft-sys-overrun-penalty",
        kind="float",
        default=0.0,
        sweep_values=(0.0, 2.0, 5.0),
        suite="hpo04",
    ),
}

HPO01_KNOBS: Tuple[str, ...] = (
    "eos_penalty",
    "eos_retry_penalty",
    "eos_retry_min_frac",
    "max_consec_rest_bars",
    "header_staff_cap_margin",
    "mode_gate_conf_thresh",
)

HPO04_CORE_KNOBS: Tuple[str, ...] = (
    "max_dim",
    "router_eval_thr",
    "bar_kv_rewind",
    "all_rest_gate",
)

HPO04_ALL_KNOBS: Tuple[str, ...] = tuple(
    k for k, spec in SWEEP_KNOBS.items() if spec.suite == "hpo04"
)


def is_negative_control_page(page: Mapping[str, Any]) -> bool:
    """Return True if a NorthStar manifest page record is a negative control (NC)."""
    if bool(page.get("is_negative_control", False)):
        return True
    dom = str(page.get("domain", "") or "").strip().upper()
    tier = str(page.get("complexity_tier", "") or "").strip().upper()
    if dom in ("NC", "NEG_CONTROL", "NEGATIVE_CONTROL"):
        return True
    if tier in ("NC", "NEG_CONTROL", "NEGATIVE_CONTROL"):
        return True
    return False


def _stable_sort_key(page_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{page_id}".encode("utf-8")).hexdigest()
    return f"{digest}:{page_id}"


def _allocate_stratified_counts(
    group_sizes: Mapping[str, int],
    target_total: int,
) -> Dict[str, int]:
    """Proportional largest-remainder allocation summing to ``target_total``."""
    total = sum(group_sizes.values())
    if total == 0 or target_total <= 0:
        return {k: 0 for k in group_sizes}
    target_total = min(int(target_total), total)
    exact = {k: (v * target_total) / float(total) for k, v in group_sizes.items()}
    floors = {k: int(math.floor(val)) for k, val in exact.items()}
    rem = target_total - sum(floors.values())
    # Largest remainder; tie-break deterministically by key name.
    order = sorted(
        group_sizes.keys(),
        key=lambda k: (-(exact[k] - floors[k]), k),
    )
    for k in order:
        if rem <= 0:
            break
        if floors[k] < group_sizes[k]:
            floors[k] += 1
            rem -= 1
    return floors


def build_anti_overfit_splits(
    manifest_path: str | Path,
    seed: int = 42,
    *,
    tune_music_target: Optional[int] = None,
    tune_frac: float = 80.0 / 261.0,
    out_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Deterministically partition a NorthStar manifest into ``tune_split`` and ``holdout_split``.

    Rules (anti-overfit contract):
      1. All negative-control (NC) pages (e.g. 24/24) are ALWAYS included in
         ``tune_split`` so every sweep arm enforces ``24/24 NC PASS``.
      2. Music pages are stratified by ``domain`` (``CDR``, ``ALS``, ``RWP``,
         ``HWM``, plus any additional domain) using deterministic SHA-256 hash
         ordering keyed by ``seed``.
      3. ``tune_split`` music pages (~80 on a 261-music-page manifest) and
         ``holdout_split`` music pages (~181) have strictly ZERO overlap.
      4. When ``out_dir`` is provided, writes ``tune_manifest.json`` and
         ``holdout_manifest.json`` preserving the manifest envelope.
    """
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    pages = list(manifest.get("pages", []))

    nc_pages: List[Dict[str, Any]] = []
    music_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in pages:
        if is_negative_control_page(rec):
            nc_pages.append(rec)
        else:
            dom = str(rec.get("domain", "UNKNOWN") or "UNKNOWN").strip().upper()
            music_by_domain[dom].append(rec)

    n_music = sum(len(v) for v in music_by_domain.values())
    if tune_music_target is None:
        target = int(round(n_music * float(tune_frac)))
    else:
        target = max(0, min(int(tune_music_target), n_music))

    group_sizes = {dom: len(recs) for dom, recs in sorted(music_by_domain.items())}
    alloc = _allocate_stratified_counts(group_sizes, target)

    tune_music: List[Dict[str, Any]] = []
    holdout_music: List[Dict[str, Any]] = []
    domain_counts: Dict[str, Dict[str, int]] = {}

    for dom in sorted(music_by_domain.keys()):
        recs = sorted(
            music_by_domain[dom],
            key=lambda r: _stable_sort_key(str(r["page_id"]), int(seed)),
        )
        k = alloc[dom]
        t_slice = recs[:k]
        h_slice = recs[k:]
        tune_music.extend(t_slice)
        holdout_music.extend(h_slice)
        domain_counts[dom] = {
            "total": len(recs),
            "tune": len(t_slice),
            "holdout": len(h_slice),
        }

    # Preserve deterministic page_id ordering inside each split.
    nc_sorted = sorted(nc_pages, key=lambda r: str(r["page_id"]))
    tune_pages = sorted(tune_music, key=lambda r: str(r["page_id"])) + nc_sorted
    holdout_pages = sorted(holdout_music, key=lambda r: str(r["page_id"]))

    tune_music_ids = [str(r["page_id"]) for r in sorted(tune_music, key=lambda r: str(r["page_id"]))]
    holdout_music_ids = [str(r["page_id"]) for r in holdout_pages]
    nc_ids = [str(r["page_id"]) for r in nc_sorted]

    result: Dict[str, Any] = {
        "seed": int(seed),
        "manifest_path": str(mpath),
        "n_total_pages": len(pages),
        "n_music_pages": n_music,
        "n_nc_pages": len(nc_sorted),
        "n_tune_music": len(tune_music_ids),
        "n_tune_total": len(tune_pages),
        "n_holdout_music": len(holdout_music_ids),
        "domain_counts": domain_counts,
        "tune_music_ids": tune_music_ids,
        "holdout_music_ids": holdout_music_ids,
        "nc_ids": nc_ids,
        "tune_pages": tune_pages,
        "holdout_pages": holdout_pages,
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        gt_all = manifest.get("ground_truth_files")

        def _make_sub_manifest(sub_pages: List[Dict[str, Any]], tag: str) -> Dict[str, Any]:
            sub = {k: v for k, v in manifest.items() if k not in ("pages", "ground_truth_files")}
            sub["pages"] = sub_pages
            sub["hpo_split_tag"] = tag
            sub["hpo_split_seed"] = int(seed)
            if isinstance(gt_all, Mapping):
                keep_ids = {str(p["page_id"]) for p in sub_pages}
                sub["ground_truth_files"] = {
                    pid: path for pid, path in gt_all.items() if pid in keep_ids
                }
            return sub

        tune_mpath = od / "tune_manifest.json"
        holdout_mpath = od / "holdout_manifest.json"
        tune_mpath.write_text(
            json.dumps(_make_sub_manifest(tune_pages, "tune_split"), indent=2),
            encoding="utf-8",
        )
        holdout_mpath.write_text(
            json.dumps(_make_sub_manifest(holdout_pages, "holdout_split"), indent=2),
            encoding="utf-8",
        )
        result["tune_manifest_path"] = str(tune_mpath)
        result["holdout_manifest_path"] = str(holdout_mpath)

    return result


def resolve_knobs(suite: str = "hpo01", custom_knobs: Optional[Sequence[str]] = None) -> List[str]:
    """Return ordered list of knob names for a suite or explicit knob list."""
    if custom_knobs:
        out: List[str] = []
        for raw in custom_knobs:
            k = raw.strip()
            if not k:
                continue
            if k not in SWEEP_KNOBS:
                raise ValueError(f"Unknown HPO knob '{k}'. Valid knobs: {sorted(SWEEP_KNOBS)}")
            if k not in out:
                out.append(k)
        return out
    s = suite.strip().lower()
    if s == "hpo01":
        return list(HPO01_KNOBS)
    if s == "hpo04":
        return list(HPO04_ALL_KNOBS)
    if s == "hpo04_core":
        return list(HPO04_CORE_KNOBS)
    if s == "all":
        return list(HPO01_KNOBS) + [k for k in HPO04_ALL_KNOBS if k not in HPO01_KNOBS]
    raise ValueError(f"Unknown suite '{suite}'. Choose from: hpo01, hpo04, hpo04_core, all.")


def _canonical_param_key(params: Mapping[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    return tuple(sorted((str(k), params[k]) for k in params))


def _format_val_slug(val: Any) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if val is None:
        return "none"
    if isinstance(val, float):
        return f"{val:g}".replace(".", "p").replace("-", "m")
    return str(val).replace("-", "m")


def generate_stage1_trials(
    knobs: Sequence[str],
    *,
    baseline_overrides: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate Stage-1 1D coordinate sweep trials around baseline defaults."""
    base_params: Dict[str, Any] = {}
    if baseline_overrides:
        base_params.update(dict(baseline_overrides))

    trials: List[Dict[str, Any]] = [
        {
            "trial_id": "s1_baseline",
            "stage": 1,
            "varied_knob": None,
            "params": dict(base_params),
        }
    ]
    seen = {_canonical_param_key(base_params)}

    for knob_name in knobs:
        if knob_name not in SWEEP_KNOBS:
            raise ValueError(f"Unknown knob: {knob_name}")
        spec = SWEEP_KNOBS[knob_name]
        base_val = base_params.get(knob_name, spec.default)
        for val in spec.sweep_values:
            if val == base_val:
                continue
            cand = dict(base_params)
            cand[knob_name] = val
            sig = _canonical_param_key(cand)
            if sig in seen:
                continue
            seen.add(sig)
            trials.append(
                {
                    "trial_id": f"s1_{knob_name}_{_format_val_slug(val)}",
                    "stage": 1,
                    "varied_knob": knob_name,
                    "params": cand,
                }
            )
    return trials


def generate_stage2_trials(
    stage1_results: Sequence[Mapping[str, Any]],
    *,
    top_k_knobs: int = 3,
    top_k_values: int = 2,
    max_arms: int = 6,
    baseline_overrides: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build Stage-2 top-K interaction grid from NC-passing Stage-1 results.

    Selects the top ``top_k_knobs`` knobs with the highest positive ``tune_ns``
    gain over baseline, takes up to ``top_k_values`` best-performing values per
    knob, and emits joint multi-knob combinations (capped at ``max_arms``),
    deduplicated against Stage-1 configs.
    """
    base_params = dict(baseline_overrides or {})
    baseline_score: Optional[float] = None
    seen_stage1 = set()

    by_knob: Dict[str, List[Tuple[float, Any]]] = defaultdict(list)
    for rec in stage1_results:
        params = dict(rec.get("params") or {})
        seen_stage1.add(_canonical_param_key(params))
        nc_pass = _is_nc_pass(rec)
        score = _extract_tune_score(rec)
        if rec.get("trial_id") == "s1_baseline" or rec.get("varied_knob") is None:
            if score is not None:
                baseline_score = float(score)
            continue
        if not nc_pass or score is None:
            continue
        vk = str(rec["varied_knob"])
        if vk in params:
            by_knob[vk].append((float(score), params[vk]))

    ref_score = baseline_score if baseline_score is not None else 0.0

    # Rank knobs by best gain over baseline.
    knob_gains: List[Tuple[float, str, List[Any]]] = []
    for knob_name, scored_vals in by_knob.items():
        scored_vals.sort(key=lambda x: (-x[0], str(x[1])))
        best_gain = scored_vals[0][0] - ref_score
        if best_gain <= 0.0:
            continue
        top_vals: List[Any] = []
        for s_val, v in scored_vals:
            if s_val > ref_score and v not in top_vals:
                top_vals.append(v)
            if len(top_vals) >= max(1, int(top_k_values)):
                break
        if top_vals:
            knob_gains.append((best_gain, knob_name, top_vals))

    knob_gains.sort(key=lambda x: (-x[0], x[1]))
    chosen = knob_gains[: max(1, int(top_k_knobs))]
    if len(chosen) < 2:
        return []

    knob_names = [k for _, k, _ in chosen]
    value_lists = [vals for _, _, vals in chosen]

    # Enumerate cartesian product ordered by rank index sum (best combinations first).
    indexed_combos: List[Tuple[int, Tuple[Any, ...]]] = []
    for idx_tuple in itertools.product(*(range(len(vs)) for vs in value_lists)):
        vals_tuple = tuple(value_lists[i][idx_tuple[i]] for i in range(len(knob_names)))
        indexed_combos.append((sum(idx_tuple), vals_tuple))
    indexed_combos.sort(key=lambda x: x[0])

    trials: List[Dict[str, Any]] = []
    seen = set(seen_stage1)
    for _, vals_tuple in indexed_combos:
        if len(trials) >= int(max_arms):
            break
        cand = dict(base_params)
        slug_parts: List[str] = []
        for k, v in zip(knob_names, vals_tuple):
            cand[k] = v
            slug_parts.append(f"{k}={_format_val_slug(v)}")
        sig = _canonical_param_key(cand)
        if sig in seen:
            continue
        seen.add(sig)
        trials.append(
            {
                "trial_id": f"s2_{len(trials) + 1:02d}_" + "__".join(slug_parts),
                "stage": 2,
                "varied_knob": ",".join(knob_names),
                "params": cand,
            }
        )
    return trials


def build_infer_command(
    ckpt: str | Path,
    manifest_path: str | Path,
    pred_dir: str | Path,
    trial_params: Mapping[str, Any],
    *,
    python_exe: str = sys.executable,
    eval_script: str | Path = EVAL_INFER_SCRIPT,
    shard_idx: int = 0,
    num_shards: int = 1,
    gated_no_dewarp: bool = True,
    extra_args: Optional[Sequence[str]] = None,
) -> List[str]:
    """Construct exact ``eval_uni_northstar_infer.py`` command line for a trial."""
    cmd: List[str] = [
        str(python_exe),
        "-u",
        str(eval_script),
        "--ckpt",
        str(ckpt),
        "--manifest",
        str(manifest_path),
        "--pred-dir",
        str(pred_dir),
    ]
    if gated_no_dewarp:
        cmd.append("--gated-no-dewarp")
    if int(num_shards) > 1 or int(shard_idx) != 0:
        cmd.extend(["--shard-idx", str(int(shard_idx)), "--num-shards", str(int(num_shards))])

    # Emit trial knob flags while deduplicating coupled flags (e.g. --bar-kv-rewind).
    emitted_flags: set[str] = set()
    for knob_name in sorted(trial_params.keys()):
        if knob_name not in SWEEP_KNOBS:
            raise ValueError(f"Unknown knob in trial_params: {knob_name}")
        spec = SWEEP_KNOBS[knob_name]
        tokens = spec.to_cli_tokens(trial_params[knob_name])
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.startswith("--"):
                has_val = (i + 1) < len(tokens) and not tokens[i + 1].startswith("--")
                if tok in emitted_flags:
                    i += 2 if has_val else 1
                    continue
                emitted_flags.add(tok)
                if has_val:
                    cmd.extend([tok, tokens[i + 1]])
                    i += 2
                else:
                    cmd.append(tok)
                    i += 1
            else:
                cmd.append(tok)
                i += 1

    if extra_args:
        cmd.extend(str(a) for a in extra_args)
    return cmd


def extract_infer_cli_args(cmd: Sequence[str]) -> List[str]:
    """Extract the argument slice passed to ``eval_uni_northstar_infer.py``."""
    for idx, tok in enumerate(cmd):
        if Path(str(tok)).name == "eval_uni_northstar_infer.py":
            return [str(t) for t in cmd[idx + 1 :]]
    raise ValueError("Command does not invoke eval_uni_northstar_infer.py")


def _is_nc_pass(rec: Mapping[str, Any]) -> bool:
    if "nc_pass" in rec:
        return bool(rec["nc_pass"])
    if "nc_passed" in rec and "nc_total" in rec:
        return int(rec["nc_total"]) > 0 and int(rec["nc_passed"]) == int(rec["nc_total"])
    if "nmhr" in rec and rec["nmhr"] is not None:
        return float(rec["nmhr"]) == 0.0
    return False


def _extract_tune_score(rec: Mapping[str, Any]) -> Optional[float]:
    for key in ("tune_ns", "ns_score", "score"):
        if rec.get(key) is not None:
            return float(rec[key])
    return None


def rank_leaderboard(
    trial_results: Sequence[Mapping[str, Any]],
    *,
    min_holdout_gain: float = 0.0,
    max_category_drop: float = 0.25,
    max_latency_overhead_frac: Optional[float] = 0.20,
    holdout_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Rank HPO trials enforcing ``24/24 NC PASS`` and ``holdout_split`` non-regression."""
    baseline_rec: Optional[Mapping[str, Any]] = None
    for rec in trial_results:
        if rec.get("is_baseline") or rec.get("trial_id") in ("s1_baseline", "baseline"):
            baseline_rec = rec
            break

    base_tune = _extract_tune_score(baseline_rec) if baseline_rec else None
    base_holdout = (
        float(baseline_rec["holdout_ns"])
        if baseline_rec and baseline_rec.get("holdout_ns") is not None
        else None
    )
    base_cats = dict(baseline_rec.get("category_scores") or {}) if baseline_rec else {}
    base_lat = (
        float(baseline_rec["mean_page_sec"])
        if baseline_rec and baseline_rec.get("mean_page_sec") is not None
        else None
    )

    eligible: List[Dict[str, Any]] = []
    disqualified: List[Dict[str, Any]] = []

    for raw in trial_results:
        rec = dict(raw)
        reasons: List[str] = []
        nc_ok = _is_nc_pass(rec)
        if not nc_ok:
            reasons.append("DISQUALIFIED_NC_FAIL")

        tune_ns = _extract_tune_score(rec)
        holdout_ns = float(rec["holdout_ns"]) if rec.get("holdout_ns") is not None else None

        if holdout_ns is not None and base_holdout is not None:
            if holdout_ns < base_holdout - float(holdout_tol):
                reasons.append("DISQUALIFIED_HOLDOUT_REGRESSION")
            elif (
                not (rec.get("is_baseline") or rec.get("trial_id") in ("s1_baseline", "baseline"))
                and (holdout_ns - base_holdout) < float(min_holdout_gain) - float(holdout_tol)
            ):
                reasons.append("BELOW_MIN_HOLDOUT_GAIN")

        cat_scores = rec.get("category_scores") or {}
        for dom, b_val in base_cats.items():
            if dom in cat_scores and cat_scores[dom] is not None:
                if float(cat_scores[dom]) < float(b_val) - float(max_category_drop) - 1e-9:
                    reasons.append(f"CATEGORY_DROP_{dom}")

        if (
            max_latency_overhead_frac is not None
            and base_lat is not None
            and base_lat > 0
            and rec.get("mean_page_sec") is not None
        ):
            overhead = (float(rec["mean_page_sec"]) - base_lat) / base_lat
            rec["latency_overhead_frac"] = round(overhead, 4)
            if overhead > float(max_latency_overhead_frac) + 1e-9:
                reasons.append("LATENCY_BUDGET_EXCEEDED")

        rec["nc_pass"] = nc_ok
        rec["tune_delta"] = (
            round(tune_ns - base_tune, 4)
            if (tune_ns is not None and base_tune is not None)
            else None
        )
        rec["holdout_delta"] = (
            round(holdout_ns - base_holdout, 4)
            if (holdout_ns is not None and base_holdout is not None)
            else None
        )
        rec["disqualification_reasons"] = reasons
        rec["status"] = "ELIGIBLE" if not reasons else reasons[0]

        if not reasons:
            eligible.append(rec)
        else:
            disqualified.append(rec)

    def _sort_key(r: Mapping[str, Any]) -> Tuple[float, float, str]:
        h = float(r["holdout_ns"]) if r.get("holdout_ns") is not None else -1e9
        t = _extract_tune_score(r)
        t_val = float(t) if t is not None else -1e9
        # Prefer holdout score when available across arms, else tune score.
        primary = h if r.get("holdout_ns") is not None else t_val
        return (-primary, -t_val, str(r.get("trial_id", "")))

    eligible.sort(key=_sort_key)
    disqualified.sort(key=_sort_key)

    for rank_idx, r in enumerate(eligible, 1):
        r["rank"] = rank_idx
    for r in disqualified:
        r["rank"] = None

    winner = eligible[0] if eligible else None
    return {
        "n_trials": len(trial_results),
        "n_eligible": len(eligible),
        "n_disqualified": len(disqualified),
        "baseline_trial_id": baseline_rec.get("trial_id") if baseline_rec else None,
        "winner": winner,
        "ranked_trials": eligible,
        "disqualified_trials": disqualified,
    }


def write_leaderboard(
    out_path: str | Path,
    trial_results: Sequence[Mapping[str, Any]],
    *,
    split_stats: Optional[Mapping[str, Any]] = None,
    **rank_kwargs: Any,
) -> Dict[str, Any]:
    """Rank trials and atomically write ``hpo_leaderboard.json``."""
    board = rank_leaderboard(trial_results, **rank_kwargs)
    if split_stats is not None:
        board["split_stats"] = {
            k: v
            for k, v in split_stats.items()
            if k not in ("tune_pages", "holdout_pages")
        }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(board, indent=2), encoding="utf-8")
    tmp.replace(p)
    return board


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Automated post-hoc decode-guard & inference HPO sweep (EXP-HPO-01 / EXP-HPO-04)."
    )
    ap.add_argument("--ckpt", required=True, help="Path to UniOMR checkpoint (.pt).")
    ap.add_argument("--manifest", required=True, help="Path to OMR-NorthStar manifest.json.")
    ap.add_argument("--out-dir", required=True, help="Output directory for splits, preds, and leaderboard.")
    ap.add_argument(
        "--suite",
        default="hpo01",
        choices=("hpo01", "hpo04", "hpo04_core", "all"),
        help="Predefined knob suite (default: hpo01).",
    )
    ap.add_argument(
        "--knobs",
        default=None,
        help="Optional comma-separated explicit knob names overriding --suite.",
    )
    ap.add_argument(
        "--stage",
        default="1",
        choices=("1", "2"),
        help="Sweep stage: 1 = coordinate sweep, 2 = top-K interaction grid (default: 1).",
    )
    ap.add_argument(
        "--stage1-results",
        default=None,
        help="Path to Stage-1 results JSON (required when --stage 2).",
    )
    ap.add_argument("--top-k-knobs", type=int, default=3)
    ap.add_argument("--top-k-values", type=int, default=2)
    ap.add_argument("--max-stage2-arms", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42, help="Deterministic anti-overfit split seed (default: 42).")
    ap.add_argument(
        "--tune-music-target",
        type=int,
        default=None,
        help="Optional exact music page count in tune_split (default: ~30.65%% = 80/261).",
    )
    ap.add_argument("--shard-idx", type=int, default=0, help="Forwarded --shard-idx for Kaggle 2xT4.")
    ap.add_argument("--num-shards", type=int, default=1, help="Forwarded --num-shards for Kaggle 2xT4.")
    ap.add_argument(
        "--gated-no-dewarp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include --gated-no-dewarp on eval_uni_northstar_infer.py commands (default: True).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Build splits, print exact trial commands & split stats, write dry_run_plan.json, and exit without launching GPU.",
    )
    ap.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra raw CLI argument forwarded to eval_uni_northstar_infer.py (repeatable).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_cli_parser()
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = build_anti_overfit_splits(
        args.manifest,
        seed=int(args.seed),
        tune_music_target=args.tune_music_target,
        out_dir=out_dir / "splits",
    )

    custom_knobs = [k.strip() for k in args.knobs.split(",")] if args.knobs else None
    knobs = resolve_knobs(args.suite, custom_knobs)

    if args.stage == "1":
        trials = generate_stage1_trials(knobs)
    else:
        if not args.stage1_results:
            ap.error("--stage1-results is required when --stage 2")
        s1_payload = json.loads(Path(args.stage1_results).read_text(encoding="utf-8"))
        s1_list = s1_payload.get("ranked_trials", s1_payload) if isinstance(s1_payload, dict) else s1_payload
        trials = generate_stage2_trials(
            s1_list,
            top_k_knobs=int(args.top_k_knobs),
            top_k_values=int(args.top_k_values),
            max_arms=int(args.max_stage2_arms),
        )

    tune_manifest = splits["tune_manifest_path"]
    plan_entries: List[Dict[str, Any]] = []
    for trial in trials:
        pred_dir = out_dir / "preds" / trial["trial_id"]
        cmd = build_infer_command(
            ckpt=args.ckpt,
            manifest_path=tune_manifest,
            pred_dir=pred_dir,
            trial_params=trial["params"],
            shard_idx=int(args.shard_idx),
            num_shards=int(args.num_shards),
            gated_no_dewarp=bool(args.gated_no_dewarp),
            extra_args=args.extra_arg,
        )
        plan_entries.append(
            {
                "trial_id": trial["trial_id"],
                "stage": trial["stage"],
                "varied_knob": trial["varied_knob"],
                "params": trial["params"],
                "pred_dir": str(pred_dir),
                "cmd": cmd,
            }
        )

    split_summary = {
        k: v
        for k, v in splits.items()
        if k not in ("tune_pages", "holdout_pages", "tune_music_ids", "holdout_music_ids", "nc_ids")
    }
    print(
        f"[hpo-sweep] seed={splits['seed']} music={splits['n_music_pages']} "
        f"(tune={splits['n_tune_music']}, holdout={splits['n_holdout_music']}) "
        f"nc={splits['n_nc_pages']} tune_total={splits['n_tune_total']} "
        f"domains={json.dumps(splits['domain_counts'], sort_keys=True)}",
        flush=True,
    )
    print(
        f"[hpo-sweep] stage={args.stage} suite={args.suite} n_trials={len(plan_entries)} "
        f"shard={args.shard_idx}/{args.num_shards} dry_run={bool(args.dry_run)}",
        flush=True,
    )

    plan_payload = {
        "stage": int(args.stage),
        "suite": args.suite,
        "knobs": knobs,
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "split_stats": split_summary,
        "trials": plan_entries,
    }
    plan_path = out_dir / "dry_run_plan.json"
    plan_path.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    if args.dry_run:
        for entry in plan_entries:
            print(f"  [{entry['trial_id']}] {' '.join(entry['cmd'])}", flush=True)
        return 0

    for entry in plan_entries:
        print(f"[hpo-sweep] running {entry['trial_id']}...", flush=True)
        subprocess.run(entry["cmd"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
