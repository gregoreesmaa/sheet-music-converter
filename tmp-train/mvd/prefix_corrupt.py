"""Structured corrupted-prefix self-correction operators for bekern training.

Pure Python (0 GPU overhead). Applies one of 5 OMR-specific prefix corruptions
before a 10%–75% `bar`/`<sys>` recovery boundary and returns `(new_tok_ids,
loss_valid_mask)` where `loss_valid_mask` is `False` on the corrupted/shifted
prefix up to the recovery boundary and `True` on the 100% clean GT suffix.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

_DEFAULT_VOCAB_INFO: Optional[Dict[str, Any]] = None
_CLOSING_BAR_TOKENS = ("bar", "bar-double", "bar-light-heavy", "bar-repeat-right")


def build_default_vocab_info() -> Dict[str, Any]:
    """Build and cache default `vocab_info` from `bekern_full`."""
    global _DEFAULT_VOCAB_INFO
    if _DEFAULT_VOCAB_INFO is not None:
        return _DEFAULT_VOCAB_INFO

    import bekern_full as bf

    tok2id = bf.FULL_TOKEN_TO_ID
    bar_ids = frozenset(tok2id[t] for t in _CLOSING_BAR_TOKENS if t in tok2id)
    clef_ids = tuple(i for t, i in tok2id.items() if t.startswith("clef-"))
    key_ids = tuple(i for t, i in tok2id.items() if t.startswith("key"))
    time_ids = tuple(i for t, i in tok2id.items() if t.startswith("time-"))
    voice_ids = frozenset(i for t, i in tok2id.items() if t.startswith("voice-"))
    excluded = (
        bar_ids
        | bf.SCHEMA_TOKEN_IDS
        | bf.MODE_SWITCH_TOKEN_IDS
        | frozenset({bf.PAD_ID, bf.BOS_ID, bf.EOS_ID, bf.SYS_ID, bf.PREV_STATE_OPEN_ID, bf.PREV_STATE_CLOSE_ID})
    )
    music_body_ids = tuple(
        i for i in range(bf.MUSIC_VOCAB_END) if i not in excluded
    )
    _DEFAULT_VOCAB_INFO = {
        "bos_id": bf.BOS_ID,
        "eos_id": bf.EOS_ID,
        "pad_id": bf.PAD_ID,
        "sys_id": bf.SYS_ID,
        "bar_id": tok2id["bar"],
        "bar_ids": bar_ids,
        "schema_ids": bf.SCHEMA_TOKEN_IDS,
        "l3_open_ids": bf.TEXT_SPAN_OPEN_TOKEN_IDS,
        "l3_close_id": bf.TEXT_SPAN_CLOSE_TOKEN_ID,
        "clef_ids": clef_ids,
        "key_ids": key_ids,
        "time_ids": time_ids,
        "voice_ids": voice_ids,
        "staff_id": tok2id.get("<staff>"),
        "music_body_ids": music_body_ids,
    }
    return _DEFAULT_VOCAB_INFO


def _rand_float(rng: Any) -> float:
    return float(rng.random()) if hasattr(rng, "random") else float(rng.rand())


def _rand_int(rng: Any, lo: int, hi: int) -> int:
    if lo >= hi:
        return lo
    val = lo + int(_rand_float(rng) * (hi - lo + 1))
    return hi if val > hi else val


def _rand_choice(rng: Any, seq: Sequence[Any]) -> Any:
    return seq[_rand_int(rng, 0, len(seq) - 1)]


def _compute_l3_mask(toks: List[int], p_start: int, p_end: int, l3_open: FrozenSet[int], l3_close: int) -> List[bool]:
    in_l3 = [False] * len(toks)
    i = p_start
    while i < p_end:
        if toks[i] in l3_open:
            in_l3[i] = True
            i += 1
            while i < p_end:
                in_l3[i] = True
                if toks[i] == l3_close:
                    i += 1
                    break
                i += 1
        else:
            i += 1
    return in_l3


def corrupt_bekern_prefix(
    tok_ids: Sequence[int],
    *,
    rng: Any,
    max_seq_len: int,
    vocab_info: Optional[Dict[str, Any]] = None,
    has_l3_spans: bool = False,
    force_op: Optional[int] = None,
) -> Tuple[List[int], List[bool]]:
    """Corrupt the prefix of a bekern token-ID sequence before a recovery boundary.

    Operators (weights when `has_l3_spans=False`):
      1. Barline Drift (30%): delete 1–2 `bar` tokens or insert a spurious `bar` mid-measure.
      2. Repeated Bar / Stutter Loop (25%): splice duplicate of preceding measure (8–48 tokens) before boundary.
      3. Dropped Staff / Truncated Previous System (20%): delete a `voice-*` block or truncate 30–60% of system s-1 up to `<sys>`.
      4. Corrupted Musical State (15%): swap an active `clef-*`, `key*`, or `time-*` token in prefix.
      5. Local Garbage Burst (10%): replace 6–20 music-body tokens before boundary in-place.

    When `has_l3_spans=True`, only in-place Ops 4 and 5 are permitted so `l3_packed` indices remain valid.
    """
    vi = vocab_info if vocab_info is not None else build_default_vocab_info()
    bos_id: int = vi["bos_id"]
    eos_id: int = vi["eos_id"]
    sys_id: int = vi["sys_id"]
    bar_id: int = vi["bar_id"]
    bar_ids: FrozenSet[int] = frozenset(vi["bar_ids"])
    schema_ids: FrozenSet[int] = frozenset(vi["schema_ids"])
    l3_open_ids: FrozenSet[int] = frozenset(vi["l3_open_ids"])
    l3_close_id: int = vi["l3_close_id"]
    clef_ids: Tuple[int, ...] = tuple(vi["clef_ids"])
    key_ids: Tuple[int, ...] = tuple(vi["key_ids"])
    time_ids: Tuple[int, ...] = tuple(vi["time_ids"])
    voice_ids: FrozenSet[int] = frozenset(vi["voice_ids"])
    staff_id: Optional[int] = vi.get("staff_id")
    music_body_ids: Tuple[int, ...] = tuple(vi["music_body_ids"])

    toks = list(tok_ids)
    if max_seq_len <= 0:
        return [], []
    if len(toks) > max_seq_len:
        if toks[-1] == eos_id:
            toks = toks[: max_seq_len - 1] + [eos_id]
        else:
            toks = toks[:max_seq_len]

    p_start = 0
    if p_start < len(toks) and toks[p_start] == bos_id:
        p_start += 1
    while p_start < len(toks) and toks[p_start] in schema_ids:
        p_start += 1
    p_end = len(toks) - 1 if (len(toks) > p_start and toks[-1] == eos_id) else len(toks)
    if p_end - p_start < 4:
        return toks, [True] * len(toks)

    in_l3 = _compute_l3_mask(toks, p_start, p_end, l3_open_ids, l3_close_id)
    boundary_ids = bar_ids | {sys_id}

    lo = max(p_start + 1, int(0.10 * p_end))
    hi = min(p_end - 1, int(0.75 * p_end))
    boundaries = [i for i in range(lo, hi + 1) if toks[i] in boundary_ids and not in_l3[i]]
    if not boundaries:
        boundaries = [i for i in range(p_start + 1, p_end) if toks[i] in boundary_ids and not in_l3[i]]
    if not boundaries:
        return toks, [True] * len(toks)

    if force_op is not None:
        if has_l3_spans and force_op not in (4, 5):
            raise ValueError("has_l3_spans=True restricts corruption to in-place ops 4 or 5")
        op_order = [force_op]
    else:
        weighted = [(4, 0.60), (5, 0.40)] if has_l3_spans else [(1, 0.30), (2, 0.25), (3, 0.20), (4, 0.15), (5, 0.10)]
        r, acc = _rand_float(rng), 0.0
        primary = weighted[-1][0]
        for op_id, w in weighted:
            acc += w
            if r < acc:
                primary = op_id
                break
        op_order = [primary] + [op_id for op_id, _ in weighted if op_id != primary]

    b = _rand_choice(rng, boundaries)

    def _try_op(op_id: int) -> Optional[Tuple[List[int], int]]:
        if op_id == 1:
            # Barline Drift: delete 1-2 `bar` tokens or insert a spurious `bar` mid-measure.
            del_cands = [i for i in range(p_start, b + 1) if toks[i] in bar_ids and not in_l3[i]]
            ins_cands = [i for i in range(p_start + 1, b) if not in_l3[i] and toks[i] not in boundary_ids]
            can_ins = bool(ins_cands) and (len(toks) + 1 <= max_seq_len)
            do_delete = bool(del_cands) and (not can_ins or _rand_float(rng) < 0.5)
            if do_delete:
                k = min(len(del_cands), _rand_int(rng, 1, 2))
                chosen = set()
                while len(chosen) < k:
                    chosen.add(_rand_choice(rng, del_cands))
                return [toks[i] for i in range(b + 1) if i not in chosen], b
            if can_ins:
                pos = _rand_choice(rng, ins_cands)
                return toks[:pos] + [bar_id] + toks[pos : b + 1], b
            return None

        if op_id == 2:
            # Repeated Bar / Stutter Loop: splice duplicate of preceding measure (8-48 tokens) before boundary.
            slack = max_seq_len - len(toks)
            if slack <= 0:
                return None
            max_dup = min(48, slack)
            min_dup = min(8, max_dup)
            seg_start = b
            while seg_start > p_start and not in_l3[seg_start - 1] and toks[seg_start - 1] not in boundary_ids:
                seg_start -= 1
            while (b - seg_start) < min_dup and seg_start > p_start and not in_l3[seg_start - 1]:
                seg_start -= 1
            seg = toks[seg_start:b]
            if len(seg) > max_dup:
                seg = seg[-max_dup:]
            if not seg:
                return None
            return toks[:b] + seg + [toks[b]], b

        if op_id == 3:
            # Dropped Staff / Truncated Previous System: delete voice-* block or truncate 30-60% of sys s-1 up to <sys>.
            voice_starts = [i for i in range(p_start, b) if toks[i] in voice_ids and not in_l3[i]]
            sys_bounds = [i for i in boundaries if toks[i] == sys_id]
            b_sys = _rand_choice(rng, sys_bounds) if sys_bounds else b
            sys_start = b_sys
            while sys_start > p_start and toks[sys_start - 1] != sys_id:
                sys_start -= 1
            sys_non_l3 = [i for i in range(sys_start, b_sys) if not in_l3[i]]

            can_voice = bool(voice_starts)
            can_trunc = len(sys_non_l3) >= 4
            if not can_voice and not can_trunc:
                return None
            if can_voice and (not can_trunc or _rand_float(rng) < 0.5):
                v_s = _rand_choice(rng, voice_starts)
                stops = voice_ids | boundary_ids | ({staff_id} if staff_id is not None else frozenset())
                v_e = v_s + 1
                while v_e < b and not in_l3[v_e] and toks[v_e] not in stops:
                    v_e += 1
                return toks[:v_s] + toks[v_e : b + 1], b
            frac = 0.30 + 0.30 * _rand_float(rng)
            drop_n = max(1, min(len(sys_non_l3) - 1, int(round(len(sys_non_l3) * frac))))
            drop_set = set(sys_non_l3[-drop_n:])
            return [toks[i] for i in range(b_sys + 1) if i not in drop_set], b_sys

        if op_id == 4:
            # Corrupted Musical State: swap active clef-*, key*, or time-* token in prefix.
            families = (
                (frozenset(clef_ids), clef_ids),
                (frozenset(key_ids), key_ids),
                (frozenset(time_ids), time_ids),
            )
            cands: List[Tuple[int, Tuple[int, ...]]] = []
            for i in range(p_start, b):
                if in_l3[i]:
                    continue
                t = toks[i]
                for fset, ftup in families:
                    if t in fset and len(ftup) > 1:
                        cands.append((i, ftup))
                        break
            if not cands:
                return None
            pos, ftup = _rand_choice(rng, cands)
            orig = toks[pos]
            alts = [x for x in ftup if x != orig]
            pref = list(toks[: b + 1])
            pref[pos] = _rand_choice(rng, alts)
            return pref, b

        if op_id == 5:
            # Local Garbage Burst: replace 6-20 music-body tokens before boundary in-place.
            if not music_body_ids:
                return None
            run: List[int] = []
            j = b - 1
            while j >= p_start and not in_l3[j] and toks[j] != sys_id:
                run.append(j)
                j -= 1
            if not run:
                run = [i for i in range(p_start, b) if not in_l3[i] and toks[i] != sys_id]
                if not run:
                    return None
                run.reverse()
            burst_len = min(len(run), _rand_int(rng, 6, 20))
            targets = run[:burst_len]
            pref = list(toks[: b + 1])
            for idx in targets:
                rep = _rand_choice(rng, music_body_ids)
                if rep == pref[idx] and len(music_body_ids) > 1:
                    rep = music_body_ids[(music_body_ids.index(rep) + 1) % len(music_body_ids)]
                pref[idx] = rep
            return pref, b

        return None

    for op_id in op_order:
        res = _try_op(op_id)
        if res is not None:
            corrupted_prefix, used_b = res
            suffix = toks[used_b + 1 :]
            new_toks = corrupted_prefix + suffix
            mask = [False] * len(corrupted_prefix) + [True] * len(suffix)
            return new_toks, mask

    return toks, [True] * len(toks)
