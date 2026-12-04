"""CPU unit tests for OOD-Scout-02 dynamic staff-scaled grammar caps (12-24 staff scores)."""
from __future__ import annotations

import pathlib
import sys

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import grammar  # type: ignore


def _state_with_k_staves(k: int, *, max_tokens_per_system=grammar.MAX_TOKENS_PER_SYSTEM) -> grammar.PrefixState:
    st = grammar.PrefixState(strict=False, max_tokens_per_system=max_tokens_per_system)
    st.first_sys_staves = k
    st.header_clefs = k
    st.header_open = False
    return st


def test_caps_identical_for_1_to_6_staves():
    for k in (1, 2, 3, 4, 5, 6):
        st = _state_with_k_staves(k)
        assert st._effective_max_tokens_per_bar() == 288
        assert st._effective_max_tokens_per_system() == 1440


def test_caps_scale_linearly_for_8_to_24_staves():
    expected = {
        8: (384, 1920),
        12: (576, 2880),
        16: (768, 3840),
        20: (960, 4800),
        24: (1152, 5760),
    }
    for k, (exp_bar, exp_sys) in expected.items():
        st = _state_with_k_staves(k)
        assert st._effective_max_tokens_per_bar() == exp_bar
        assert st._effective_max_tokens_per_system() == exp_sys


def test_16_staff_score_not_capped_at_legacy_288_or_1440():
    st = _state_with_k_staves(16)
    st.tokens_since_bar = 400
    assert st.tokens_since_bar < st._effective_max_tokens_per_bar()
    st.tokens_in_system = 2000
    assert st._sys_is_capped() is False
    st.tokens_in_system = 3840
    assert st._sys_is_capped() is True


def test_explicit_custom_max_tokens_per_system_override_respected():
    st = _state_with_k_staves(16, max_tokens_per_system=500)
    assert st._effective_max_tokens_per_system() == 500
    st.tokens_in_system = 500
    assert st._sys_is_capped() is True
