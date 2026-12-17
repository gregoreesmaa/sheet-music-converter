"""Pytest configuration for ``tmp-train/mvd`` pre-launch guardrail suites."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--recipe",
        action="store",
        default="iter38",
        help="Training recipe tag from iter_recipe.py to validate (default: iter38).",
    )
    parser.addoption(
        "--stage",
        action="store",
        default="s2_full",
        help="Recipe stage name to validate (default: s2_full).",
    )
    parser.addoption(
        "--platform",
        action="store",
        default="local",
        help="Target platform profile (default: local).",
    )
