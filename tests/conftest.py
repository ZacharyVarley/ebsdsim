"""Test setup. In a checkout the tests run on the checkout's package, also when another ebsdsim is
installed; a copy of tests/ elsewhere runs on the installed one (CI tests the wheels so). The GPU
tests are skipped when the engine cannot start (no library built, no wgpu-native, or no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CHECKOUT = Path(__file__).resolve().parent.parent / "python"
if (_CHECKOUT / "ebsdsim").is_dir():
    sys.path.insert(0, str(_CHECKOUT))

_engine_error: str | None = None
_engine_checked = False


def _engine_unavailable() -> str | None:
    """Why the engine cannot start here, or None."""
    global _engine_checked, _engine_error
    if not _engine_checked:
        _engine_checked = True
        try:
            from ebsdsim.engine import shared_engine

            shared_engine()
        except Exception as e:  # noqa: BLE001 - any failure means no GPU tests
            _engine_error = f"{type(e).__name__}: {e}"
    return _engine_error


def pytest_configure(config: pytest.Config) -> None:
    # (also when the tests run from a copy outside the checkout, against an installed wheel)
    config.addinivalue_line("markers", "gpu: tests that need a GPU (the engine)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not any(item.get_closest_marker("gpu") for item in items):
        return
    why = _engine_unavailable()
    if why is None:
        return
    skip = pytest.mark.skip(reason=f"engine unavailable ({why})")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip)
