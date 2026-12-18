"""Shared fixtures of the fy tests (synthetic data only; nothing here reads data/raw).

Run:  cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests
"""
import os
import sys

sys.dont_write_bytecode = True          # never write caches next to imported modules (e.g. research/levered/code)
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import numpy as np                      # noqa: E402,F401
import pandas as pd                     # noqa: E402,F401
import pytest                           # noqa: E402

import guard                            # noqa: E402

try:                                    # the engine is optional for other agents' tests in this folder
    import letf_engine as _engine       # noqa: E402
except Exception:                       # pragma: no cover - reported by the engine's own tests
    _engine = None


@pytest.fixture(autouse=True)
def _isolated_lock(tmp_path, monkeypatch):
    """Every test sees a private FINALISTS path (absent) and holdout log, so no test touches the real ones."""
    monkeypatch.setattr(guard, "FINALISTS_PATH", str(tmp_path / "FINALISTS.json"))
    monkeypatch.setattr(guard, "HOLDOUT_LOG", str(tmp_path / "holdout_reads.log"))
    yield


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path, monkeypatch):
    """Every test writes trials to a private registry, never to research/fy/results/trials.jsonl."""
    if _engine is not None:
        monkeypatch.setattr(_engine, "REGISTRY_PATH", str(tmp_path / "trials.jsonl"))
    yield
