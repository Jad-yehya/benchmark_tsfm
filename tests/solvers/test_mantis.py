"""Tests for the Mantis input preparation (no model load required)."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("benchopt")


@pytest.fixture
def solver(monkeypatch):
    arch = ModuleType("mantis.architecture")
    arch.MantisV1 = arch.MantisV2 = object
    trainer = ModuleType("mantis.trainer")
    trainer.MantisTrainer = object
    monkeypatch.setitem(sys.modules, "mantis", ModuleType("mantis"))
    monkeypatch.setitem(sys.modules, "mantis.architecture", arch)
    monkeypatch.setitem(sys.modules, "mantis.trainer", trainer)
    path = Path(__file__).resolve().parents[2] / "solvers" / "mantis.py"
    spec = importlib.util.spec_from_file_location("_mantis_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solver = module.Solver.get_instance()
    solver.interpolate_to = 32
    return solver


def test_prepare_inputs_fills_missing_values(solver):
    x = np.array(
        [[[0.0, 1.0], [np.nan, np.nan], [2.0, 3.0]]], dtype=np.float32
    )
    out = solver._prepare_inputs(x)
    assert out.shape == (1, 2, 32)
    assert np.isfinite(out).all()
