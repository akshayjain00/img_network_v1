from __future__ import annotations

import sys
import types

import pytest

from src.device import resolve_device


class _Backends:
    class mps:
        _v = False

        @classmethod
        def is_available(cls):
            return cls._v


def _fake_torch(cuda: bool, mps: bool):
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda)  # type: ignore[attr-defined]
    backends = types.ModuleType("torch.backends")
    backends.mps = types.SimpleNamespace(is_available=lambda: mps)  # type: ignore[attr-defined]
    t.backends = backends  # type: ignore[attr-defined]
    return t


@pytest.mark.parametrize(
    "cuda,mps,expected",
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_resolve_device_priority(monkeypatch, cuda, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda, mps))
    monkeypatch.setitem(sys.modules, "torch.backends", sys.modules["torch"].backends)
    assert resolve_device() == expected


def test_resolve_device_torch_absent_returns_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    assert resolve_device() == "cpu"
