"""Pins the A1 dependency environment: numpy<2, transformers<5, core A1 libs import."""

import importlib

import numpy as np
import pytest


def test_numpy_below_2():
    assert int(np.__version__.split(".")[0]) < 2, f"numpy must stay <2 (got {np.__version__})"


def test_transformers_below_5():
    t = importlib.import_module("transformers")
    assert int(t.__version__.split(".")[0]) < 5


@pytest.mark.parametrize(
    "mod", ["sklearn", "scipy", "statsmodels.api", "rapidfuzz", "spacy", "click", "pandas"]
)
def test_core_a1_deps_import(mod):
    importlib.import_module(mod)


def test_spacy_english_model_present():
    importlib.import_module("spacy").load("en_core_web_sm")
