"""The signature score counts markers of the other annotation values as false positives.

``get_signature_scores`` scores the top genes of each factor's signature against the
marker genes of each annotation value with ``score_signature``, an F1 score. The
non-markers are the marker genes of the other annotation values, not their names, so
that a signature gene can be a false positive.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from scdef.tools import factor as factor_tools
from scdef.utils import data_utils, score_utils

MARKERS = {"A": ["a1", "a2", "shared"], "B": ["b1", "b2", "shared"]}
SIGNATURES = {
    "L0_0": ["a1", "a2", "b1", "x"],  # two A markers, one B marker, one unrelated gene
    "L0_1": ["b1", "b2", "y"],
    "L0_2": ["shared", "b1", "b2"],
}


def _model():
    return SimpleNamespace(
        n_layers=1, layer_names=["L0"], factor_names=[list(SIGNATURES)]
    )


def _scores(monkeypatch):
    monkeypatch.setattr(
        factor_tools,
        "get_stored_confident_signatures",
        lambda model, layer_idx, max_genes: {
            f: list(g)[:max_genes] for f, g in SIGNATURES.items()
        },
    )
    return data_utils.get_signature_scores(
        _model(), "cell_type", ["A", "B"], MARKERS, top_genes=20
    )[0]


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)


def test_score_signature_is_f1():
    # TP a1, a2; FP b1; FN shared; x is in neither list
    assert score_utils.score_signature(
        SIGNATURES["L0_0"], MARKERS["A"], ["b1", "b2"]
    ) == pytest.approx(f1(2, 1, 1))


def test_markers_of_other_types_are_false_positives(monkeypatch):
    s = _scores(monkeypatch)
    # A against L0_0: b1 marks B only -> one false positive (the bug gave 2*2/(2*2+1) = 0.8)
    assert s[0, 0] == pytest.approx(f1(2, 1, 1))
    assert s[0, 0] < f1(2, 0, 1)
    # A against L0_1: b1, b2 are false positives, a1, a2, shared missing
    assert s[0, 1] == pytest.approx(0.0)
    # A against L0_2: "shared" also marks A, so it is a true positive and not a false one
    assert s[0, 2] == pytest.approx(f1(1, 2, 2))
    # B against L0_0: b1 found; a1, a2 are false positives; b2, shared missing
    assert s[1, 0] == pytest.approx(f1(1, 2, 2))
    # B against L0_2: every B marker found, nothing else in the signature
    assert s[1, 2] == pytest.approx(1.0)
    assert np.all((s >= 0) & (s <= 1))
