"""The windowed early-stopping rule (``stopping="window"``) stops on a loss that has flattened out even when sporadic tiny
new minima keep resetting the default rule; it does not stop while the loss still decreases; the default rule is
unaffected."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scdef as scd
from scdef.models._scdef import window_converged


def _consecutive_stop_epoch(losses, patience, tolerance, min_epochs=50):
    """The default rule, as in scDEF._learn: stop after `patience` consecutive epochs below `tolerance`."""
    best, count = np.inf, 0
    for e, loss in enumerate(losses, start=1):
        if e >= min_epochs:
            if best == np.inf:
                best = loss
            gain = (best - loss) / abs(best)
            best = min(best, loss)
            count = count + 1 if gain < tolerance else 0
            if count >= patience:
                return e
    return None


def _window_stop_epoch(losses, patience, tolerance, min_epochs=50):
    for e in range(min_epochs, len(losses) + 1):
        if window_converged(losses[:e], patience, tolerance)[0]:
            return e
    return None


def _flat_with_sporadic_minima(n=1000, seed=0):
    """A loss that decreases fast, then flattens at about 4.62e7 while every 20 epochs a new minimum 3e-5 below the
    previous one appears (the pattern of the 40,000-cell run, whose new minima came every 15 to 25 epochs).
    """
    rng = np.random.default_rng(seed)
    base = 4.62e7 * (1 + 0.02 * np.exp(-np.arange(n) / 50.0))
    noise = rng.uniform(0, 2e-4, n) * 4.62e7  # each epoch at or above the running floor
    losses = base + noise
    floor = base.copy()
    for e in range(60, n, 20):
        floor[e:] *= 1 - 3e-5
        losses[e] = floor[e]
    return losses


def test_window_rule_stops_where_the_default_rule_does_not():
    losses = _flat_with_sporadic_minima()
    assert _consecutive_stop_epoch(losses, patience=50, tolerance=1e-5) is None
    stop = _window_stop_epoch(losses, patience=50, tolerance=1e-5)
    assert stop is not None and stop < 700
    # the loss gained less after the window rule stopped than the 0.3% that separates random initializations
    assert (losses[:stop].min() - losses.min()) / losses[:stop].min() < 3e-3


def test_window_rule_does_not_stop_while_the_loss_falls():
    losses = 1e7 * (1 - 2e-5 * np.arange(1000))  # 2e-5 per epoch, above the tolerance
    assert _window_stop_epoch(losses, patience=50, tolerance=1e-5) is None


def test_window_converged_needs_more_epochs_than_the_window():
    assert window_converged([1.0] * 50, 50, 1e-5) == (
        False,
        pytest.approx(float("nan"), nan_ok=True),
    )
    conv, gain = window_converged([1.0] * 51, 50, 1e-5)
    assert conv and gain == 0.0


def _model():
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(float)
    adata = AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]))
    adata.layers["counts"] = counts.copy()
    return scd.scDEF(adata, counts_layer="counts", n_factors=6, n_layers=3)


def test_fit_with_window_stopping_runs_and_bad_values_fail():
    model = _model()
    model.fit(n_epoch=120, stopping="window", batch_size=60, num_samples=5)
    assert len(model.elbos[-1]) <= 120
    with pytest.raises(ValueError, match="stopping"):
        _model().fit(n_epoch=5, stopping="sometimes", num_samples=5)
