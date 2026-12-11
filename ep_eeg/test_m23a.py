"""Locked M23A formulas. Does not train and does not load an E session."""
import numpy as np
from ep_eeg.m23a import EPS, WINDOW_W, aggregate_weighted, smooth_targets, window_weights


def test_window_weights_match_the_formula_and_mean_one():
    t = np.arange(11, dtype=float)
    raw = 0.5 + 0.5 * np.sin(np.pi * (t + 0.5) / 11.0)
    expect = raw / raw.mean()
    assert np.allclose(WINDOW_W, expect)
    assert np.allclose(window_weights(), expect)
    assert abs(float(WINDOW_W.mean()) - 1.0) < 1e-12
    assert WINDOW_W[0] < WINDOW_W[5]
    assert WINDOW_W[10] < WINDOW_W[5]
    assert abs(float(WINDOW_W[0] - WINDOW_W[10])) < 1e-12


def test_smoothed_target_sums_to_one():
    class _LR:
        output_index = np.array([0, 1, 2, 3])

        def targets(self, labels):
            target = np.zeros((len(labels), 4))
            target[np.arange(len(labels)), labels] = 1.0
            return target

        def _labels(self, labels):
            return labels

    # smooth_targets calls lr.targets, which already expects labels.
    got = smooth_targets(_LR(), np.array([2]))
    assert abs(EPS - 0.10) < 1e-15
    assert np.allclose(got[0], [0.025, 0.025, 0.925, 0.025])
    assert abs(float(got.sum()) - 1.0) < 1e-12


def test_weighted_aggregate_downweights_the_edges():
    scores = np.zeros((1, 11, 4))
    scores[0, :, 0] = 1.0
    scores[0, 5, :] = 0.0
    scores[0, 5, 1] = 1.0
    ok = np.ones((1, 11), bool)
    pred, rej, mean = aggregate_weighted(scores, ok, 3, np.ones(11))
    assert int(pred[0]) == 0 and not rej[0]
    pred_w, _, mean_w = aggregate_weighted(scores, ok, 3, WINDOW_W)
    assert mean_w[0, 1] > mean[0, 1]
