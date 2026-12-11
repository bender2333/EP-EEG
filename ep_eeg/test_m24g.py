"""Structural checks for M24G. No training and no session E."""
import pathlib

import numpy as np

from ep_eeg.m24g import (
    ARM_PH, ARM_WIN, M21C, M32E, PEAK_LEN, fit_peak, phasic_of, prepare,
)
from ep_eeg import m21c as M
from ep_eeg import m21e as E


def test_published_totals():
    assert abs(float(np.mean([np.mean(M21C[s]) for s in (0, 1, 2)])) - 0.6782407407407408) < 1e-15
    assert abs(float(np.mean(list(M32E.values()))) - 0.6358024691358025) < 1e-15


def test_source_does_not_name_an_e_loader():
    text = pathlib.Path(__file__).with_name("m24g.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "sessions=" not in text


def test_phasic_is_the_within_trial_difference():
    tonic = np.arange(24, dtype=float).reshape(2, 3, 4)
    got = phasic_of(tonic)
    assert np.all(got[:, 0] == 0)
    assert np.allclose(got[:, 1], tonic[:, 1] - tonic[:, 0])
    assert np.allclose(got[:, 2], tonic[:, 2] - tonic[:, 1])


def test_peak_covariance_uses_the_first_500_samples(monkeypatch):
    seen = []

    class _CSP:
        def __init__(self, **_k):
            pass

        def fit(self, x, _y):
            seen.append(x.shape[-1])
            self.filters_ = np.ones((2, x.shape[1]))
            return self

    monkeypatch.setattr("mne.decoding.CSP", _CSP)
    seg = np.zeros((8, 22, 750))
    y = np.tile(np.arange(4), 2)
    filters = fit_peak(seg, y)
    assert filters.shape == (8, 8, 22)
    assert seen == [PEAK_LEN] * 32


def _free_pairs(g):
    ns = g["ns"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pairs = {}
    for p, q, w, path in zip(g["pre"], g["post"], eff, g["path"]):
        if int(path) == 0:
            continue
        pairs[(int(p) - ns, int(q) - ns)] = float(w)
    return pairs


def test_both_widths_keep_the_free_graph_and_the_certificate():
    g64 = prepare(1, 0, ARM_WIN)
    g128 = prepare(1, 0, ARM_PH)
    assert g64["ns"] == 64 and g128["ns"] == 128
    assert _free_pairs(g64) == _free_pairs(g128)
    for g in (g64, g128):
        assert E.symmetry_gap(g) == 0.0
        assert E.certificate_now(g).get("certified")
    base = M.build_sources(21000 + 100 * 1 + 0, 64)
    assert _free_pairs(base) == _free_pairs(g64)
