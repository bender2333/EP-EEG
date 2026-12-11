"""M28H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import PATHS
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m26e import logpower_raw
from ep_eeg.m28h import (
    ARM_1500, ARM_500, BASELINE, PROMOTE_AT, RMS_TARGET, SLOPE_MIN,
    adapt_sense, band_windows, car_matrix, encode_flat, flatten_windows,
    front_deltas, prepare, u_of, _log_jac,
)
from ep_eeg import m20d as D


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m28h.py").read_text())
    names, constants = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            constants.add(node.value)
    for name in ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE"):
        assert name not in names and name not in constants


def test_promotion_line_and_budgets():
    assert abs(PROMOTE_AT - (BASELINE + 0.025)) < 1e-15
    assert abs(PROMOTE_AT - 0.6534722222222222) < 1e-15
    assert abs(BASELINE - 0.6284722222222222) < 1e-15
    assert u_of(ARM_500) == 500 and u_of(ARM_1500) == 1500
    assert RMS_TARGET == 1.0 and SLOPE_MIN == 0.05


def test_car_logpower_matches_m26e_and_filters_are_separate():
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(2, 22, 750))
    raw = logpower_raw(seg)
    mu, beta = band_windows(seg)
    W = car_matrix()
    z, j_mu, j_be = encode_flat(
        W, W, flatten_windows(mu), flatten_windows(beta), np.zeros(44), np.ones(44))
    assert raw.shape == (2, 11, 44)
    assert np.allclose(z, raw.reshape(-1, 44), atol=1e-10)
    assert j_mu.shape == (22, 22, 22) and j_be.shape == (22, 22, 22)
    g = prepare(1, 0)
    assert g["alpha"] == ALPHA_HALF
    assert g["ns"] == 44 and symmetry_gap(g) == 0.0
    assert certificate_now(g).get("certified")
    g["W_mu"][0, 0] = 99.0
    assert g["W_beta"][0, 0] != 99.0 and g["W_mu0"][0, 0] != 99.0
    assert not np.shares_memory(g["W_mu"], g["W_beta"])


def test_log_jacobian_matches_a_finite_difference():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 125, 22))
    W = car_matrix() + 0.01 * rng.normal(size=(22, 22))
    mean = rng.normal(size=22)
    std = np.abs(rng.normal(size=22)) + 0.5
    z, jac = _log_jac(W, x, mean, std)
    step = 1e-6
    Wp = W.copy()
    Wp[3, 5] += step
    zp, _ = _log_jac(Wp, x, mean, std)
    assert np.allclose((zp - z)[:, 3] / step, jac[:, 3, 5], rtol=1e-4, atol=1e-5)
    assert np.allclose((zp - z)[:, 4] / step, 0.0, atol=1e-6)


def test_per_lake_gain_leaves_W_and_pulls_a_hot_lake():
    g = prepare(2, 0)
    rng = np.random.default_rng(2)
    sources = rng.normal(size=(32, 44))
    D.condition_sensory(g, sources)
    held = (g["W_mu"].copy(), g["W_beta"].copy())
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    hot = g["small"][0]
    sense = (g["path"] == PATHS["sense"]) & np.isin(g["post"], hot)
    eff = np.where(sense, eff * 4.0, eff)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    from ep_eeg.m28h import neuron_drive_rms
    calm = float(np.median(neuron_drive_rms(eff, g, sources, g["small"].ravel())))
    hot_med = float(np.median(neuron_drive_rms(eff, g, sources, hot)))
    assert abs(calm - RMS_TARGET) < 1e-6
    assert abs(hot_med - 4.0 * RMS_TARGET) < 1e-6
    info = adapt_sense(g, sources, RMS_TARGET)
    assert np.allclose(g["W_mu"], held[0]) and np.allclose(g["W_beta"], held[1])
    assert abs(info["scales"][0] - 0.25) < 1e-8
    assert all(abs(s - 1.0) < 1e-8 for s in info["scales"][1:])
    assert all(abs(v - RMS_TARGET) < 1e-8 for v in info["rms_per_lake"])
    pairs = list(zip(g["pre"][g["path"] == PATHS["sense"]], g["post"][g["path"] == PATHS["sense"]]))
    assert len(pairs) == len(set(pairs))


def test_front_delta_uses_only_its_band():
    g = prepare(3, 0)
    rng = np.random.default_rng(3)
    batch = 5
    jac_mu = rng.normal(size=(batch, 22, 22))
    jac_be = np.zeros((batch, 22, 22))

    class _S:
        def __init__(self, activation):
            self.activation = activation

    class _P:
        def __init__(self, activation):
            self.state = _S(activation)

    act = rng.normal(size=(batch, g["n"]))
    d_mu, d_be = front_deltas(g, jac_mu, jac_be, _P(act), _P(np.zeros_like(act)))
    assert d_mu.shape == (22, 22) and d_be.shape == (22, 22)
    assert np.allclose(d_be, 0.0)
    assert np.linalg.norm(d_mu) > 0.0
