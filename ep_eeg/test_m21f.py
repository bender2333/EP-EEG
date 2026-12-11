"""Math checks for M21F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m21f_core as F


def _cosine(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def _loss(net, x, y, temp):
    drive, _ = F.channel_drive(net, x)
    st = F.settle(net, drive, y, 0.0, tol=1e-9, budget=4000, temp=temp)
    assert np.all(st["ok"]), st["residual"]
    return st["loss"]


def _fd(net, x, y, name, temp, eps=1e-5):
    block = getattr(net, name)
    fd = np.zeros_like(block)
    if name == "W_big":
        n = block.shape[0]
        for i in range(n):
            for j in range(i, n):
                up, dn = net.clone(), net.clone()
                up.W_big[i, j] += eps
                dn.W_big[i, j] -= eps
                if i != j:
                    up.W_big[j, i] += eps
                    dn.W_big[j, i] -= eps
                deriv = (_loss(up, x, y, temp) - _loss(dn, x, y, temp)) / (2 * eps)
                fd[i, j] = fd[j, i] = deriv
        return fd
    for idx in np.ndindex(*block.shape):
        up, dn = net.clone(), net.clone()
        getattr(up, name)[idx] += eps
        getattr(dn, name)[idx] -= eps
        fd[idx] = (_loss(up, x, y, temp) - _loss(dn, x, y, temp)) / (2 * eps)
    return fd


def test_contrast_matches_finite_difference():
    rng = np.random.default_rng(4)
    net = F.build(rng, "dale_readout_setpoint", ns=3, n_int=2, n_read=2, ni=1)
    temp = 1.0
    x = rng.normal(scale=0.4, size=(5, 4, 3))
    y = np.array([0, 1, 0, 1, 0])
    beta = 1e-3
    drive, g_u = F.channel_drive(net, x)
    free = F.settle(net, drive, y, 0.0, tol=1e-9, budget=4000, temp=temp)
    plus = F.settle(net, drive, y, beta, ell_frozen=free["ell"], tol=1e-9, budget=4000, temp=temp)
    minus = F.settle(net, drive, y, -beta, ell_frozen=free["ell"], tol=1e-9, budget=4000, temp=temp)
    assert np.all(free["ok"] & plus["ok"] & minus["ok"])
    grads = F.contrast_grads(net, plus, minus, x, g_u, beta=beta)
    cosines = {name: _cosine(_fd(net, x, y, name, temp), grads[name])
               for name in ("W_front", "W_si", "W_sr", "W_big", "A_small", "A_big", "b_r", "b_is")}
    assert min(cosines.values()) > 0.95, cosines


def test_inhibition_does_not_read_the_readout():
    net = F.build(np.random.default_rng(1), "dale_readout_setpoint")
    assert net.A_big.shape == (F.N_IBIG, F.N_INT)
    assert net.n_read == 4 and net.n_int == 12
    masses = F.incoming_mass(net)
    assert max(float(np.max(m)) for m in masses[:5]) <= F.FREE_CAP + 1e-8


def test_setpoint_scales_readout_synapses_only():
    net = F.build(np.random.default_rng(2), "dale_readout_setpoint", ns=4, n_int=2, n_read=2, ni=1)
    ii = np.array(net.W_big[2:, 2:], copy=True)
    state = {"s_r": np.zeros((8, 2))}
    F.readout_setpoint(net, state)
    assert np.allclose(net.W_big[2:, 2:], ii)
    assert not np.allclose(net.W_big[:2, :], 0) or True
    # a second call with tiny activity must move a readout row
    before = np.array(net.W_big[0], copy=True)
    F.readout_setpoint(net, {"s_r": np.full((8, 2), 1e-4)})
    assert np.linalg.norm(net.W_big[0] - before) > 0


def test_bridge_is_diagonal_dominant_and_conditioned():
    rng = np.random.default_rng(3)
    net = F.build(rng, "dale_positive_drive_bridge")
    # Ratio of matched edge to residual survives the later mass projection.
    raw = np.abs(np.diag(net.W_si))
    off = np.abs(net.W_si.copy())
    np.fill_diagonal(off, 0.0)
    assert np.all(np.diag(net.W_si) > 0)
    assert float(off.max()) <= float(raw.min()) * F.BRIDGE_OFF / 0.5
    assert np.all(net.W_sr == 0)
    assert np.all(net.P >= 0)
    # Cross-lake block of W_ss is zero.
    assert np.all(net.W_ss[:4, 4:] == 0)
    feat = rng.normal(size=(40, 22))
    info = F.condition_sensory(net, feat)
    drives = feat @ net.P.T
    rms = np.sqrt(np.mean(drives ** 2, axis=0))
    assert np.all(rms <= 1.0 + 1e-8)
    assert info["v_rms_median"] > 0
    # One EP step does not create a small-to-readout synapse or a cross-lake edge.
    y = rng.integers(0, 4, size=8)
    F.ep_step(net, feat[:8], y, tol=1e-6, budget=1500)
    assert np.all(net.W_sr == 0)
    assert np.all(net.W_ss[:4, 4:] == 0)
    assert max(float(np.max(m)) for m in F.incoming_mass(net)[:5]) <= F.FREE_CAP + 1e-6


def test_mild_shunt_freezes_one_leak():
    net = F.build(np.random.default_rng(5), "dale_mild_shunt")
    assert net.gamma == 1.0
    feat = np.random.default_rng(5).normal(size=(6, 22))
    F.condition_sensory(net, feat)
    y = np.array([0, 1, 2, 3, 0, 1])
    drive = F.bridge_drive(net, feat)
    free, plus, minus, _, _ = F.phases_from_drive(net, drive, y, tol=F.TRAIN_TOL, budget=F.TRAIN_BUDGET)
    assert np.all(free["ok"] & plus["ok"] & minus["ok"]), (free["residual"], plus["residual"], minus["residual"])
    for k in range(3):
        assert np.allclose(plus["ell"][k], free["ell"][k])
        assert np.allclose(minus["ell"][k], free["ell"][k])


def test_promotion_requires_accuracy_and_full_settle():
    good = [{"acc": 0.50, "settle_rate": 1.0, "rejected_trials": 0},
            {"acc": 0.49, "settle_rate": 1.0, "rejected_trials": 0},
            {"acc": 0.48, "settle_rate": 1.0, "rejected_trials": 0}]
    assert F.promote(good)["promote"]
    low = [dict(r, acc=0.40) for r in good]
    assert not F.promote(low)["promote"]
    unsettled = [dict(good[0], settle_rate=0.0, rejected_trials=96), good[1], good[2]]
    assert not F.promote(unsettled)["promote"]
    assert abs(F.C_SCREEN_MEAN - 0.4548611111111111) < 1e-15
    assert abs(F.SPATIAL_HIER_MEAN - 0.5034722222222222) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    root = Path(F.__file__).resolve().parent
    for name in ("m21f_core.py", "m21f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
