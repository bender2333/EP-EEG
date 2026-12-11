"""Math checks for the M20F energy. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m20f_core as C


def _cosine(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def _loss(net, x, y, temp):
    drive, _ = C.drive_from_front(net, x)
    loss, st = C.free_loss(net, drive, y, tol=1e-9, budget=4000, temp=temp)
    assert np.all(st["ok"]), st["residual"]
    return loss


def _fd_block(net, x, y, name, temp, eps=1e-5):
    base = net.clone()
    block = getattr(base, name)
    fd = np.zeros_like(block)
    if name == "W_big":
        n = block.shape[0]
        for i in range(n):
            for j in range(i, n):
                up, dn = base.clone(), base.clone()
                up.W_big[i, j] += eps
                dn.W_big[i, j] -= eps
                if i != j:
                    up.W_big[j, i] += eps
                    dn.W_big[j, i] -= eps
                deriv = (_loss(up, x, y, temp) - _loss(dn, x, y, temp)) / (2 * eps)
                fd[i, j] = fd[j, i] = deriv
        return fd
    for idx in np.ndindex(*block.shape):
        up, dn = base.clone(), base.clone()
        getattr(up, name)[idx] += eps
        getattr(dn, name)[idx] -= eps
        fd[idx] = (_loss(up, x, y, temp) - _loss(dn, x, y, temp)) / (2 * eps)
    return fd


def test_equilibrium_residual_budget_and_init_nudge():
    net = C.build(np.random.default_rng(1))
    assert net.n_read == 4 and net.nb == 16 and net.ns == 22
    assert np.allclose(net.W_big, net.W_big.T)
    assert np.all(net.W_cross >= 0) and np.all(net.A_small > 0)
    mass_b = C.LIP * (np.abs(net.W_big).sum(1) + np.abs(net.W_cross).sum(0) + np.abs(net.A_big).sum(0))
    mass_s = C.LIP * (np.abs(net.W_cross).sum(1) + net.A_small)
    assert mass_b.max() <= 0.95
    assert mass_s.max() <= 0.95
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8, C.P, C.NL))
    y = rng.integers(0, 4, size=8)
    rep = C.nudge_report(net, x, y, tol=C.TRAIN_TOL, budget=C.TRAIN_BUDGET)
    assert rep["ok"], rep
    assert rep["lambda_max"] < 1.0
    assert rep["nudge_ratio"] > C.NUDGE_FLOOR, rep


def test_zero_coupling_has_zero_spectral_radius():
    net = C.build(np.random.default_rng(0), ns=3, nb=2, ni=1, n_read=2)
    net.W_cross[:] = 0
    net.W_big[:] = 0
    net.A_small[:] = 0
    net.A_big[:] = 0
    st = C.settle(net, np.zeros((2, 3)), np.array([0, 1]), tol=1e-10, budget=2000)
    rad, _ = C.jacobian_batch(net, st)
    assert np.max(rad) < 1e-8


def test_contrast_matches_finite_difference():
    rng = np.random.default_rng(4)
    net = C.build(rng, ns=3, nb=2, ni=2, n_read=2)
    temp = 1.0
    x = rng.normal(scale=0.4, size=(5, 4, 3))
    y = np.array([0, 1, 0, 1, 0])
    beta = 1e-3
    drive, g_u = C.drive_from_front(net, x)
    free = C.settle(net, drive, y, 0.0, tol=1e-9, budget=4000, temp=temp)
    plus = C.settle(net, drive, y, beta, ell_frozen=free["ell"], tol=1e-9, budget=4000, temp=temp)
    minus = C.settle(net, drive, y, -beta, ell_frozen=free["ell"], tol=1e-9, budget=4000, temp=temp)
    assert np.all(free["ok"] & plus["ok"] & minus["ok"])
    grads = C.contrast_grads(net, plus, minus, x, g_u, beta=beta)
    cosines = {}
    for name in ("W_front", "W_cross", "W_big", "A_small", "A_big", "b_s", "b_b", "b_is"):
        cosines[name] = _cosine(_fd_block(net, x, y, name, temp), grads[name])
    assert min(cosines.values()) > 0.95, cosines


def test_one_step_drops_a_separable_loss():
    rng = np.random.default_rng(5)
    net = C.build(rng, ns=2, nb=2, ni=1, n_read=2)
    net.A_small[:] = 0.2
    net.A_big[:] = 0.1
    net.W_big[:] = 0
    drive = np.tile(np.array([[1.0, 0.0], [0.0, 1.0]]), (16, 1))
    y = np.tile(np.array([0, 1]), 16)
    before, st = C.free_loss(net, drive, y, tol=1e-8, budget=3000)
    assert np.all(st["ok"])
    for _ in range(20):
        C.step_drive(net, drive, y, eta=0.2, eta_bias=0.02, beta=0.04, tol=1e-7, budget=3000)
    after, st = C.free_loss(net, drive, y, tol=1e-8, budget=3000)
    acc = float((st["s_o"].argmax(1) == y).mean())
    assert after < before * 0.95, (before, after, acc)
    assert acc >= 0.75, acc


def test_divisive_leak_is_shared_and_homeostasis_stays_symmetric():
    rng = np.random.default_rng(6)
    net = C.build(rng, divisive=True, homeo=True)
    x = rng.normal(size=(4, C.P, C.NL))
    y = np.array([0, 1, 2, 3])
    free, plus, minus, _, _, ok = C.phases(net, x, y)
    assert ok
    for k in range(2):
        assert np.allclose(plus["ell"][k], free["ell"][k])
        assert np.allclose(minus["ell"][k], free["ell"][k])
    assert float(free["s_ib"].mean()) > 0.0
    assert float(np.max(free["ell"][1])) > 1.0
    rad, _ = C.jacobian_batch(net, free)
    C.apply_homeostasis(net, free, rad)
    assert np.allclose(net.W_big, net.W_big.T)
    assert np.all(net.A_small >= 0) and np.all(net.A_big >= 0)
    assert np.all(net.b_b[:net.n_read] == 0.0)
    assert np.any(net.b_b[net.n_read:] != 0.0)


def test_weak_hop_attenuates():
    rng = np.random.default_rng(7)
    net = C.build(rng, ns=4, nb=4, ni=2, n_read=2)
    net.W_cross[:] = 0.005
    net.W_big[:] = 0
    net.A_small[:] = 0.05
    net.A_big[:] = 0.05
    x = rng.normal(size=(16, 4, 4))
    y = np.tile(np.arange(2), 8)
    rep = C.nudge_report(net, x, y, tol=1e-6, budget=2000)
    assert rep["ok"]
    assert rep["nudge_ratio"] < C.NUDGE_FLOOR


def test_promotion_gates_are_conjunctive():
    good = [
        {"acc": 0.50, "std_floor": 0.05, "nudge_ratio": 0.2, "margin": 0.01},
        {"acc": 0.46, "std_floor": 0.04, "nudge_ratio": 0.1, "margin": 0.02},
        {"acc": 0.45, "std_floor": 0.03, "nudge_ratio": 0.08, "margin": 0.005},
    ]
    assert C.promote(good)["promote"]
    assert not C.promote([dict(r, std_floor=0.001) for r in good])["promote"]
    assert not C.promote([dict(r, nudge_ratio=0.01) for r in good])["promote"]
    assert not C.promote([dict(r, margin=-1e-4) for r in good])["promote"]
    assert not C.promote([dict(r, acc=0.30) for r in good])["promote"]
    assert abs(C.C_ACC_MEAN - 0.455) < 1e-12
    assert abs(C.ACC_FLOOR - 0.435) < 1e-12


def test_eta_guard_targets_the_band():
    assert C.eta_scale_factor(1e-3) == 1.0
    assert C.eta_scale_factor(1e-6) == 10.0
    assert C.eta_scale_factor(0.1) == 0.1
    assert C.eta_scale_factor(0.0) == 1.0


def test_core_does_not_name_the_holdout_loader():
    root = Path(C.__file__).resolve().parent
    for name in ("m20f_core.py", "m20f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
