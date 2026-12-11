"""M22D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m22d import (
    ACC_FLOOR, ACC_PROMOTE, GAP_TARGET, N_PER, WTA_BUDGET, WTA_PATH, ARMS,
    build, build_wta, constrain, promotes,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m22d.py"
    tree = ast.parse(path.read_text())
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


def test_wide_readout_touches_every_big_neuron_and_stays_certified():
    g = build("band_hier_wide_uncapped", 4)
    assert g["small"].shape == (3, N_PER)
    assert g["sense_cap"] is None
    assert D.certificate(g)["certified"]
    assert D.free_mass(g) <= D.FREE_CAP + 1e-9
    read = g["path"] == D.PATHS["read"]
    big = set(g["big"].ravel().tolist())
    senders = set(g["pre"][read].tolist()) | set(g["post"][read].tolist())
    assert big <= senders
    # 48 big neurons × 4 outlets, both directions
    assert int(read.sum()) == 48 * 4 * 2
    mass = D.incoming(g, read)
    assert abs(float(mass[g["out"]].max()) - D.BUDGET["read"]) < 1e-8
    assert abs(float(mass[g["big"].ravel()].max()) - D.BUDGET["read"] / 12) < 1e-8


def test_uncapped_conditioning_hits_rms_one():
    g = build("band_hier_wide_uncapped", 5)
    rng = np.random.default_rng(0)
    src = rng.uniform(0.02, 0.2, size=(64, g["ns"]))
    info = D.condition_sensory(g, src, cap=np.inf)
    assert abs(info["v_rms_median"] - 1.0) < 1e-8
    assert abs(info["v_rms_min"] - 1.0) < 1e-8
    # a later projection with no sensory cap does not pull the drive back down
    before = D.condition_sensory(g, src, cap=np.inf)["v_rms_median"]
    D.project(g, sense_cap=np.inf)
    after = []
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    for neuron in g["small"].ravel():
        m = sense & (g["post"] == int(neuron))
        drive = src[:, g["pre"][m]] @ eff[m]
        after.append(float(np.sqrt(np.mean(drive ** 2))))
    assert abs(float(np.median(after)) - before) < 1e-8


def test_wta_matches_spatial_hier_and_is_inhibitory():
    seed = 8
    old = D.build("spatial_hier", seed)
    new = build_wta(seed)
    assert D.certificate(new)["certified"]
    assert D.free_mass(new) <= D.FREE_CAP + 1e-9

    def amap(g, skip):
        eff = np.asarray(g["lr"].brain.efficacy, float)
        out = {}
        for i, (a, b) in enumerate(zip(g["pre"], g["post"])):
            if skip(g, i):
                continue
            out[(int(a), int(b))] = float(eff[i])
        return out

    a = amap(old, lambda g, i: False)
    b = amap(new, lambda g, i: g["path"][i] == WTA_PATH)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key]
    wta = new["path"] == WTA_PATH
    eff = np.array(new["lr"].brain.efficacy, float)
    assert int(wta.sum()) == 12
    assert np.all(eff[wta] < 0)
    mass = D.incoming(new, wta)
    assert abs(float(mass[new["out"]].max()) - WTA_BUDGET) < 1e-8
    # readout budget 0.63 plus inhibition 0.27 fills the outlet cap
    assert abs(float(D.incoming(new, new["ff"])[new["out"]].max()) - D.FREE_CAP) < 1e-6
    eff[wta] = np.abs(eff[wta])
    bias = np.zeros(new["n"])
    bias[new["out"]] = [0.2, -0.1, 0.4, -0.3]
    new["lr"].brain = new["lr"].brain.with_parameters(efficacy=eff, bias=bias)
    constrain(new)
    eff2 = np.asarray(new["lr"].brain.efficacy, float)
    bias2 = np.asarray(new["lr"].brain.bias, float)
    assert np.all(eff2[wta] < 0)
    assert abs(float(bias2[new["out"]].sum())) < 1e-12


def test_promotion_cuts():
    assert promotes(ACC_PROMOTE, 1.0)
    assert promotes(ACC_FLOOR, GAP_TARGET)
    assert not promotes(ACC_FLOOR - 1e-4, 0.0)
    assert not promotes(ACC_PROMOTE - 0.001, GAP_TARGET + 0.01)
    assert abs(ACC_PROMOTE - 0.5334722222222222) < 1e-15
    assert abs(GAP_TARGET - 0.04513888888888889) < 1e-15
    assert "band_hier_wide_uncapped" in ARMS and "spatial_hier_wta_outlets" in ARMS
