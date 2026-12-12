"""M20D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import (
    BANDS, BUDGET, FREE_CAP, LAKES, N_BIG, N_OUT, N_SMALL, NL, PATHS, ARMS,
    build, certificate, condition_sensory, free_mass, hop_gain, incoming, lake_of_channel,
    layer_index, sensory, square_pool,
)


def test_no_e_loader():
    root = Path(__file__).resolve().parent
    bad = ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE")
    for path in root.glob("m20d*.py"):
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
        for name in bad:
            assert name not in names and name not in constants, path.name


def test_partition_covers_every_lead_once():
    from eval.t_only_bnci import CHANNEL_NAMES
    owner = lake_of_channel()
    assert owner.shape == (22,)
    assert set(owner.tolist()) == {0, 1, 2}
    assert [len(ch) for _n, ch in LAKES] == [7, 7, 8]
    flat = [c for _n, ch in LAKES for c in ch]
    assert sorted(flat) == list(range(22))
    # the names the partition was written against
    assert CHANNEL_NAMES[:22][1] == "FC3"
    assert CHANNEL_NAMES[LAKES[0][1][0]] == "FC3"
    assert CHANNEL_NAMES[LAKES[2][1][0]] == "Fz"
    assert BANDS == ((8.0, 12.0), (12.0, 20.0), (20.0, 30.0))


def test_square_pool_is_shift_invariant_and_finite():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 11, 32, 22))
    a = square_pool(x)
    b = square_pool(x + 3.0)  # CAR removes a common offset per time sample
    assert a.shape == (2, 11, 22)
    assert np.allclose(a, b)
    assert np.isfinite(a).all()


def test_graph_is_certified_symmetric_and_degree_matched():
    for arm in ARMS:
        g = build(arm, 11)
        cert = certificate(g)
        assert cert["certified"], (arm, cert)
        assert free_mass(g) <= FREE_CAP + 1e-9
        eff = np.asarray(g["lr"].brain.efficacy, float)
        rev = np.asarray(g["lr"].reverse)
        paired = np.flatnonzero(rev >= 0)
        assert np.allclose(eff[paired], eff[rev[paired]])
        # sources have no reverse edge
        sense = np.flatnonzero(g["path"] == PATHS["sense"])
        assert np.all(rev[sense] < 0)
        assert np.all(g["pre"][sense] < g["ns"])
        # no cross-lake small-small synapse
        small = g["small"]
        pre, post = g["pre"], g["post"]
        for a in range(3):
            for b in range(a + 1, 3):
                aa, bb = set(small[a].tolist()), set(small[b].tolist())
                cross = [(int(i), int(j)) for i, j in zip(pre, post) if int(i) in aa and int(j) in bb]
                assert cross == []
        joint = g["path"] == PATHS["joint"]
        assert bool(joint.any()) == arm.endswith("joint")
        # bridge is complete bipartite, 12 ↔ 12
        bridge = (g["path"] == PATHS["bridge"]) & (g["post"] >= g["ns"])
        # each directed bridge edge once each way: 12*12*2
        assert int(bridge.sum()) == N_BIG * (3 * N_SMALL) * 2
        for name, budget in BUDGET.items():
            if name == "joint" and not arm.endswith("joint"):
                continue
            mass = incoming(g, g["path"] == PATHS[name])
            assert abs(float(mass.max()) - budget) < 1e-8, (arm, name, mass.max())
        # at v = 0 the outlet→big→small product is the degree-matched prediction
        lid = layer_index(g)
        slope = np.full(g["n"], 0.5)
        slope[:g["ns"]] = 1.0
        ob = hop_gain(pre, post, eff, slope, lid, lid, 3, 2)
        bs = hop_gain(pre, post, eff, slope, lid, lid, 2, 1)
        # read budget 0.63 sits on the outlet (fan 12); big fan from outlets is 4, so gain is 0.63/3
        assert abs(ob - BUDGET["read"] / 3) < 1e-8, ob
        assert abs(bs - BUDGET["bridge"]) < 1e-8, bs
        assert ob * bs > 1 / 20
        if arm.endswith("joint"):
            os_ = hop_gain(pre, post, eff, slope, lid, lid, 3, 1)
            assert abs(os_ - BUDGET["joint"] / 3) < 1e-8, os_


def test_sensory_is_excitatory_and_bridge_is_matched():
    g = build("band_hier", 5)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == PATHS["sense"]
    assert np.all(eff[sense] > 0)
    small, big = g["small"].ravel(), g["big"].ravel()
    pre, post = g["pre"], g["post"]
    bridge = g["path"] == PATHS["bridge"]

    def w(a, b):
        m = bridge & (((pre == a) & (post == b)) | ((pre == b) & (post == a)))
        return float(np.abs(eff[m]).mean())

    matched = [w(int(small[i]), int(big[i])) for i in range(len(small))]
    off = w(int(small[0]), int(big[1]))
    assert min(matched) > 20 * off


def test_conditioning_sets_drive_rms_without_labels():
    g = build("spatial_hier", 9)
    rng = np.random.default_rng(2)
    src = rng.uniform(0.05, 0.5, size=(128, g["ns"]))
    info = condition_sensory(g, src)
    assert info["v_rms_median"] == np.float64(1.0) or abs(info["v_rms_median"] - 1.0) < 1e-6
    assert certificate(g)["certified"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert np.all(eff[g["path"] == PATHS["sense"]] > 0)
    assert free_mass(g) <= FREE_CAP + 1e-9


def test_random_drive_settles_and_sources_stay_clamped():
    g = build("spatial_hier", 3)
    rng = np.random.default_rng(1)
    src = rng.uniform(0.0, 0.8, size=(4, g["ns"]))
    drive = np.zeros((4, g["n"]))
    drive[:, :g["ns"]] = src
    eq = g["lr"].brain.equilibrate(drive, budget=2000, tolerance=1e-4, damping=3)
    assert np.all(eq.converged)
    act = np.asarray(eq.state.activation)
    assert np.allclose(act[:, :g["ns"]], src, atol=1e-6)
    assert np.isfinite(act[:, g["out"]]).all()


def test_sensory_shapes_on_a_segment_of_zeros():
    seg = np.zeros((2, NL, 750))
    spatial = sensory(seg, True)
    bands = sensory(seg, False)
    assert spatial.shape == (2, 11, 22)
    assert bands.shape == (2, 11, 66)
    assert np.allclose(spatial, 0.0)
    assert np.allclose(bands, 0.0)
