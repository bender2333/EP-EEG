"""M40D harness. The spatial choice is locked; this file does not score a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m40d import ARM_CAR, ARM_EPOCH, EARLY, LATE, LINE, N_EARLY, prepare
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m36e import RHO_CAP, free_row_mass
from eval.preprocess import SUB_STARTS, fit_preproc


def test_locked_constants_and_no_e_loader_in_pack():
    tree = ast.parse((Path(__file__).resolve().parent / "m40d.py").read_text())
    pack = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack")
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(pack)}
    assert "load_e_session" not in names
    assert ARM_CAR == "m40d_car_then_laplacian_on_m38e"
    assert ARM_EPOCH == "m40d_dual_epoch_csp_on_m38e"
    assert abs(LINE - 0.7141203703703703) < 1e-15
    assert (EARLY.start, EARLY.stop, LATE.start, LATE.stop, N_EARLY) == (0, 375, 250, 750, 5)
    assert all(SUB_STARTS[t] + 125 <= 375 for t in range(N_EARLY))
    assert SUB_STARTS[N_EARLY] < 375 < SUB_STARTS[N_EARLY] + 125


def test_default_preproc_does_not_mix_channels_and_car_is_opt_in():
    rng = np.random.default_rng(0)
    eeg = rng.normal(size=(22, 4000))
    eeg += np.linspace(-2.0, 2.0, 4000)
    eog = rng.normal(size=(3, 4000))
    run = (eeg, eog)
    plain = fit_preproc([run])
    mixed = fit_preproc([run], spatial="car")
    assert plain.spatial == "" and mixed.spatial == "car"
    assert not np.allclose(plain.mean, mixed.mean)


def test_graph_matches_the_m38e_certificate():
    g = prepare(1, 0)
    assert g["ns"] == 128
    assert certificate_now(g)["certified"]
    assert symmetry_gap(g) == 0.0
    assert abs(free_row_mass(g) - 0.7999999999999999) < 1e-12
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    assert float(g["lr"].config.decay) == 1e-4
