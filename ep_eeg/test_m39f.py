"""Checks for the locked M39F graph. No EEG is synthesized here."""
import numpy as np

from ep_eeg.m39f import (
    GAMMA_TARGET, N_LOCAL, PRE_SUBJECTS, TARGETS, W_INH, fresh_outlet, prepare, set_intralake,
)
from ep_eeg import m20d as D
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m36e import free_row_mass


def test_pretrain_roster_excludes_the_three_bad_subjects():
    assert 88 not in PRE_SUBJECTS and 92 not in PRE_SUBJECTS and 100 not in PRE_SUBJECTS
    assert set(TARGETS).isdisjoint(PRE_SUBJECTS)
    assert len(PRE_SUBJECTS) == 97
    assert GAMMA_TARGET == 0.10
    assert W_INH == -0.05


def test_intralake_inhibition_keeps_the_certificate():
    g = prepare(21001, inhibit=True)
    local = g["path"] == D.PATHS["local_s"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert int(local.sum()) == N_LOCAL
    assert np.allclose(eff[local], -0.05)
    cert = certificate_now(g)
    assert cert["certified"]
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.80
    assert float(g["lr"].config.decay) == 1e-4


def test_fresh_outlet_keeps_the_lakes():
    trained = prepare(39000, inhibit=False)
    eff = np.asarray(trained["lr"].brain.efficacy, float).copy()
    local = trained["path"] == D.PATHS["local_s"]
    eff[local] = -0.2
    trained["lr"].brain = trained["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(trained["lr"].brain.bias, float).copy(),
    )
    fresh_outlet(trained, 39000)
    got = np.asarray(trained["lr"].brain.efficacy, float)
    fresh = prepare(39000, inhibit=False)
    mask = (trained["path"] == D.PATHS["read"]) | (trained["path"] == 6)
    assert np.allclose(got[mask], np.asarray(fresh["lr"].brain.efficacy, float)[mask])
    assert np.allclose(got[local], -0.2)
    assert symmetry_gap(trained) == 0.0
    assert certificate_now(trained)["certified"]
    untouched = prepare(39001, inhibit=False)
    set_intralake(untouched, -0.05)
    assert np.allclose(np.asarray(untouched["lr"].brain.efficacy, float)[untouched["path"] == D.PATHS["local_s"]], -0.05)
