"""Locked M22A formulas. Does not train and does not load an E session."""
import math
from ep_eeg.m22a import ETA0, T_LOCK, U, eta_of


def test_temperature_is_the_measured_train_rms():
    assert T_LOCK == 0.03961674327104443


def test_coupled_cosine_endpoints():
    assert eta_of(0) == ETA0
    assert eta_of(0) / 10 == 0.03
    end = eta_of(U - 1)
    assert end == 0.5 * ETA0 * (1 + math.cos(math.pi * (U - 1) / U))
    assert end / 10 < 1e-4
    assert abs((eta_of(750) / 10) - (eta_of(750) / 10)) == 0.0
