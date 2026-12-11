"""Schedule formulas for M21A. Does not train and does not load an E session."""
import math
from ep_eeg.m21a import BETA0, ETA0, U, beta_of, eta_of


def test_cosine_eta_endpoints():
    assert eta_of(0) == ETA0
    assert abs(eta_of(U - 1) - 0.5 * ETA0 * (1 + math.cos(math.pi * (U - 1) / U))) < 1e-15
    assert eta_of(U - 1) < 1e-3


def test_beta_holds_then_floors():
    assert beta_of(0) == BETA0
    assert beta_of(749) == BETA0
    assert abs(beta_of(750) - BETA0) < 1e-15
    end = beta_of(U - 1)
    assert 0.01 < end < BETA0
    assert end > 0.009
