"""M19C constants and the promotion rule. No session is loaded here."""
from __future__ import annotations

FB8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
MUBETA = ((8.0, 12.0), (16.0, 24.0))
LOG_EPS = 1e-3
LOG_SCALE = 0.5
ACC_GAIN = 0.03
LDA_GAIN = 0.05
TIE = 0.02
SCREEN = (1, 3, 8)
ARM_ORDER = ("log", "log_rms", "mubeta", "mubeta_log", "mubeta_rms", "fbank")
# Published FBCSP seed 0, receipts/M15/front/summary.json. Not re-estimated here.
FBCSP3 = (0.7708333333333334, 0.7916666666666666, 0.71875)
FBCSP9 = (
    0.7708333333333334, 0.4166666666666667, 0.7916666666666666, 0.4375, 0.6875,
    0.3645833333333333, 0.65625, 0.71875, 0.6666666666666666,
)


def passes(acc, lda, head, c_acc, c_lda, acc_gain=ACC_GAIN, lda_gain=LDA_GAIN):
    """Preregistered screen rule. ``head`` is the clean linear EP readout."""
    argmax_ok = acc >= c_acc + acc_gain
    ceiling_ok = lda >= c_lda + lda_gain and head >= c_acc + acc_gain
    return bool(argmax_ok or ceiling_ok)


def choose(rows):
    """``rows`` are the arms that already passed. None when the list is empty."""
    if not rows:
        return None
    best_acc = max(r["acc"] for r in rows)
    close = [r for r in rows if best_acc - r["acc"] < TIE]
    rank = {name: i for i, name in enumerate(ARM_ORDER)}
    close.sort(key=lambda r: (-r["lda"], rank[r["arm"]]))
    return close[0]["arm"]
