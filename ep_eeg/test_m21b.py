"""M21B structural checks. They do not load a session."""
import ast
from pathlib import Path

from ep_eeg.m21b import BUDGET, MU_BETA, PATH, THETA_GAMMA, build_hierarchy


def test_no_iv2a_e_request():
    text = Path(__file__).with_name("m21b.py").read_text()
    tree = ast.parse(text)
    constants = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            constants.add(node.value)
    assert not any("001-2014/A" in c and c.endswith("E.mat") for c in constants)
    assert "004-2014/B" in text


def test_rhythm_partition_and_certificate():
    assert set(MU_BETA) | set(THETA_GAMMA) == set(range(8))
    assert set(MU_BETA) & set(THETA_GAMMA) == set()
    g = build_hierarchy(21000)
    from ep_eeg.m21e import certificate_now, symmetry_gap
    from ep_eeg.m36e import free_row_mass
    cert = certificate_now(g)
    assert cert["certified"]
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.8 + 1e-9
    # Band 0 (4-8 Hz) reaches only the theta/gamma meso, not the mu/beta meso.
    pre, post, path = g["pre"], g["post"], g["path"]
    small = g["small"]
    meso = g["meso"]
    bridge = path == PATH["bridge"]
    band0 = set(small[0].tolist())
    mu = set(meso[0].tolist())
    th = set(meso[1].tolist())
    touched = set()
    for a, b in zip(pre[bridge], post[bridge]):
        pair = {int(a), int(b)}
        if pair & band0:
            touched |= pair & (mu | th)
    assert touched <= th
    assert touched & th
    assert abs(sum(BUDGET[k] for k in ("read", "skip", "wta")) - 0.80) < 1e-12
