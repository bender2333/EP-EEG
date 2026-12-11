"""M22B structural checks. They do not load a session."""
import ast
from pathlib import Path

from ep_eeg.m22b import WIDE_BUDGET, build_flat, build_wide


def test_no_iv2a_e_url():
    text = Path(__file__).with_name("m22b.py").read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            assert "001-2014/A" not in value
    assert "004-2014/B" in text


def test_flat_is_even_odd_and_wide_is_four_columns():
    from ep_eeg.m21e import certificate_now, symmetry_gap
    from ep_eeg.m36e import free_row_mass
    flat = build_flat(31000, 32, 2)
    assert flat["small"].shape == (3, 4)
    assert flat["big"].size == 12
    assert len(flat["out"]) == 2
    assert certificate_now(flat)["certified"]
    assert symmetry_gap(flat) == 0.0
    assert free_row_mass(flat) <= 0.8 + 1e-9
    # An even source reaches only the first half of each small lake.
    pre, post, path = flat["pre"], flat["post"], flat["path"]
    from ep_eeg.m20d import PATHS
    sense = path == PATHS["sense"]
    first = set(flat["small"][:, :2].ravel().tolist())
    second = set(flat["small"][:, 2:].ravel().tolist())
    for s, dst in zip(pre[sense], post[sense]):
        if int(s) % 2 == 0:
            assert int(dst) in first
        else:
            assert int(dst) in second
    wide = build_wide(21000)
    assert wide["small"].shape == (3, 8)
    assert wide["n"] == 168
    assert certificate_now(wide)["certified"]
    assert symmetry_gap(wide) == 0.0
    assert free_row_mass(wide) <= 0.8 + 1e-9
    sense = wide["path"] == PATHS["sense"]
    tonic_even = set(wide["small"][:, 0:2].ravel().tolist())
    for s, dst in zip(wide["pre"][sense], wide["post"][sense]):
        if int(s) < 64 and int(s) % 2 == 0:
            assert int(dst) in tonic_even
        if int(s) >= 64:
            assert int(dst) not in tonic_even
    assert abs(WIDE_BUDGET["read"] + WIDE_BUDGET["wta"] - 0.80) < 1e-12
