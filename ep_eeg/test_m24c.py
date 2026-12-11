"""M24C structural checks. They do not load a session."""
import ast
from pathlib import Path

from ep_eeg.m24c import other_subjects


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m24c.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    for bad in ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE", "make_synthetic"):
        assert bad not in names


def test_pretrain_skips_the_target_and_keeps_order():
    assert other_subjects(1) == [2, 3, 4, 5, 6, 7, 8, 9]
    assert other_subjects(5) == [1, 2, 3, 4, 6, 7, 8, 9]
    assert other_subjects(9) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert 4 not in other_subjects(4)


def test_fit_reads_train_only():
    """The pooled fit helper must not touch a validation array."""
    source = Path(__file__).with_name("m24c.py").read_text()
    block = source.split("def _train_block", 1)[1].split("def fit_pooled", 1)[0]
    fit = source.split("def fit_pooled", 1)[1].split("def project_subject", 1)[0]
    assert '["train"]' in block
    assert '["val"]' not in block
    assert '["val"]' not in fit
    assert "_train_block" in fit
