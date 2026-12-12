"""M25G: phasic contrast on the Laplacian shrinkage CSP, with decay 1e-4.

Arm 1 keeps every source on every small-lake neuron. Arm 2 sends tonic
sources to the first half of each small lake and phasic sources to the
second half. No session is read at import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m35e as E35

U = 1500
DECAY = 1e-4
ARM_FULL = "m25g_phasic_tonic_laplacian_shrinkage_csp_decay"
ARM_SEG = "m25g_segregated_magnocellular_parvocellular_8band_laplacian_decay"
ARMS = (ARM_FULL, ARM_SEG)
OUT = D.ROOT / "receipts" / "M25G"
# Published nine-subject accuracies, A01..A09. Frozen in reports/M25G_prereg.md.
M24G = {
    0: [0.75, 0.53125, 0.8020833333333334, 0.5520833333333334, 0.7291666666666666,
        0.4479166666666667, 0.875, 0.75, 0.75],
    1: [0.7708333333333334, 0.53125, 0.84375, 0.5625, 0.6666666666666666,
        0.4479166666666667, 0.8854166666666666, 0.7604166666666666, 0.7604166666666666],
    2: [0.7604166666666666, 0.5416666666666666, 0.8333333333333334, 0.5729166666666666,
        0.6354166666666666, 0.4375, 0.8854166666666666, 0.7604166666666666, 0.75],
}
M35E = {
    0: [0.7395833333333334, 0.5208333333333334, 0.8229166666666666, 0.625, 0.59375,
        0.4375, 0.8645833333333334, 0.7916666666666666, 0.7395833333333334],
    1: [0.7395833333333334, 0.5520833333333334, 0.8229166666666666, 0.6041666666666666,
        0.59375, 0.4270833333333333, 0.8645833333333334, 0.78125, 0.7395833333333334],
    2: [0.7604166666666666, 0.5104166666666666, 0.8229166666666666, 0.6145833333333334,
        0.5833333333333334, 0.4375, 0.875, 0.8333333333333334, 0.7604166666666666],
}
M21C = {i: list(E35.M21_SEEDS[i]) for i in range(3)}
M32E = {i: list(E35.M32_SEEDS[i]) for i in range(3)}


def phasic_of(tonic):
    tonic = np.asarray(tonic, np.float64)
    out = np.zeros_like(tonic)
    out[:, 1:] = tonic[:, 1:] - tonic[:, :-1]
    return out


def _train_standardize(train, val):
    rows = np.asarray(train, np.float64).reshape(-1, train.shape[-1])
    mu = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (train - mu) / std, (val - mu) / std, mu, std


def _spec(arm):
    if arm == ARM_FULL:
        return E35.BANDS7, 56, False
    if arm == ARM_SEG:
        return C20.BANDS8, 64, True
    raise ValueError(arm)


def pack(data, arm):
    bands, n_tonic, _seg = _spec(arm)
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = E35.laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = E35.laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = E35.fit_extremal(seg_tr, ytr, bands, reg=E35.GAMMA)
    raw_tr = C20.csp_logpower(seg_tr, filters, bands)
    raw_va = C20.csp_logpower(seg_va, filters, bands)
    if raw_tr.shape[-1] != n_tonic:
        raise RuntimeError(f"expected {n_tonic} tonic sources, got {raw_tr.shape[-1]}")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, E35.LAM)
    ptr, pva, mu, std = _train_standardize(phasic_of(ztr), phasic_of(zva))
    meta = dict(meta)
    meta["bands"] = [list(b) for b in bands]
    meta["reg"] = float(E35.GAMMA)
    meta["laplacian"] = True
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["n_tonic"] = int(n_tonic)
    meta["kind"] = "laplacian_shrinkage_csp_ema_plus_phasic"
    return {
        "train": np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1)),
        "val": np.ascontiguousarray(np.concatenate([zva, pva], axis=-1)),
        "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def _relearner(ns, pre, post, eff, path, small, big, out, eta):
    n = int(max(int(pre.max()), int(post.max()))) + 1
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[ns:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": (pre >= ns) & (post >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": np.full(ns, -1, int),
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def segregate(g, n_tonic):
    """Keep tonic on the first half of each small lake and phasic on the second."""
    small = np.asarray(g["small"], int)
    first = set(small[:, :2].ravel().tolist())
    second = set(small[:, 2:].ravel().tolist())
    if len(first) != 6 or len(second) != 6 or first & second:
        raise RuntimeError("small-lake halves are not a partition of 12")
    sense = g["path"] == D.PATHS["sense"]
    keep = np.ones(len(g["pre"]), bool)
    for i in np.flatnonzero(sense):
        src, dst = int(g["pre"][i]), int(g["post"][i])
        allowed = first if src < n_tonic else second
        keep[i] = dst in allowed
    if int((~keep & sense).sum()) == 0:
        raise RuntimeError("segregation deleted nothing")
    eff = np.asarray(g["lr"].brain.efficacy, float)
    built = _relearner(
        g["ns"], g["pre"][keep], g["post"][keep], eff[keep], g["path"][keep],
        g["small"], g["big"], np.asarray(g["out"], int), g["eta"],
    )
    return built


def prepare(subject, seed, arm):
    _, n_tonic, split = _spec(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, n_tonic * 2)
    if split:
        g = segregate(g, n_tonic)
    if not g["lr"].config.centered:
        raise RuntimeError("the learner is not centered")
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = C21.F.ALPHA_HALF
    g["arm_m25"] = arm
    return g


def class_margin(means, y):
    vals = []
    for i, m in enumerate(np.asarray(means, float)):
        others = [m[k] for k in range(4) if k != int(y[i])]
        vals.append(float(m[int(y[i])] - max(others)))
    return float(np.mean(vals)) if vals else float("nan")


def _score(g, packed):
    sc, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    _, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    means = D.trial_mean(A[:, :, g["out"]], ok)
    tr_means = D.trial_mean(Atr[:, :, g["out"]], oktr)
    sc["class_margin"] = class_margin(means, packed["yval"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(tr_means, packed["ytrain"], means, packed["yval"])
    return sc, probes


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_job(subject, arm, seed):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or g["lr"].config.decay != DECAY:
        raise RuntimeError(f"{arm} failed init checks sym={sym0} cert={cert0.get('certified')}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = C20.train_job(g, packed, subject, seed, U, log=log)
    tr.pop("step_s", None)
    rec = {
        "stage": "M25G", "arm": arm, "subject": int(subject), "seed": int(seed), "U": U,
        "ns": int(g["ns"]), "alpha": float(g["alpha"]), "decay": float(g["lr"].config.decay),
        "centered": bool(g["lr"].config.centered),
        "cert_init": cert0, "symmetry_init": sym0, "sense_condition": sense,
        "standardize": _jsonable(packed["standardize"]),
        "train": tr, "e_seal": seal, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
    }
    if not tr["crashed"]:
        sc, probes = _score(g, packed)
        pred = sc.pop("pred", None)
        updates = max(int(tr["updates"]), 1)
        sc["refusal_rate"] = float(tr["refused"]) / updates
        rec.update({"test": sc, "pred": pred, "y": packed["yval"].tolist(), "probes": probes})
        print(f"[{arm} A{subject:02d} s{seed}] acc={sc['acc']:.6f} "
              f"class_margin={sc['class_margin']:.6e}", flush=True)
    from ep_eeg.m13_common import env_info, now, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    path = OUT / f"{arm}_A{subject:02d}_s{seed}.json"
    write_receipt(path, {"finished": now(), **rec})
    return rec


def _path(arm, subject, seed):
    return OUT / f"{arm}_A{subject:02d}_s{seed}.json"


def load_job(arm, subject, seed):
    path = _path(arm, subject, seed)
    if path.exists():
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    return run_job(subject, arm, seed)


def sign_test(a, b):
    from scipy.stats import binomtest
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    ties = int(len(d) - wins - losses)
    n = wins + losses
    p = 1.0 if n == 0 else float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
            "wins": wins, "ties": ties, "losses": losses, "p": p}


def wilcoxon_test(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_diff": float(d.mean()), "wins": wins, "ties": int(len(d) - wins - losses),
            "losses": losses, "p": p}


def _valid(rec):
    if rec.get("crashed") or "test" not in rec or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified"):
        return False
    if rec.get("symmetry_end") != 0.0 or rec.get("symmetry_init") != 0.0:
        return False
    if rec.get("decay") != DECAY or not rec.get("centered"):
        return False
    test = rec["test"]
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec["train"].get("refused", 0) / updates > 0.02:
        return False
    return True


def _nine(arm, seed):
    acc, ok = [], True
    for subject in range(1, 10):
        rec = json.loads(_path(arm, subject, seed).read_text())
        if not _valid(rec):
            ok = False
        acc.append(rec["test"]["acc"])
    return acc, ok


def summarize(arm):
    seeds = {}
    mat = []
    all_ok = True
    tables = {"M24G": M24G, "M35E": M35E, "M21C": M21C, "M32E": M32E}
    for seed in (0, 1, 2):
        acc, ok = _nine(arm, seed)
        all_ok = all_ok and ok
        mat.append(acc)
        row = {"acc": acc, "valid": ok}
        for name, vec in tables.items():
            row[f"vs_{name}"] = sign_test(acc, vec[seed])
            row[f"wilcoxon_{name}"] = wilcoxon_test(acc, vec[seed])
        seeds[str(seed)] = row
    means = np.mean(mat, axis=0)
    three = {"per_subject": means.tolist(), "mean": float(means.mean())}
    for name, vec in tables.items():
        base = np.mean(list(vec.values()), axis=0)
        three[f"vs_{name}"] = sign_test(means, base)
        three[f"wilcoxon_{name}"] = wilcoxon_test(means, base)
    crown = bool(
        all_ok
        and three["mean"] > 0.6886574074074074
        and three["vs_M21C"]["mean_diff"] > 0
        and three["vs_M21C"]["p"] < 0.05
    )
    return {"arm": arm, "seeds": seeds, "all_valid": all_ok, "three_seed": three, "crown": crown}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--arm", required=True, choices=ARMS)
    j.add_argument("--subject", type=int, required=True)
    j.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(summarize(a.arm), indent=2))
        return
    load_job(a.arm, a.subject, a.seed)


if __name__ == "__main__":
    main()
