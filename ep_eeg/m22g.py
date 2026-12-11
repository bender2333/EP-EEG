"""M22G: negative reciprocal competition among the four outlets.

Arm 1 is the M21G Hadamard readout with outlet-outlet edges flipped negative.
Arm 2 is the M31E Laplacian seven-band carry with that same competition and a
zero-sum readout. Row-mass cap is 0.8. No session is read at import.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model, time_shared_entry

from . import m14 as M
from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m27e as P
from . import m31e as L31
from .m20g_resolvent import jacobian, local_index, resolvent_metrics
from .m21g_graphs import (
    BIG_FROM_SMALL,
    SMALL_FROM_FRONT,
    SMALL_LAT,
    _Bag,
    _car,
    _finish,
    _front_and_lakes,
    _odd_even,
    _populations,
    activity_mode_split,
    outlet_signs,
)

WTA_BUDGET = 0.30
HIDDEN_BUDGET = 0.10
READ_BUDGET = 0.50
RHO_CAP = 0.80
U_RAW = 500
U_LAP = 1500
ARM_RAW = "m22g_wta_raw_u500"
ARM_LAP = "m22g_wta_laplacian7_u1500"
LINE_RAW = 0.5486111111111112 + 0.02
LINE_LAP = 0.7569
OUT = D.ROOT / "receipts" / "M22G"

# Published nine-subject accuracies, A01..A09. Not refit.
M21G = {
    0: [0.5520833333333334, 0.2604166666666667, 0.6145833333333334, 0.3333333333333333,
        0.2604166666666667, 0.3125, 0.4270833333333333, 0.4791666666666667, 0.5416666666666666],
    1: [0.59375, 0.4166666666666667, 0.5104166666666666, 0.5520833333333334, 0.2708333333333333,
        0.2708333333333333, 0.4270833333333333, 0.5416666666666666, 0.4583333333333333],
    2: [0.40625, 0.375, 0.625, 0.2708333333333333, 0.3645833333333333, 0.25,
        0.4166666666666667, 0.6354166666666666, 0.59375],
}
M31E = {
    0: [0.75, 0.4791666666666667, 0.75, 0.46875, 0.4375, 0.40625, 0.71875, 0.7708333333333334, 0.65625],
    1: [0.7708333333333334, 0.4479166666666667, 0.8333333333333334, 0.46875, 0.4895833333333333,
        0.40625, 0.71875, 0.7708333333333334, 0.6979166666666666],
    2: [0.78125, 0.4375, 0.75, 0.53125, 0.3645833333333333, 0.4375, 0.7708333333333334,
        0.8020833333333334, 0.625],
}
M28E_MEAN = [0.6423611111111112, 0.4305555555555556, 0.7083333333333334, 0.4513888888888889,
             0.3819444444444445, 0.3888888888888889, 0.763888888888889, 0.7569444444444443, 0.71875]


def paley_read_signs():
    """Four balanced orthogonal columns of the order-12 Paley Hadamard."""
    q = 11
    residues = {pow(i, 2, q) for i in range(1, q)}

    def chi(x):
        x %= q
        if x == 0:
            return 0
        return 1.0 if x in residues else -1.0

    quad = np.array([[chi((j - i) % q) for j in range(q)] for i in range(q)], float)
    H = np.zeros((12, 12))
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = quad - np.eye(q)
    return H[:, 1:5]


def _neg_pairs(bag, ids, path):
    ids = np.asarray(ids, np.int64)
    iu, ju = np.triu_indices(len(ids), 1)
    w = -np.ones(len(iu))
    bag._push(ids[iu], ids[ju], w, True, -1, True, path)
    bag._push(ids[ju], ids[iu], w, True, -1, True, path)


def build_wta_raw(eta=0.3):
    """Hadamard small-to-outlet block, negative edges among the four outlets."""
    p0, q0, tie, entry = time_shared_entry(M.NL, M.P, M.NL)
    ns, front0, n_front, small, hidden, out, n, entry = _populations(entry)
    bag = _Bag.empty()
    bag.oneway(p0, q0, _car().ravel()[tie], tie)
    _front_and_lakes(bag, entry, small)
    weights = np.ones((small.size, 8))
    weights[:, 4:] = outlet_signs(small.size, 4)
    bag.recip(small.ravel(), np.concatenate([hidden, out]), weights, 3)
    bag.pairs(hidden, 4)
    bag.recip(hidden, out, np.ones((len(hidden), len(out))), 4)
    _neg_pairs(bag, out, 8)
    odd, even = _odd_even(n, front0, n_front, small, hidden)
    g = _finish(
        bag, n, ns, odd, even, out, entry.ravel(), entry, ARM_RAW, eta,
        {1: SMALL_FROM_FRONT, 2: SMALL_LAT, 3: BIG_FROM_SMALL, 4: HIDDEN_BUDGET, 8: WTA_BUDGET},
    )
    g["small"] = small
    g["hidden"] = np.asarray(hidden, int)
    g["alpha"] = 0.0
    g["arch"] = ARM_RAW
    return g


def _scale_mask(eff, pre, post, mask, lip, n, budget):
    mass = np.bincount(post, np.abs(eff) * lip[pre] * mask, minlength=n)
    peak = float(mass.max()) if np.any(mask) else 0.0
    if peak <= 0.0:
        raise RuntimeError("pathway has no mass")
    out = eff.copy()
    out[mask] *= budget / peak
    return out


def _block(g, rows, cols):
    rows = np.asarray(rows, int).ravel()
    cols = np.asarray(cols, int).ravel()
    loc_r = {int(i): k for k, i in enumerate(rows)}
    loc_c = {int(i): k for k, i in enumerate(cols)}
    Mtx = np.zeros((len(rows), len(cols)))
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre = g["pre"] if "pre" in g else np.asarray(g["conn"].pre)
    post = g["post"] if "post" in g else np.asarray(g["conn"].post)
    for p, q, w in zip(pre, post, eff):
        if int(p) in loc_r and int(q) in loc_c:
            Mtx[loc_r[int(p)], loc_c[int(q)]] = w
    return Mtx


def common_fraction(Mtx):
    ones = np.ones(Mtx.shape[0])
    total = float(np.sum(Mtx ** 2))
    if total == 0.0:
        return 0.0
    common = float(np.sum((Mtx.T @ ones) ** 2) / len(ones))
    return common / total


def _relearner(ns, pre, post, eff, path, small, big, out, eta, owners):
    n = int(max(pre.max(), post.max())) + 1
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
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def build_wta_laplacian(init_seed, eta=D.ETA):
    """M31E seven-band scaffold with a zero-sum readout and negative outlets."""
    g = P.build_bands(init_seed, 7, eta=eta)
    pre = np.asarray(g["pre"]).copy()
    post = np.asarray(g["post"]).copy()
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    path = np.asarray(g["path"]).copy()
    lip = g["lip"]
    n = g["n"]
    local = path == D.PATHS["local_b"]
    eff[local] = np.abs(eff[local])
    eff = _scale_mask(eff, pre, post, local, lip, n, HIDDEN_BUDGET)
    read = path == D.PATHS["read"]
    signs = paley_read_signs()
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    loc_b = {int(i): k for k, i in enumerate(big)}
    loc_o = {int(i): k for k, i in enumerate(out)}
    for i in np.flatnonzero(read):
        a, b = int(pre[i]), int(post[i])
        if a in loc_b and b in loc_o:
            sgn = signs[loc_b[a], loc_o[b]]
        elif b in loc_b and a in loc_o:
            sgn = signs[loc_b[b], loc_o[a]]
        else:
            raise RuntimeError("read edge is not between the big lake and an outlet")
        eff[i] = sgn * abs(eff[i])
    eff = _scale_mask(eff, pre, post, read, lip, n, READ_BUDGET)
    iu, ju = np.triu_indices(len(out), 1)
    extra_pre = np.concatenate([out[iu], out[ju]])
    extra_post = np.concatenate([out[ju], out[iu]])
    extra_eff = -np.ones(extra_pre.size)
    extra_path = np.full(extra_pre.size, 6, np.int64)
    pre = np.concatenate([pre, extra_pre])
    post = np.concatenate([post, extra_post])
    eff = np.concatenate([eff, extra_eff])
    path = np.concatenate([path, extra_path])
    # lip of the old graph still matches: new edges are outlet-outlet, L unchanged
    built = _relearner(g["ns"], pre, post, eff, path, g["small"], g["big"], out, eta, g["owners"])
    wta = built["path"] == 6
    eff2 = _scale_mask(
        np.asarray(built["lr"].brain.efficacy, float), built["pre"], built["post"], wta,
        built["lip"], built["n"], WTA_BUDGET,
    )
    built["lr"].brain = built["lr"].brain.with_parameters(
        efficacy=eff2, bias=np.asarray(built["lr"].brain.bias, float)
    )
    return built


def free_row_mass(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre = g["pre"] if "pre" in g else np.asarray(g["conn"].pre)
    post = g["post"] if "post" in g else np.asarray(g["conn"].post)
    mask = g["ff"]
    inc = np.bincount(post, np.abs(eff) * g["lip"][pre] * mask, minlength=g["n"])
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def class_margin(means, y):
    vals = []
    for i, m in enumerate(np.asarray(means, float)):
        others = [m[k] for k in range(4) if k != int(y[i])]
        vals.append(float(m[int(y[i])] - max(others)))
    return float(np.mean(vals)) if vals else float("nan")


def _raw_eval(g, data):
    from eval.scoring import aggregate, fallback_class, score
    y, ytr = data["yte"], data["ytr"]
    n = len(y)
    A, ok = M.settle(g, data["Xte"].reshape(n * M.N_SUB, -1))
    ok = ok.reshape(n, M.N_SUB)
    act = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    pred, _ = aggregate(act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    means = np.zeros((n, 4))
    keep = []
    for i in range(n):
        if np.any(ok[i]):
            means[i] = act[i, ok[i]].mean(0)
            keep.append(i)
    sc["class_margin"] = class_margin(means[keep], y[keep])
    sc["activity_modes"] = activity_mode_split(means[keep])
    ntr = len(ytr)
    Atr, oktr = M.settle(g, data["Xtr"].reshape(ntr * M.N_SUB, -1))
    oktr = oktr.reshape(ntr, M.N_SUB)
    tr = np.zeros((ntr, 4))
    tr_i = []
    for i in range(ntr):
        if np.any(oktr[i]):
            tr[i] = Atr[:, g["out"]].reshape(ntr, M.N_SUB, 4)[i, oktr[i]].mean(0)
            tr_i.append(i)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(tr[tr_i], ytr[tr_i])
    sc["lda_outlet"] = float((clf.predict(means[keep]) == y[keep]).mean())
    sc["lda_gap"] = float(sc["lda_outlet"] - sc["acc"])
    return sc


def _credit(g, target):
    L = g["model"].lipschitz_per_neuron(g["n"])
    J, ids = jacobian(g, L)
    return resolvent_metrics(J, local_index(ids, target), local_index(ids, g["out"]))


def train_raw(g, data, subject, seed):
    from cadence.learning import LearningPhaseError
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(14000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // M.BATCH)
    refused = 0
    projections = 0
    slow = []
    t0 = time.time()
    perm = None
    for u in range(U_RAW):
        ts = time.time()
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * M.BATCH:(u % nb + 1) * M.BATCH]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(M.drive(g, X[sl]), y[sl])
            if M.project(g, cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            return {"crashed": True, "refused": refused, "updates": u + 1, "wall_s": time.time() - t0,
                    "projections": projections}
        if (u + 1) % 100 == 0 or u + 1 == U_RAW:
            print(f"[{ARM_RAW} A{subject:02d} s{seed}] u={u + 1} refused={refused} t={time.time() - t0:.0f}", flush=True)
    return {"crashed": len(slow) < U_RAW, "refused": refused, "updates": len(slow),
            "projections": projections, "wall_s": time.time() - t0,
            "median_step_s": float(np.median(slow))}


def train_lap(g, packed, subject, seed):
    """M31E's fresh-carry loop, with the free-free projection held at 0.8."""
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projections = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    perm = None
    for u in range(U_LAP):
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            break
        if (u + 1) % 100 == 0 or u + 1 == U_LAP:
            print(f"[{ARM_LAP} A{subject:02d} s{seed}] u={u + 1} refused={refused} "
                  f"refresh_fail={refresh_failures} t={time.time() - t0:.0f}", flush=True)
    return {
        "crashed": len(slow) < U_LAP, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
    }


def _receipt(name, payload):
    from ep_eeg.m13_common import now, write_receipt
    path = OUT / name
    payload = {"stage": "M22G", "finished": now(), **payload}
    write_receipt(path, payload)
    return path


def paired(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    ties = int(len(d) - wins - losses)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(d.mean()),
            "wins": wins, "ties": ties, "losses": losses, "p": p}


def run_raw(subject, seed):
    seal = D.seal_or_stop()
    data = M.load(subject, "val")
    g = build_wta_raw()
    cert0 = cd.certificate(g["lr"].brain, sources=range(g["ns"])).to_dict()
    sym0 = float(cd.ep_structure(g["lr"].brain, fixed_inputs=range(g["ns"])).free_asymmetry)
    credit0 = _credit(g, g["filters"])
    modes0 = common_fraction(_block(g, g["small"].ravel(), g["out"]))
    if not cert0.get("certified") or sym0 > 1e-12 or free_row_mass(g) > RHO_CAP + 1e-8:
        raise RuntimeError("raw arm failed the init certificate")
    tr = train_raw(g, data, subject, seed)
    sc = _raw_eval(g, data) if not tr["crashed"] else {}
    credit1 = _credit(g, g["filters"]) if not tr["crashed"] else None
    rec = {
        "arm": ARM_RAW, "subject": int(subject), "seed": int(seed), "U": U_RAW,
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": free_row_mass(g) if tr["crashed"] else None,
        "credit_init": credit0, "common_fraction_init": modes0, "train": tr, "test": sc,
        "credit_end": credit1,
        "common_fraction_end": None if tr["crashed"] else common_fraction(_block(g, g["small"].ravel(), g["out"])),
        "row_mass_end": free_row_mass(g),
        "certified_end": bool(cd.certificate(g["lr"].brain, sources=range(g["ns"])).certified),
        "symmetry_end": float(cd.ep_structure(g["lr"].brain, fixed_inputs=range(g["ns"])).free_asymmetry),
        "e_seal": seal, "crashed": bool(tr["crashed"]),
    }
    if not tr["crashed"]:
        rec["row_mass_init"] = credit0["rho_inf"]
    _receipt(f"{ARM_RAW}_A{subject:02d}_s{seed}.json", rec)
    if sc:
        print(f"[{ARM_RAW} A{subject:02d} s{seed}] acc={sc['acc']:.6f} margin={sc['class_margin']:.6e}", flush=True)
    return rec


def run_lap(subject, seed):
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = L31.pack_for(data, L31.ARM_LAP)
    g = build_wta_laplacian(21000 + 100 * int(subject) + int(seed))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = ARM_LAP
    xtr, _ = D._flat(packed, "train")
    D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or free_row_mass(g) > RHO_CAP + 1e-8:
        raise RuntimeError(f"laplacian arm failed init checks rho={free_row_mass(g)} sym={sym0} cert={cert0.get('certified')}")
    modes0 = common_fraction(_block(g, g["big"].ravel(), g["out"]))
    credit0 = _credit(g, g["small"].ravel())
    rho0 = free_row_mass(g)
    tr = train_lap(g, packed, subject, seed)
    rec = {
        "arm": ARM_LAP, "subject": int(subject), "seed": int(seed), "U": U_LAP,
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "common_fraction_init": modes0, "credit_init": credit0, "train": tr,
        "e_seal": seal, "crashed": bool(tr["crashed"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
    }
    if not tr["crashed"]:
        sc, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
        n = len(packed["yval"])
        means = D.trial_mean(A[:, g["out"]].reshape(n, D.M.N_SUB, 4), ok.reshape(n, D.M.N_SUB))
        sc["class_margin"] = class_margin(means, packed["yval"])
        sc["activity_modes"] = activity_mode_split(means)
        sc["pred"] = sc.get("pred")
        probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
        rec.update({
            "test": {k: v for k, v in sc.items() if k != "pred"},
            "probes": probes,
            "credit_end": _credit(g, g["small"].ravel()),
            "common_fraction_end": common_fraction(_block(g, g["big"].ravel(), g["out"])),
            "row_mass_end": free_row_mass(g),
            "certified_end": bool(E.certificate_now(g).get("certified")),
            "symmetry_end": E.symmetry_gap(g),
            "acc_alpha0": None,
        })
        saved = g["alpha"]
        g["alpha"] = 0.0
        try:
            sc0, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            rec["acc_alpha0"] = sc0["acc"]
        finally:
            g["alpha"] = saved
        del tr_sc, Atr, oktr
        print(f"[{ARM_LAP} A{subject:02d} s{seed}] acc={sc['acc']:.6f} class_margin={sc['class_margin']:.6e}", flush=True)
    _receipt(f"{ARM_LAP}_A{subject:02d}_s{seed}.json", rec)
    return rec


def _load_job(arm, subject, seed):
    path = OUT / f"{arm}_A{subject:02d}_s{seed}.json"
    if path.exists():
        import json
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    if arm == ARM_RAW:
        return run_raw(subject, seed)
    return run_lap(subject, seed)


def _screen_rows(arm):
    return [_load_job(arm, s, 0) for s in (1, 3, 8)]


def _mean_acc(rows):
    return float(np.mean([r["test"]["acc"] for r in rows]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=("screen", "confirm", "all"))
    a = ap.parse_args(argv)
    D.seal_or_stop()
    raw_rows = _screen_rows(ARM_RAW)
    lap_rows = _screen_rows(ARM_LAP)
    raw_acc = _mean_acc(raw_rows)
    lap_acc = _mean_acc(lap_rows)
    summary = {
        "raw_mean": raw_acc, "lap_mean": lap_acc,
        "raw_promote_screen": bool(raw_acc >= LINE_RAW and all(not r["crashed"] and r["certified_end"] for r in raw_rows)),
        "lap_promote": bool(lap_acc >= LINE_LAP and all(not r["crashed"] and r.get("certified_end") for r in lap_rows)),
        "e_seal": D.seal_or_stop(),
    }
    print("screen", summary, flush=True)
    _receipt("screen_summary.json", summary)
    if a.phase == "screen":
        return
    confirm = {}
    if summary["raw_promote_screen"]:
        seed0 = [_load_job(ARM_RAW, s, 0) for s in range(1, 10)]
        margin0 = float(np.mean([r["test"]["class_margin"] for r in seed0]))
        acc0 = [r["test"]["acc"] for r in seed0]
        confirm["raw_seed0_margin"] = margin0
        confirm["raw_seed0_acc"] = acc0
        confirm["raw"] = {"0": {
            "vs_M21G": paired(acc0, M21G[0]),
        }}
        if margin0 > 0.0:
            for seed in (1, 2):
                rows = [_load_job(ARM_RAW, s, seed) for s in range(1, 10)]
                acc = [r["test"]["acc"] for r in rows]
                confirm["raw"][str(seed)] = {"vs_M21G": paired(acc, M21G[seed]), "acc": acc}
            mat = np.vstack([
                acc0,
                confirm["raw"]["1"]["acc"],
                confirm["raw"]["2"]["acc"],
            ])
            confirm["raw_subject_mean"] = mat.mean(0).tolist()
            confirm["raw_vs_M28E"] = paired(mat.mean(0), M28E_MEAN)
        else:
            confirm["raw_stopped"] = "nine-subject seed-0 class margin is not positive"
    if summary["lap_promote"]:
        confirm["lap"] = {}
        mat = []
        for seed in (0, 1, 2):
            rows = [_load_job(ARM_LAP, s, seed) for s in range(1, 10)]
            acc = [r["test"]["acc"] for r in rows]
            mat.append(acc)
            confirm["lap"][str(seed)] = {
                "acc": acc,
                "vs_M31E": paired(acc, M31E[seed]),
            }
        confirm["lap_subject_mean"] = np.mean(mat, axis=0).tolist()
        confirm["lap_vs_M28E"] = paired(confirm["lap_subject_mean"], M28E_MEAN)
        confirm["lap_vs_M31E_mean"] = paired(confirm["lap_subject_mean"], np.mean(list(M31E.values()), axis=0))
    _receipt("confirm_summary.json", confirm)


if __name__ == "__main__":
    main()
