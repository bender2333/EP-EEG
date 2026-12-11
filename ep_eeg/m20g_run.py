"""M20G preregistered run. T session only. Reads reports/M20G_prereg.md's gates; it does not choose them.

Block 0 is the structural resolvent (Lipschitz slope, no EEG).
Block 1 is the operating point on T runs 0-3 / 4-5, plus one finite-difference check.
Block 2 trains an architecture only when the preregistered gate passes, then promotes
to nine subjects when that screen passes.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("MNE_DATA", "/workspace/mne_data")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

from . import m14 as M
from . import m20g_graphs as G
from .m20g_resolvent import cosine, jacobian, local_index, resolvent_metrics

SCREEN = (1, 3, 8)
U_TRAIN = 200
ETA = 0.3
FD_EPS = 1e-5
FD_COSINE = 0.999
STEP_CRASH_S = 8.0


def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M20G T-only run: {seal['matches'][:3]}")
    return seal


def _receipt(name, payload):
    from ep_eeg.m13_common import now, write_receipt
    payload = {"stage": "M20G", "finished": now(), **payload}
    path = M.ROOT / "receipts" / "M20G" / name
    write_receipt(path, payload)
    return path


def structural(g):
    L = g["model"].lipschitz_per_neuron(g["n"])
    J, ids = jacobian(g, L)
    metrics = resolvent_metrics(J, local_index(ids, g["filters"]), local_index(ids, g["out"]))
    import cadence as cd
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"])).to_dict()
    metrics["certified"] = bool(cert["certified"])
    metrics["weighted_row_mass_free"] = float(cert["weighted_row_mass_free"])
    metrics["rate"] = float(cert["rate"])
    return metrics, cert


def _predict(rows):
    """Preregistered structural verdicts. Thresholds are not fit to these rows."""
    by = {(r["arch"], r["subject"]): r["structural"] for r in rows}
    out = []
    for subject in SCREEN:
        chain = by[("chain", subject)]
        crit = by[("critical_slack", subject)]
        star = by[("star", subject)]
        small = by[("big_small", subject)]
        critical = by[("big_critical", subject)]
        ratio = crit["delta"] / chain["delta"]
        checks = {
            "chain_small": bool(chain["epsilon"] < 0.05 and chain["delta"] < 1e-3),
            "critical_bounded": bool(1.0 - 1e-9 <= ratio < 5.0 and crit["epsilon"] < 0.05),
            "star_credit": bool(
                star["epsilon"] >= 0.40 and star["delta"] >= 0.02 and star["certified"]
                and star["gap"] > 0.05 and star["weighted_row_mass_free"] <= G.RHO_CAP + 1e-9
            ),
            "big_small_credit": bool(
                small["epsilon"] >= 0.15 and small["delta"] >= 10.0 * chain["delta"]
                and small["phi"] >= 5.0 * chain["phi"] and small["certified"]
                and small["weighted_row_mass_free"] <= G.RHO_CAP + 1e-9 and small["gap"] > 0.05
            ),
            "criticality_factor": bool(small["delta"] <= critical["delta"] <= 4.0 * small["delta"]),
        }
        out.append({"subject": subject, "lateral_ratio": ratio, "checks": checks,
                    "all_hold": bool(all(checks.values()))})
    return out


def _batch(data, subject):
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(17017 + subject)
    take = rng.choice(len(X), size=32, replace=False)
    return X[take], y[take], take


def _equilibrate(g, X, tol):
    return g["lr"].brain.equilibrate(M.drive(g, X), budget=M.BUDGET, tolerance=tol, damping=3)


def finite_difference(g, x_row):
    """Signed Green's column versus a one-outlet drive perturbation. Tool check, subject 1 star."""
    outlet = int(g["out"][0])
    D = M.drive(g, x_row.reshape(1, -1))
    eq0 = _equilibrate(g, x_row.reshape(1, -1), 1e-10)
    if not bool(np.asarray(eq0.converged)[0]):
        raise RuntimeError("free phase did not converge for the finite-difference check")
    D1 = D.copy()
    D1[0, outlet] += FD_EPS
    eq1 = g["lr"].brain.equilibrate(D1, budget=M.BUDGET, tolerance=1e-10, damping=3, state=eq0.state)
    if not bool(np.asarray(eq1.converged)[0]):
        raise RuntimeError("perturbed phase did not converge for the finite-difference check")
    v0 = np.asarray(eq0.state.v)[0]
    dv = (np.asarray(eq1.state.v)[0] - v0) / FD_EPS
    J, ids = jacobian(g, g["model"].slope_at(v0))
    column = np.linalg.solve(np.eye(len(ids)) - J, np.eye(len(ids))[local_index(ids, [outlet])[0]])
    return {
        "cosine": cosine(dv[ids], column),
        "max_abs": float(np.max(np.abs(dv[ids] - column))),
        "eps": FD_EPS,
        "outlet": outlet,
        "pass": bool(cosine(dv[ids], column) >= FD_COSINE),
    }


def operating(g, X):
    eq = _equilibrate(g, X, M.EVAL_TOL)
    v = np.asarray(eq.state.v)
    ok = float(np.mean(eq.converged))
    slope = g["model"].slope_at(v.mean(axis=0))
    J, ids = jacobian(g, slope)
    metrics = resolvent_metrics(J, local_index(ids, g["filters"]), local_index(ids, g["out"]))
    act = np.asarray(eq.state.activation)
    return metrics, {"converged": ok, "outlet_rms_batch": float(np.sqrt(np.mean(act[:, g["out"]] ** 2))),
                     "slope_filter_median": float(np.median(np.abs(slope[g["filters"]]))),
                     "slope_outlet_median": float(np.median(np.abs(slope[g["out"]])))}


def _trial_stats(g, data):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    n = len(data["yte"])
    A, ok = M.settle(g, data["Xte"].reshape(n * M.N_SUB, -1))
    act = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    ok = ok.reshape(n, M.N_SUB)
    pred, rej = aggregate(act, ok, fallback_class(data["ytr"]))
    scored = score(data["yte"], pred, ok)
    means = np.zeros((n, 4))
    margins = []
    usable = []
    for i in range(n):
        if not np.any(ok[i]):
            continue
        m = act[i, ok[i]].mean(axis=0)
        means[i] = m
        others = [m[k] for k in range(4) if k != int(data["yte"][i])]
        margins.append(float(m[int(data["yte"][i])] - max(others)))
        usable.append(i)
    ntr = len(data["ytr"])
    Atr, oktr = M.settle(g, data["Xtr"].reshape(ntr * M.N_SUB, -1))
    acttr = Atr[:, g["out"]].reshape(ntr, M.N_SUB, 4)
    oktr = oktr.reshape(ntr, M.N_SUB)
    tr = np.zeros((ntr, 4))
    keep_tr, keep_te = [], []
    for i in range(ntr):
        if np.any(oktr[i]):
            tr[i] = acttr[i, oktr[i]].mean(0)
            keep_tr.append(i)
    for i in usable:
        keep_te.append(i)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(tr[keep_tr], data["ytr"][keep_tr])
    pred_lda = lda.predict(means[keep_te])
    lda_acc = float((pred_lda == data["yte"][keep_te]).mean())
    rms = float(np.sqrt(np.mean(act[ok] ** 2))) if np.any(ok) else float("nan")
    return {
        "acc": scored["acc"], "kappa": scored["kappa"], "settle_rate": scored["settle_rate"],
        "rejected_trials": scored["rejected_trials"], "rejected_subwindows": scored["rejected_subwindows"],
        "margin_mean": float(np.mean(margins)) if margins else float("nan"),
        "margin_median": float(np.median(margins)) if margins else float("nan"),
        "forward_rms": rms, "lda_acc": lda_acc, "n_margin": int(len(margins)),
    }


def train_one(g, data, subject, arch):
    """Same loop as M14, with the preregistered row-mass cap 0.8."""
    from cadence.learning import LearningPhaseError as LPE
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(14000 + subject)
    nb = len(X) // M.BATCH
    refused = 0
    accepted = 0
    projections = 0
    t0 = time.time()
    step_times = []
    perm = None
    for u in range(U_TRAIN):
        t1 = time.time()
        ep, bi = divmod(u, nb)
        if bi == 0:
            perm = rng.permutation(len(X))
        idx = perm[bi * M.BATCH:(bi + 1) * M.BATCH]
        try:
            M.ep_step(g, X[idx], y[idx])
            accepted += 1
        except LPE:
            refused += 1
        if M.project(g, cap=G.RHO_CAP):
            projections += 1
        step_times.append(time.time() - t1)
        if u + 1 == 15:
            med = float(np.median(step_times))
            if med > STEP_CRASH_S:
                return {"status": "crash", "reason": "step_time", "median_step_s": med,
                        "accepted": accepted, "refused": refused, "wall_s": time.time() - t0}
        if (u + 1) % 50 == 0 or u + 1 == U_TRAIN:
            print(f"[train {arch} A{subject:02d}] u={u + 1} refused={refused} t={time.time() - t0:.0f}", flush=True)
    stats = _trial_stats(g, data)
    cert = structural(g)[0]
    return {
        "status": "done", "U": U_TRAIN, "accepted": accepted, "refused": refused,
        "projections": projections, "wall_s": time.time() - t0,
        "median_step_s": float(np.median(step_times)), **stats,
        "structural_end_epsilon": cert["epsilon"], "structural_end_delta": cert["delta"],
        "certified_end": cert["certified"], "row_mass_end": cert["weighted_row_mass_free"],
    }


def _credit_pass(structural_row, chain_row):
    s, c = structural_row, chain_row
    return bool(
        s["epsilon"] >= 0.15 and s["delta"] >= 10.0 * c["delta"] and s["certified"]
        and s["gap"] > 0.05 and s["weighted_row_mass_free"] <= G.RHO_CAP + 1e-9
    )


def _load(subject):
    seal_or_stop()
    return M.load(subject, "val")


def run_spectral(subjects):
    rows = []
    for subject in subjects:
        for arch in G.ARCHES:
            print(f"structural {arch} A{subject:02d}", flush=True)
            g = G.build(arch, subject, eta=ETA)
            metrics, cert = structural(g)
            rows.append({
                "arch": arch, "subject": subject, "structural": metrics,
                "certificate": {k: cert[k] for k in (
                    "certified", "weighted_row_mass_free", "rate", "row_mass_free", "mass_limit")},
                "init_scale": g.get("init_scale"), "n": g["n"], "n_filters": int(len(g["filters"])),
            })
            print(f"  delta {metrics['delta']:.6e} eps {metrics['epsilon']:.6f} phi {metrics['phi']:.6f} "
                  f"rho {metrics['weighted_row_mass_free']:.4f}", flush=True)
    verdicts = _predict(rows)
    path = _receipt("structural.json", {"block": "structural", "rows": rows, "verdicts": verdicts, "e_seal": seal_or_stop()})
    print("wrote", path, flush=True)
    return rows, verdicts


def run_forward(subjects, rows):
    seal = seal_or_stop()
    data = {s: _load(s) for s in subjects}
    # tool check before any operating-point number is interpreted
    g = G.build("star", 1, eta=ETA)
    x0 = data[1]["Xtr"].reshape(-1, data[1]["Xtr"].shape[-1])[0]
    fd = finite_difference(g, x0)
    _receipt("finite_difference.json", {"block": "finite_difference", "arch": "star", "subject": 1, **fd, "e_seal": seal})
    print(f"finite difference cosine {fd['cosine']:.6f} pass {fd['pass']}", flush=True)
    if not fd["pass"]:
        raise RuntimeError(f"resolvent failed the finite-difference check: {fd}")
    forward_rows = []
    for subject in subjects:
        Xb, yb, take = _batch(data[subject], subject)
        for arch in G.ARCHES:
            print(f"forward {arch} A{subject:02d}", flush=True)
            g = G.build(arch, subject, eta=ETA)
            op, batch = operating(g, Xb)
            trial = _trial_stats(g, data[subject])
            forward_rows.append({
                "arch": arch, "subject": subject, "operating": op, "batch": batch, "trial": trial,
                "batch_index_head": take[:8].tolist(),
            })
            print(f"  acc {trial['acc']:.4f} lda {trial['lda_acc']:.4f} rms {trial['forward_rms']:.6e} "
                  f"margin {trial['margin_mean']:.6e}", flush=True)
    by = {(r["arch"], r["subject"]): r for r in rows}
    gate = []
    for arch in G.ARCHES:
        if arch in ("chain", "critical_slack"):
            continue
        credit = all(_credit_pass(by[(arch, s)]["structural"], by[("chain", s)]["structural"]) for s in subjects)
        trials = [next(r["trial"] for r in forward_rows if r["arch"] == arch and r["subject"] == s) for s in subjects]
        mean_rms = float(np.mean([t["forward_rms"] for t in trials]))
        mean_acc = float(np.mean([t["acc"] for t in trials]))
        mean_lda = float(np.mean([t["lda_acc"] for t in trials]))
        separate = bool(mean_rms >= 0.02 and (mean_acc >= 0.30 or mean_lda >= 0.40))
        gate.append({
            "arch": arch, "credit": credit, "separate": separate, "train": bool(credit and separate),
            "mean_rms": mean_rms, "mean_acc": mean_acc, "mean_lda": mean_lda,
        })
    path = _receipt("forward.json", {
        "block": "forward", "rows": forward_rows, "gate": gate, "finite_difference_cosine": fd["cosine"],
        "e_seal": seal,
    })
    print("wrote", path, flush=True)
    return gate


def run_train(arches, subjects):
    seal = seal_or_stop()
    trained = []
    for arch in arches:
        for subject in subjects:
            print(f"train {arch} A{subject:02d}", flush=True)
            data = _load(subject)
            g = G.build(arch, subject, eta=ETA)
            rec = train_one(g, data, subject, arch)
            trained.append({"arch": arch, "subject": subject, **rec})
            _receipt(f"train_{arch}_A{subject:02d}.json", {"block": "train", "e_seal": seal, **trained[-1]})
    return trained


def _promote(trained):
    done = [r for r in trained if r["status"] == "done"]
    by = {}
    for r in done:
        by.setdefault(r["arch"], []).append(r)
    promote = []
    for arch, rows in by.items():
        rows = [r for r in rows if r["subject"] in SCREEN]
        if len(rows) < len(SCREEN):
            continue
        mean_acc = float(np.mean([r["acc"] for r in rows]))
        mean_margin = float(np.mean([r["margin_mean"] for r in rows]))
        if mean_acc >= 0.48 and mean_margin > 0.0:
            promote.append(arch)
    return promote


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="all", choices=("structural", "forward", "train", "all"))
    ap.add_argument("--subjects", nargs="+", type=int, default=list(SCREEN))
    a = ap.parse_args(argv)
    seal_or_stop()
    if a.block in ("structural", "all"):
        rows, verdicts = run_spectral(a.subjects)
    else:
        import json
        rows = json.loads((M.ROOT / "receipts" / "M20G" / "structural.json").read_text())["rows"]
        verdicts = None
    if a.block in ("forward", "all"):
        gate = run_forward(a.subjects, rows)
    else:
        gate = None
    if a.block == "all":
        todo = [g["arch"] for g in gate if g["train"]]
        print("train gate", todo, flush=True)
        if todo:
            trained = run_train(todo, a.subjects)
            promote = _promote(trained)
            print("promote", promote, flush=True)
            if promote and a.subjects == list(SCREEN):
                rest = [s for s in range(1, 10) if s not in SCREEN]
                more = run_train(promote, rest)
                trained.extend(more)
            _receipt("train_summary.json", {"block": "train_summary", "rows": trained, "promoted": promote,
                                            "e_seal": seal_or_stop()})
        else:
            _receipt("train_summary.json", {"block": "train_summary", "rows": [], "promoted": [],
                                            "e_seal": seal_or_stop(), "note": "no architecture passed the train gate"})
    if verdicts is not None:
        held = all(v["all_hold"] for v in verdicts)
        print("structural predictions hold" if held else "STRUCTURAL PREDICTION FAILED", flush=True)
        if not held:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
