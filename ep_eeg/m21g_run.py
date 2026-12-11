"""M21G training. T session only. Gates are the ones in reports/M21G_prereg.md."""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("MNE_DATA", "/workspace/mne_data")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

from . import m14 as M
from . import m21g_graphs as G
from .m20g_resolvent import jacobian, local_index, resolvent_metrics

SCREEN = (1, 3, 8)
U_TRAIN = 500
ETA = 0.3
PROMOTE_ACC = 0.56
PROMOTE_ACC_SOFT = 0.54
STEP_CRASH_S = 8.0

# Published T-val vectors. Not refit here. Order is A01..A09.
# Arm C at U=500: M20D section 1 (seed 0) and section 4 (seeds 1, 2).
C_ACC = {
    0: [0.4479166666666667, 0.25, 0.3229166666666667, 0.25, 0.25, 0.2604166666666667, 0.25, 0.59375, 0.4375],
    1: [0.25, 0.25, 0.2916666666666667, 0.25, 0.25, 0.2916666666666667, 0.25, 0.3645833333333333, 0.4270833333333333],
    2: [0.4479166666666667, 0.25, 0.3854166666666667, 0.25, 0.25, 0.2916666666666667, 0.34375, 0.5104166666666666, 0.4166666666666667],
}
# M20D spatial_hier.
M20D_ACC = {
    0: [0.4583333333333333, 0.2395833333333333, 0.46875, 0.25, 0.2395833333333333, 0.25, 0.4270833333333333, 0.5833333333333334, 0.4895833333333333],
    1: [0.4791666666666667, 0.2916666666666667, 0.5416666666666666, 0.3333333333333333, 0.2708333333333333, 0.25, 0.3125, 0.5, 0.5],
    2: [0.5729166666666666, 0.25, 0.5416666666666666, 0.3854166666666667, 0.25, 0.34375, 0.3958333333333333, 0.5729166666666666, 0.5625],
}
# M22E bsl_carry_fresh_half, the exp(-1/2) arm.
M22E_ACC = {
    0: [0.4791666666666667, 0.23958333333333334, 0.5104166666666666, 0.25, 0.2708333333333333, 0.2604166666666667, 0.4166666666666667, 0.6041666666666666, 0.53125],
    1: [0.5208333333333334, 0.28125, 0.5208333333333334, 0.3020833333333333, 0.28125, 0.25, 0.3333333333333333, 0.5416666666666666, 0.5],
    2: [0.6354166666666666, 0.2604166666666667, 0.53125, 0.40625, 0.2708333333333333, 0.34375, 0.3958333333333333, 0.5833333333333334, 0.59375],
}
# M20G big_small, seed 0 only. U=200.
M20G_ACC = {
    0: [0.59375, 0.2604166666666667, 0.6145833333333334, 0.2708333333333333, 0.25, 0.2604166666666667, 0.3333333333333333, 0.40625, 0.625],
}


def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M21G T-only run: {seal['matches'][:3]}")
    return seal


def _receipt(name, payload):
    from ep_eeg.m13_common import now, write_receipt
    path = M.ROOT / "receipts" / "M21G" / name
    write_receipt(path, {"stage": "M21G", "finished": now(), **payload})
    return path


def structural(g):
    import cadence as cd
    L = g["model"].lipschitz_per_neuron(g["n"])
    J, ids = jacobian(g, L)
    metrics = resolvent_metrics(J, local_index(ids, g["filters"]), local_index(ids, g["out"]))
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
    sym = cd.ep_structure(g["lr"].brain, fixed_inputs=range(g["ns"]))
    metrics["certified"] = bool(cert.certified)
    metrics["weighted_row_mass_free"] = float(cert.weighted_row_mass_free)
    metrics["gap_certificate_rate"] = float(cert.rate)
    metrics["free_asymmetry"] = float(sym.free_asymmetry)
    metrics["weight_modes"] = G.weight_mode_split(G.outlet_matrix(g))
    return metrics


def _cache_previous(cache, indices):
    h = np.zeros((len(indices), cache.shape[1]))
    nsub = M.N_SUB
    for k, i in enumerate(np.asarray(indices, int)):
        if int(i) % nsub == 0:
            continue
        h[k] = cache[int(i) - 1]
    return h


def _drive_rows(g, Xrows, h):
    drive = M.drive(g, Xrows)
    if g["alpha"] != 0.0:
        drive[:, g["carry_idx"]] += float(g["alpha"]) * h
    return drive


def refresh_cache(g, X):
    nsub = M.N_SUB
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    sources = np.asarray(X, float).reshape(n, nsub, g["ns"])
    big = g["carry_idx"]
    cache = np.zeros((len(X), len(big)))
    alpha = float(g["alpha"])
    for start in range(0, n, 32):
        sl = sources[start:start + 32]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = g["lr"].brain.equilibrate(drive, budget=M.BUDGET, tolerance=M.TOL, damping=3)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            cache[rows] = act[:, big]
            h = act[:, big]
    return cache


def _lda(Ftr, ytr, Fte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(Ftr, ytr)
    pred = clf.predict(Fte)
    return float((pred == yte).mean())


def _margins(means, y):
    out = []
    for i, m in enumerate(means):
        others = [m[k] for k in range(4) if k != int(y[i])]
        out.append(float(m[int(y[i])] - max(others)))
    return out


def _score_cube(g, A, ok_flat, y, ytr, Atr, oktr, y_train):
    """A is (n*11, neurons) in trial-major order. Train arrays score the probes."""
    from eval.scoring import aggregate, fallback_class, score
    n = len(y)
    ok = ok_flat.reshape(n, M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    means = np.zeros((n, 4))
    keep = []
    for i in range(n):
        if np.any(ok[i]):
            means[i] = out_act[i, ok[i]].mean(0)
            keep.append(i)
    margins = _margins(means[keep], y[keep]) if keep else []
    sc["margin_mean"] = float(np.mean(margins)) if margins else float("nan")
    sc["margin_median"] = float(np.median(margins)) if margins else float("nan")
    sc["forward_rms"] = float(np.sqrt(np.mean(out_act[ok] ** 2))) if np.any(ok) else float("nan")
    sc["activity_modes"] = G.activity_mode_split(means[keep]) if keep else None
    ntr = len(y_train)
    ok_tr = oktr.reshape(ntr, M.N_SUB)

    def pooled(block, ok_):
        d = block.shape[-1]
        acc = np.zeros((len(ok_), d))
        idx = []
        for i in range(len(ok_)):
            if np.any(ok_[i]):
                acc[i] = block[i, ok_[i]].mean(0)
                idx.append(i)
        return acc, np.asarray(idx, int)

    small_te, te_i = pooled(A[:, g["small"].ravel()].reshape(n, M.N_SUB, -1), ok)
    big_te, _ = pooled(A[:, g["hidden"]].reshape(n, M.N_SUB, -1), ok)
    out_te = means
    small_tr, tr_i = pooled(Atr[:, g["small"].ravel()].reshape(ntr, M.N_SUB, -1), ok_tr)
    big_tr, _ = pooled(Atr[:, g["hidden"]].reshape(ntr, M.N_SUB, -1), ok_tr)
    out_tr, _ = pooled(Atr[:, g["out"]].reshape(ntr, M.N_SUB, 4), ok_tr)
    # probes use the trials that settled on both sides; require the same index set
    sc["lda_outlet"] = _lda(out_tr[tr_i], y_train[tr_i], out_te[te_i], y[te_i])
    sc["lda_small"] = _lda(small_tr[tr_i], y_train[tr_i], small_te[te_i], y[te_i])
    sc["lda_big"] = _lda(big_tr[tr_i], y_train[tr_i], big_te[te_i], y[te_i])
    return sc


def _roll(g, sources, tol, alpha):
    """sources (trials, 11, ns). alpha 0 is an independent sub-window at every step."""
    n = len(sources)
    big = g["carry_idx"]
    A = np.zeros((n * M.N_SUB, g["n"]))
    OK = np.zeros(n * M.N_SUB, bool)
    saved = g["alpha"]
    g["alpha"] = float(alpha)
    try:
        for start in range(0, n, 16):
            sl = sources[start:start + 16]
            B = len(sl)
            h = np.zeros((B, len(big)))
            for t in range(M.N_SUB):
                drive = np.zeros((B, g["n"]))
                drive[:, :g["ns"]] = sl[:, t]
                if g["alpha"] != 0.0:
                    drive[:, big] += g["alpha"] * h
                eq = g["lr"].brain.equilibrate(drive, budget=M.BUDGET, tolerance=tol, damping=3)
                act = np.asarray(eq.state.activation)
                rows = np.arange(start, start + B) * M.N_SUB + t
                A[rows] = act
                OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
                h = act[:, big]
    finally:
        g["alpha"] = saved
    return A, OK


def evaluate(g, data):
    y, ytr = data["yte"], data["ytr"]
    if g["alpha"] == 0.0:
        n = len(y)
        A, ok = M.settle(g, data["Xte"].reshape(n * M.N_SUB, -1))
        ntr = len(ytr)
        Atr, oktr = M.settle(g, data["Xtr"].reshape(ntr * M.N_SUB, -1))
        sc = _score_cube(g, A, ok, y, ytr, Atr, oktr, ytr)
        sc["acc_alpha0"] = None
        sc["lag1_gap"] = None
        return sc
    sc_full = None
    A, ok = _roll(g, data["Xte"], M.EVAL_TOL, g["alpha"])
    Atr, oktr = _roll(g, data["Xtr"], M.EVAL_TOL, g["alpha"])
    sc = _score_cube(g, A, ok, y, ytr, Atr, oktr, ytr)
    A0, ok0 = _roll(g, data["Xte"], M.EVAL_TOL, 0.0)
    Atr0, oktr0 = _roll(g, data["Xtr"], M.EVAL_TOL, 0.0)
    sc0 = _score_cube(g, A0, ok0, y, ytr, Atr0, oktr0, ytr)
    sc["acc_alpha0"] = sc0["acc"]
    sc["lag1_big"] = _lag1(A.reshape(len(y), M.N_SUB, g["n"]), ok.reshape(len(y), M.N_SUB), g["carry_idx"])
    sc["lag1_big_alpha0"] = _lag1(A0.reshape(len(y), M.N_SUB, g["n"]), ok0.reshape(len(y), M.N_SUB), g["carry_idx"])
    if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
        sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
    else:
        sc["lag1_gap"] = None
    del sc_full
    return sc


def _lag1(A, ok, idx):
    s = A[:, :, idx]
    trial_med = []
    for i in range(len(s)):
        if not np.all(ok[i]):
            continue
        rs = []
        for j in range(s.shape[-1]):
            a, b = s[i, :-1, j], s[i, 1:, j]
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                continue
            rs.append(float(np.corrcoef(a, b)[0, 1]))
        if rs:
            trial_med.append(float(np.median(rs)))
    if not trial_med:
        return None
    return float(np.median(trial_med))


def train_one(g, data, subject, seed, arch):
    from cadence.learning import LearningPhaseError
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(14000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // M.BATCH)
    refused = 0
    projections = 0
    refreshes = 0
    refresh_failures = 0
    step_times = []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["carry_idx"])))
    perm = None
    for u in range(U_TRAIN):
        t1 = time.time()
        if u % nb == 0:
            if g["alpha"] != 0.0:
                fresh = refresh_cache(g, X)
                refreshes += 1
                if fresh is None:
                    refresh_failures += 1
                else:
                    cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * M.BATCH:(u % nb + 1) * M.BATCH]
        try:
            h = _cache_previous(cache, sl) if g["alpha"] != 0.0 else np.zeros((len(sl), len(g["carry_idx"])))
            drive = _drive_rows(g, X[sl], h)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if M.project(g, cap=G.RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        step_times.append(time.time() - t1)
        if u + 1 == 20:
            med = float(np.median(step_times))
            if med > STEP_CRASH_S or refused > 10:
                return {"status": "crash", "reason": "step_or_refusal", "median_step_s": med,
                        "accepted": u + 1 - refused, "refused": refused, "wall_s": time.time() - t0,
                        "refreshes": refreshes, "refresh_failures": refresh_failures}
        if (u + 1) % 100 == 0 or u + 1 == U_TRAIN:
            print(f"[train {arch} A{subject:02d} s{seed}] u={u + 1} refused={refused} "
                  f"refresh_fail={refresh_failures} t={time.time() - t0:.0f}", flush=True)
    final = structural(g)
    trial = evaluate(g, data)
    return {
        "status": "done", "U": U_TRAIN, "refused": refused, "projections": projections,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(step_times)),
        "structural_end": final, **{k: trial[k] for k in trial if k != "pred"},
    }


def _load(subject):
    seal_or_stop()
    return M.load(subject, "val")


def _job_path(arch, subject, seed):
    return M.ROOT / "receipts" / "M21G" / f"{arch}_A{subject:02d}_s{seed}.json"


def run_job(arch, subject, seed):
    path = _job_path(arch, subject, seed)
    if path.exists():
        import json
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    print(f"job {arch} A{subject:02d} s{seed}", flush=True)
    data = _load(subject)
    g = G.build(arch, eta=ETA)
    init = structural(g)
    rec = train_one(g, data, subject, seed, arch)
    payload = {
        "arch": arch, "subject": subject, "seed": seed, "alpha": float(g["alpha"]),
        "structural_init": init, "e_seal": seal_or_stop(), **rec,
    }
    _receipt(path.name, payload)
    if rec.get("status") == "done":
        print(f"  acc {rec['acc']:.6f} margin {rec['margin_mean']:.6e} lda_out {rec['lda_outlet']:.6f} "
              f"cert {rec['structural_end']['certified']}", flush=True)
    return payload


def screen_pass(rows):
    acc = float(np.mean([r.get("acc", np.nan) for r in rows])) if rows else float("nan")
    margin = float(np.mean([r.get("margin_mean", np.nan) for r in rows])) if rows else float("nan")
    if len(rows) < 3 or any(r.get("status") != "done" for r in rows):
        return {"promote": False, "mean_acc": acc, "mean_margin": margin}
    if any(r["refused"] != 0 or r["settle_rate"] != 1.0 for r in rows):
        return {"promote": False, "mean_acc": acc, "mean_margin": margin}
    if any((not r["structural_init"]["certified"]) or (not r["structural_end"]["certified"]) for r in rows):
        return {"promote": False, "mean_acc": acc, "mean_margin": margin}
    promote = bool(acc >= PROMOTE_ACC or (margin > 0.0 and acc >= PROMOTE_ACC_SOFT))
    return {"promote": promote, "mean_acc": acc, "mean_margin": margin}


def paired(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    ties = int(len(d) - wins - losses)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(d.mean()),
            "wins": wins, "ties": ties, "losses": losses, "p": p}


def confirm_comparisons(by_arch):
    """by_arch[arch][seed] = list of 9 accuracies in subject order."""
    out = {}
    for arch, seeds in by_arch.items():
        out[arch] = {}
        for seed, acc in seeds.items():
            out[arch][str(seed)] = {
                "vs_C": paired(acc, C_ACC[seed]),
                "vs_M20D": paired(acc, M20D_ACC[seed]),
                "vs_M22E": paired(acc, M22E_ACC[seed]),
            }
            if seed == 0:
                out[arch][str(seed)]["vs_M20G"] = paired(acc, M20G_ACC[0])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=("screen", "confirm", "all"))
    a = ap.parse_args(argv)
    seal_or_stop()
    screen = {}
    if a.phase in ("screen", "all"):
        promoted = []
        summary = []
        for arch in G.ARCHES:
            rows = [run_job(arch, s, 0) for s in SCREEN]
            screen[arch] = rows
            gate = screen_pass(rows)
            summary.append({"arch": arch, **gate})
            print(f"screen {arch} acc {gate['mean_acc']} margin {gate['mean_margin']} promote {gate['promote']}", flush=True)
            if gate["promote"]:
                promoted.append(arch)
        _receipt("screen_summary.json", {"rows": summary, "promoted": promoted, "e_seal": seal_or_stop()})
    else:
        import json
        summary = json.loads((M.ROOT / "receipts" / "M21G" / "screen_summary.json").read_text())
        promoted = summary["promoted"]
    if a.phase in ("confirm", "all") and promoted:
        collected = {arch: {} for arch in promoted}
        for arch in promoted:
            for seed in (0, 1, 2):
                acc = []
                for subject in range(1, 10):
                    rec = run_job(arch, subject, seed)
                    acc.append(rec.get("acc"))
                collected[arch][seed] = acc
        comps = confirm_comparisons(collected)
        _receipt("confirm_summary.json", {"promoted": promoted, "accuracies": collected, "paired": comps,
                                          "e_seal": seal_or_stop()})
        print("confirm", comps, flush=True)
    elif a.phase in ("confirm", "all"):
        _receipt("confirm_summary.json", {"promoted": [], "note": "no arm passed the screen", "e_seal": seal_or_stop()})


if __name__ == "__main__":
    main()
