"""M19: retrain C and rms_mom with saved weights, then compare readouts on the same pools.

T session only. The promotion rules are in reports/M19_prereg.md.
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from . import m14 as M
from . import m15_common as C
from .m18_fix import baseline_step, rms_step

TRAIN_MODES = ("C", "rms_mom", "nolake", "c_skip", "rms_nolake")
ARMS = {"C": "C", "rms_mom": "C", "nolake": "C_nolake", "c_skip": "C_skip", "rms_nolake": "C_nolake"}


def build_mode(mode, subject, seed):
    g = M.build(ARMS[mode], 14500 + 100 * subject + seed, eta=0.3)
    if mode in ("rms_mom", "rms_nolake"):
        g["velocity"] = np.zeros(g["lr"].brain.connectome.synapses)
    return g


def _step(mode, g, X, y):
    if mode in ("rms_mom", "rms_nolake"):
        rms_step(g, X, y)
    else:
        baseline_step(g, X, y)


def _windows(data, split):
    X = np.asarray(data[f"X{split}"])
    return X.reshape(-1, X.shape[-1]), np.repeat(np.asarray(data[f"y{split}"]), X.shape[1])


def _trial_mean(act, ok):
    w = ok.astype(float)[..., None]
    return (act * w).sum(1) / np.maximum(w.sum(1), 1.0)


def settle_split(g, X):
    """X (n, 11, d) -> outlet scores (n, 4), pool features (n, n_pool), subwindow ok (n, 11)."""
    n = len(X)
    A, ok = M.settle(g, X.reshape(n * M.N_SUB, -1))
    ok = ok.reshape(n, M.N_SUB)
    outlets = _trial_mean(A[:, g["out"]].reshape(n, M.N_SUB, 4), ok)
    pools = _trial_mean(A[:, g["pools"]].reshape(n, M.N_SUB, len(g["pools"])), ok)
    return outlets, pools, ok


def decision_stats(y, pred, ok):
    from eval.scoring import score
    from sklearn.metrics import confusion_matrix
    y = np.asarray(y)
    pred = np.asarray(pred)
    out = score(y, pred, ok)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    recall = []
    for k in range(4):
        denom = float(cm[k].sum())
        recall.append(None if denom == 0 else float(cm[k, k] / denom))
    out["confusion"] = cm.tolist()
    out["recall"] = recall
    out["pred"] = pred.astype(int).tolist()
    return out


def margin_stats(scores, y):
    y = np.asarray(y)
    margins = []
    for i, yi in enumerate(y):
        rival = max(scores[i, j] for j in range(4) if j != int(yi))
        margins.append(float(scores[i, int(yi)] - rival))
    margins = np.asarray(margins)
    return {"margin_mean": float(margins.mean()),
            "margin_positive_frac": float((margins > 0).mean()),
            "outlet_mean": scores.mean(0).tolist(),
            "outlet_std": scores.std(0).tolist()}


def zscore_fit(train):
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def z_outlet_predict(train_scores, test_scores):
    mu, sd = zscore_fit(train_scores)
    return ((test_scores - mu) / sd).argmax(1)


def train_one(mode, subject, seed, U, log=print, stage="M19"):
    from cadence.learning import LearningPhaseError
    from eval.scoring import aggregate, fallback_class
    from ep_eeg.m14_probe import lda_scores
    data = C.load_t(subject)
    g = build_mode(mode, subject, seed)
    W0 = M.front_matrix(g)
    X, y = _windows(data, "tr")
    batch = 128 if mode in ("rms_mom", "rms_nolake") else M.BATCH
    rng = np.random.default_rng(14000 + seed + 100 * subject)
    nb = max(1, len(X) // batch)
    refused, slow = 0, []
    t0 = time.time()
    crashed = False
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * batch:(u % nb + 1) * batch]
        ts = time.time()
        try:
            _step(mode, g, X[sl], y[sl])
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 2.0 or refused > 10):
            crashed = True
            log(f"crash-stop u=20 median={np.median(slow):.2f}s refused={refused}")
            break
        if (u + 1) % min(250, U) == 0 or u + 1 == U:
            outlets, _, ok = settle_split(g, data["Xte"])
            pred, _ = aggregate(outlets.reshape(len(outlets), 1, 4), np.ones((len(outlets), 1), bool),
                                fallback_class(data["ytr"]))
            # aggregate expects subwindows; outlets are already trial means, so score them directly
            acc = float((outlets.argmax(1) == np.asarray(data["yte"])).mean())
            log(f"u={u + 1} acc={acc:.3f} refused={refused} t={time.time() - t0:.0f}")
            _ = pred, ok
    ran = len(slow)
    outlets_te, pools_te, ok_te = settle_split(g, data["Xte"])
    outlets_tr, pools_tr, ok_tr = settle_split(g, data["Xtr"])
    yte, ytr = np.asarray(data["yte"]), np.asarray(data["ytr"])
    from eval.scoring import fallback_class as fb
    # trial decision from qualified subwindows, not from the already-averaged scores
    n = len(data["Xte"])
    A, ok = M.settle(g, data["Xte"].reshape(n * M.N_SUB, -1))
    act = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    ok = ok.reshape(n, M.N_SUB)
    pred, _rej = aggregate(act, ok, fb(ytr))
    stats = decision_stats(yte, pred, ok)
    probe = lda_scores(pools_tr, ytr, pools_te, yte)
    wpath = C.OUT.parent / stage / "weights" / f"{mode}_A{subject:02d}_s{seed}_U{U}.npz"
    M.save_weights(g, wpath)
    np.savez_compressed(wpath, eff=np.load(wpath)["eff"], bias=np.load(wpath)["bias"],
                        front=M.front_matrix(g))
    rec = {"stage": stage, "block": "train", "mode": mode, "subject": subject, "seed": seed, "U": U,
           "split": "val", "updates": ran, "refused": refused, "crashed": crashed or ran < U,
           "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
           "weights": str(wpath.relative_to(C.ROOT)), "front_rel": M.front_stats(g, W0)["rel_change"],
           "certified_end": bool(M.certificate(g).get("certified")),
           "test": {k: v for k, v in stats.items() if k != "pred"}, "pred": stats["pred"],
           "margin": margin_stats(outlets_te, yte),
           "pool_lda": probe}
    _ = outlets_tr, ok_tr, ok_te
    return rec


def _load_net(mode, subject, seed, U):
    g = build_mode(mode, subject, seed)
    path = C.OUT.parent / "M19" / "weights" / f"{mode}_A{subject:02d}_s{seed}_U{U}.npz"
    z = np.load(path)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=z["eff"], bias=z["bias"])
    return g, path


def isolate_one(mode, subject, seed, U):
    """LDA, logistic, EP head and z-scored outlet argmax on one saved network's pools."""
    from sklearn.linear_model import LogisticRegression
    from ep_eeg.m14_probe import lda_scores
    data = C.load_t(subject)
    g, path = _load_net(mode, subject, seed, U)
    outlets_te, pools_te, ok_te = settle_split(g, data["Xte"])
    outlets_tr, pools_tr, _ok_tr = settle_split(g, data["Xtr"])
    yte, ytr = np.asarray(data["yte"]), np.asarray(data["ytr"])
    mu, sd = zscore_fit(pools_tr)
    Ztr, Zte = (pools_tr - mu) / sd, (pools_te - mu) / sd
    lda = lda_scores(pools_tr, ytr, pools_te, yte)
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=800)
    clf.fit(Ztr, ytr)
    logistic = decision_stats(yte, clf.predict(Zte), ok_te)
    h = C.build_head(Ztr.shape[1], seed=21000 + subject)
    info = C.train_head(h, Ztr, ytr, U=800, seed=0)
    head_act, head_ok = C.head_activity(h, Zte)
    head = decision_stats(yte, head_act.argmax(1), np.asarray(head_ok).reshape(-1, 1))
    head["train_acc"] = info["train_acc"]
    head["updates"] = info["updates"]
    head["head_settle_rate"] = float(np.mean(head_ok))
    zpred = z_outlet_predict(outlets_tr, outlets_te)
    zed = decision_stats(yte, zpred, ok_te)
    own = decision_stats(yte, outlets_te.argmax(1), ok_te)
    return {"stage": "M19", "block": "isolate", "mode": mode, "subject": subject, "seed": seed, "U": U,
            "split": "val", "weights": str(path.relative_to(C.ROOT)),
            "pool_lda": lda, "logistic": {k: v for k, v in logistic.items() if k != "pred"},
            "ep_head": {k: v for k, v in head.items() if k != "pred"},
            "z_outlet": {k: v for k, v in zed.items() if k != "pred"},
            "outlet_argmax": {k: v for k, v in own.items() if k != "pred"},
            "margin": margin_stats(outlets_te, yte)}


def train_pooled(U=1500, seed=0, log=print):
    """One rms_nolake on the union of nine T training runs. Each T validation set is scored alone."""
    from cadence.learning import LearningPhaseError
    from ep_eeg.m14_probe import lda_scores
    subjects = list(range(1, 10))
    datas = {s: C.load_t(s) for s in subjects}
    xs, ys = [], []
    for s in subjects:
        X, y = _windows(datas[s], "tr")
        xs.append(X)
        ys.append(y)
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    g = build_mode("rms_nolake", 0, seed)
    # build_mode uses 14500 + 100*subject; subject 0 keeps the preregistered init seed 14500
    W0 = M.front_matrix(g)
    batch = 128
    rng = np.random.default_rng(14000 + seed)
    nb = max(1, len(X) // batch)
    refused, slow = 0, []
    t0 = time.time()
    crashed = False
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * batch:(u % nb + 1) * batch]
        ts = time.time()
        try:
            _step("rms_nolake", g, X[sl], y[sl])
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 2.0 or refused > 10):
            crashed = True
            log(f"crash-stop u=20 median={np.median(slow):.2f}s refused={refused}")
            break
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    per = []
    for s in subjects:
        outlets, pools_te, ok = settle_split(g, datas[s]["Xte"])
        _, pools_tr, _ = settle_split(g, datas[s]["Xtr"])
        yte, ytr = np.asarray(datas[s]["yte"]), np.asarray(datas[s]["ytr"])
        stats = decision_stats(yte, outlets.argmax(1), ok)
        probe = lda_scores(pools_tr, ytr, pools_te, yte)
        per.append({"subject": s, "acc": stats["acc"], "kappa": stats["kappa"],
                    "settle_rate": stats["settle_rate"], "rejected_trials": stats["rejected_trials"],
                    "pool_lda": probe["acc_val"], "margin": margin_stats(outlets, yte)})
        log(f"val A{s:02d} acc {stats['acc']:.3f}")
    wpath = C.OUT.parent / "M20" / "weights" / f"pooled_rms_nolake_s{seed}_U{U}.npz"
    M.save_weights(g, wpath)
    z = np.load(wpath)
    np.savez_compressed(wpath, eff=z["eff"], bias=z["bias"], front=M.front_matrix(g))
    return {"stage": "M20", "block": "pooled", "mode": "pooled_rms_nolake", "seed": seed, "U": U,
            "split": "val", "protocol": "cross_subject_train_pool",
            "train_subjects": subjects, "train_windows": int(len(X)),
            "updates": len(slow), "refused": refused, "crashed": crashed or len(slow) < U,
            "wall_s": time.time() - t0, "front_rel": M.front_stats(g, W0)["rel_change"],
            "certified_end": bool(M.certificate(g).get("certified")),
            "weights": str(wpath.relative_to(C.ROOT)),
            "per_subject": per,
            "acc_mean": float(np.mean([row["acc"] for row in per])),
            "kappa_mean": float(np.mean([row["kappa"] for row in per]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=TRAIN_MODES)
    ap.add_argument("--isolate", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["C", "rms_mom"])
    ap.add_argument("--subjects", nargs="+", type=int, default=[1, 3, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--stage", default="M19")
    ap.add_argument("--pooled", action="store_true")
    a = ap.parse_args(argv)
    C.seal_or_stop()
    if a.pooled:
        path = C.OUT.parent / "M20" / "train" / f"pooled_rms_nolake_s0_U{a.U}.json"
        if path.exists():
            print("exists", path.name, flush=True)
            return
        rec = train_pooled(a.U, a.seed, log=lambda m: print(f"[pooled] {m}", flush=True))
        C.write_json(path, rec)
        print(f"pooled acc_mean {rec['acc_mean']:.3f}", flush=True)
        return
    if a.train:
        out = C.OUT.parent / a.stage / "train"
        for subject in a.subjects:
            path = out / f"{a.train}_U{a.U}_A{subject:02d}_s{a.seed}.json"
            if path.exists():
                print("exists", path.name, flush=True)
                continue
            rec = train_one(a.train, subject, a.seed, a.U, stage=a.stage,
                            log=lambda m, s=subject: print(f"[{a.train} A{s:02d}] {m}", flush=True))
            C.write_json(path, rec)
            print(f"{a.train} A{subject:02d} acc {rec['test']['acc']:.3f} pool {rec['pool_lda']['acc_val']:.3f}",
                  flush=True)
        return
    if a.isolate:
        out = C.OUT.parent / "M19" / "isolate"
        for mode in a.modes:
            for subject in a.subjects:
                path = out / f"{mode}_U{a.U}_A{subject:02d}_s{a.seed}.json"
                if path.exists():
                    print("exists", path.name, flush=True)
                    continue
                rec = isolate_one(mode, subject, a.seed, a.U)
                C.write_json(path, rec)
                print(f"isolate {mode} A{subject:02d} lda {rec['pool_lda']['acc_val']:.3f} "
                      f"head {rec['ep_head']['acc']:.3f} z {rec['z_outlet']['acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
