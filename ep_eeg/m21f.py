"""M21F screen and confirmation. T session only.

Preregistration: reports/M21F_prereg.md. This file does not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from ep_eeg import m21f_core as F
from ep_eeg.m20f import e_seal, load_windows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M21F"
BATCH = 64
EVAL_EVERY = 250
SCREEN = (1, 3, 8)


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=_json))
    tmp.replace(path)


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _rows(X, y):
    n = len(y)
    return X.reshape(n * F.N_SUB, F.P, F.NL), np.repeat(y, F.N_SUB)


def _settle_windows(net, windows, tol, budget, chunk=128):
    parts = []
    for i in range(0, len(windows), chunk):
        w = windows[i:i + chunk]
        if net.kind == "channel":
            drive, _ = F.channel_drive(net, w)
        else:
            drive = F.bridge_drive(net, F.square_pool(w))
        y = np.zeros(len(w), np.int64)
        st = F.settle(net, drive, y, 0.0, tol=tol, budget=budget)
        parts.append(st)
    keys = ("s_s", "s_i", "s_r", "ok")
    return {k: np.concatenate([p[k] for p in parts], 0) for k in keys}


def _trial_mean(act, ok):
    w = np.asarray(ok, float)[..., None]
    return (act * w).sum(1) / np.maximum(w.sum(1), 1.0)


def evaluate(net, X, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    n = len(y)
    flat, _ = _rows(X, y)
    st = _settle_windows(net, flat, F.EVAL_TOL, F.EVAL_BUDGET)
    act = st["s_r"].reshape(n, F.N_SUB, net.n_read)
    small = st["s_s"].reshape(n, F.N_SUB, net.ns)
    integ = st["s_i"].reshape(n, F.N_SUB, net.n_int)
    big = np.concatenate([act, integ], axis=-1)
    ok = st["ok"].reshape(n, F.N_SUB)
    pred, _rej = aggregate(act, ok, fallback_class(ytr))
    scored = score(y, pred, ok)
    margin, margin_med = F.outlet_margin(act, ok, y)
    layers = {
        "small_e": F.layer_std_median(small),
        "integrator": F.layer_std_median(integ),
        "readout": F.layer_std_median(act),
        "big_e": F.layer_std_median(big),
    }
    return {
        "score": scored, "pred": np.asarray(pred, int), "margin": margin, "margin_median": margin_med,
        "layers": layers, "confusion": confusion_matrix(y, pred, labels=list(range(net.n_read))).tolist(),
        "trial_small": _trial_mean(small, ok), "trial_big": _trial_mean(big, ok),
        "trial_out": _trial_mean(act, ok),
    }


def lda_probe(Ftr, ytr, Fte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(Ftr, ytr)
    pred = clf.predict(Fte)
    return {"acc_val": float(accuracy_score(yte, pred)), "kappa_val": float(cohen_kappa_score(yte, pred)),
            "n_features": int(Ftr.shape[1])}


def _diag(data, subject):
    X, y = _rows(data["Xtr"], data["ytr"])
    rng = np.random.default_rng(17017 + subject)
    take = rng.choice(len(X), size=32, replace=False)
    return X[take], y[take]


def _drop_trials(ev):
    return {k: v for k, v in ev.items() if not k.startswith("trial_")}


def train_subject(arm, subject, seed, U, data):
    rng = np.random.default_rng(31000 + 100 * subject + seed)
    net = F.build(rng, arm)
    X, y = _rows(data["Xtr"], data["ytr"])
    cond = None
    feats = None
    if net.kind == "bridge":
        feats = F.square_pool(X)
        cond = F.condition_sensory(net, feats)
    nb = len(X) // BATCH
    order = np.random.default_rng(34000 + 100 * subject + seed)
    accepted = refused = 0
    curve = []
    t0 = time.time()
    init_nudge = F.nudge_report(net, *_diag(data, subject))
    perm = None
    for u in range(U):
        if u % nb == 0:
            perm = order.permutation(len(X))
        bi = u % nb
        idx = perm[bi * BATCH:(bi + 1) * BATCH]
        batch = X[idx] if net.kind == "channel" else feats[idx]
        info = F.ep_step(net, batch, y[idx])
        if info["accepted"]:
            accepted += 1
        else:
            refused += 1
        if u + 1 == 30 and accepted < 15:
            return net, {"accepted": accepted, "refused": refused, "curve": curve, "crashed": True,
                         "wall_s": time.time() - t0, "init_nudge": init_nudge, "sense": cond}
        if (u + 1) % EVAL_EVERY == 0 and u + 1 != U:
            ev = evaluate(net, data["Xte"], data["yte"], data["ytr"])
            row = {"u": u + 1, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                   "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
                   "readout_std": ev["layers"]["readout"], "t": time.time() - t0, "refused": refused}
            curve.append(row)
            print(f"[{arm} A{subject:02d} s{seed}] u={u + 1} acc={row['acc']:.3f} "
                  f"settle={row['settle_rate']:.3f} std={row['readout_std']:.3g} refused={refused}", flush=True)
    end_nudge = F.nudge_report(net, *_diag(data, subject))
    ev = evaluate(net, data["Xte"], data["yte"], data["ytr"])
    curve.append({"u": U, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                  "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
                  "readout_std": ev["layers"]["readout"], "t": time.time() - t0, "refused": refused})
    print(f"[{arm} A{subject:02d} s{seed}] u={U} acc={ev['score']['acc']:.3f} "
          f"k={ev['score']['kappa']:.3f} settle={ev['score']['settle_rate']:.3f} "
          f"margin={ev['margin']:.4g} refused={refused}", flush=True)
    front = None
    if net.W_front is not None and net.W_front0 is not None:
        front = float(np.linalg.norm(net.W_front - net.W_front0) / (np.linalg.norm(net.W_front0) + 1e-12))
    return net, {"accepted": accepted, "refused": refused, "curve": curve, "crashed": False,
                 "wall_s": time.time() - t0, "init_nudge": init_nudge, "end_nudge": end_nudge,
                 "eval": ev, "sense": cond, "front_rel": front,
                 "free_mass_max": float(max(float(np.max(m)) for m in F.incoming_mass(net)[:5]))}


def _save(net, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, kind=net.kind, gamma=net.gamma,
        W_front=np.zeros(1) if net.W_front is None else net.W_front,
        P=np.zeros(1) if net.P is None else net.P,
        W_si=net.W_si, W_sr=net.W_sr, W_ss=net.W_ss, W_big=net.W_big,
        A_small=net.A_small, A_big=net.A_big, b_s=net.b_s, b_i=net.b_i, b_r=net.b_r,
        b_is=net.b_is, b_ib=net.b_ib)


def run_job(arm, subject, seed, U, split="val", folder="screen"):
    if split != "val":
        raise PermissionError("M21F stays on the T session")
    if e_seal()["matches"]:
        raise RuntimeError("E files present")
    t0 = time.time()
    data = load_windows(subject)
    net, tr = train_subject(arm, subject, seed, U, data)
    tag = f"{arm}_A{subject:02d}_s{seed}_U{U}"
    _save(net, OUT / "weights" / f"{tag}.npz")
    ev = tr.get("eval")
    lda = gate = None
    if ev is not None:
        tr_ev = evaluate(net, data["Xtr"], data["ytr"], data["ytr"])
        lda = {
            "small_e": lda_probe(tr_ev["trial_small"], data["ytr"], ev["trial_small"], data["yte"]),
            "big_e": lda_probe(tr_ev["trial_big"], data["ytr"], ev["trial_big"], data["yte"]),
            "readout": lda_probe(tr_ev["trial_out"], data["ytr"], ev["trial_out"], data["yte"]),
        }
        nudge = tr["end_nudge"]
        gate = {
            "subject": subject, "arm": arm, "seed": seed,
            "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
            "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
            "margin": ev["margin"], "layers": ev["layers"],
            "nudge_ratio": nudge.get("nudge_ratio", None) if nudge.get("ok") else None,
            "nudge_kept": nudge.get("kept"),
        }
    rec = {
        "stage": "M21F", "split": "val", "arm": arm, "subject": subject, "seed": seed, "U": U,
        "init_seed": 31000 + 100 * subject + seed, "flags": F.ARMS[arm],
        "crashed": tr["crashed"], "sense": tr.get("sense"),
        "train": {k: v for k, v in tr.items() if k != "eval"},
        "test": None if ev is None else _drop_trials(ev), "lda": lda, "gate": gate,
        "data_sha256_Xtr": hashlib.sha256(np.ascontiguousarray(data["Xtr"]).tobytes()).hexdigest(),
        "e_seal": data["seal"], "commit": _git("rev-parse", "HEAD"),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = OUT / folder / f"{tag}.json"
    _write(out, rec)
    print(f"[{arm} A{subject:02d} s{seed}] DONE wall={rec['wall_s']:.0f}s -> {out}", flush=True)
    return rec


def decide(U=500, seed=0, folder="screen"):
    grouped = {arm: {} for arm in F.ARMS}
    directory = OUT / folder
    if directory.exists():
        for path in sorted(directory.glob(f"*_s{seed}_U{U}.json")):
            rec = json.loads(path.read_text())
            if rec.get("crashed") or not rec.get("gate"):
                continue
            if rec["subject"] in SCREEN and rec["arm"] in grouped:
                grouped[rec["arm"]][rec["subject"]] = rec["gate"]
    decisions = {}
    for arm, by_sub in grouped.items():
        if set(by_sub) != set(SCREEN):
            decisions[arm] = {"promote": False, "reason": "incomplete", "have": sorted(by_sub)}
            continue
        ordered = [by_sub[s] for s in SCREEN]
        decisions[arm] = F.promote(ordered)
        decisions[arm]["per_subject"] = ordered
    winners = [arm for arm, d in decisions.items() if d.get("promote")]
    payload = {"U": U, "seed": seed, "subjects": list(SCREEN), "decisions": decisions, "winners": winners}
    _write(OUT / "screen_decision.json", payload)
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", required=True, choices=tuple(F.ARMS))
    run.add_argument("--subject", type=int, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--U", type=int, default=500)
    run.add_argument("--folder", default="screen")
    dec = sub.add_parser("decide")
    dec.add_argument("--U", type=int, default=500)
    dec.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_job(args.arm, args.subject, args.seed, args.U, folder=args.folder)
    else:
        print(json.dumps(decide(args.U, args.seed), default=_json, indent=2))


if __name__ == "__main__":
    main()
