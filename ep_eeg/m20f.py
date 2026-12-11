"""M20F screen and confirmation. T session only: runs 0-3 train, runs 4-5 validate.

The preregistration is reports/M20F_prereg.md. This file does not load an E session.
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

from ep_eeg import m20f_core as C

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M20F"
BATCH = 64
EVAL_EVERY = 250
SCREEN_SUBJECTS = (1, 3, 8)
DIAG_BATCH = 32


def e_seal():
    import re
    pat = re.compile(r"A0\dE", re.I)
    roots = [Path(os.environ.get("MNE_DATA", "/workspace/mne_data")), ROOT / "cache", ROOT / "data"]
    hits = [str(p) for r in roots if r.exists() for p in r.rglob("*") if p.is_file() and pat.search(p.name)]
    return {"method": "filename", "roots": [str(r) for r in roots], "matches": hits}


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=_json))
    tmp.replace(path)
    return path


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def load_windows(subject):
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during a research run: {seal['matches'][:3]}")
    from ep_eeg.data import load_subject
    data = load_subject(subject)
    return {
        "Xtr": C.windows(data["train"]["seg"]),
        "ytr": np.asarray(data["train"]["y"], np.int64),
        "Xte": C.windows(data["val"]["seg"]),
        "yte": np.asarray(data["val"]["y"], np.int64),
        "seal": seal,
    }


def _rows(X, y):
    n = len(y)
    return X.reshape(n * C.N_SUB, C.P, C.NL), np.repeat(y, C.N_SUB)


def _concat_states(parts):
    keys = ("s_s", "s_b", "s_o", "ok")
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    return out


def settle_rows(net, X, tol, budget, chunk=128):
    parts = []
    y_dummy = np.zeros(chunk, np.int64)
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk]
        drive, _ = C.drive_from_front(net, xb)
        st = C.settle(net, drive, y_dummy[:len(xb)], 0.0, tol=tol, budget=budget)
        parts.append({"s_s": st["s_s"], "s_b": st["s_b"], "s_o": st["s_o"], "ok": st["ok"]})
    return _concat_states(parts)


def evaluate(net, X, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    n = len(y)
    flat, _ = _rows(X, y)
    st = settle_rows(net, flat, C.EVAL_TOL, C.EVAL_BUDGET)
    act = st["s_o"].reshape(n, C.N_SUB, net.n_read)
    ok = st["ok"].reshape(n, C.N_SUB)
    pred, rej = aggregate(act, ok, fallback_class(ytr))
    scored = score(y, pred, ok)
    margin, margin_med = C.outlet_margin(act, ok, y)
    small = st["s_s"].reshape(n, C.N_SUB, net.ns)
    big = st["s_b"].reshape(n, C.N_SUB, net.nb)
    layers = {
        "small_e": C.layer_std_median(small),
        "big_e": C.layer_std_median(big[:, :, net.n_read:]),
        "outlet": C.layer_std_median(act),
    }
    if net.nb == net.n_read:
        layers["big_e"] = C.layer_std_median(big)
    std_floor = float(min(layers.values()))
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=list(range(net.n_read))).tolist()
    return {
        "score": scored, "pred": np.asarray(pred, int), "y": np.asarray(y, int),
        "margin": margin, "margin_median": margin_med, "layers": layers, "std_floor": std_floor,
        "confusion": cm,
        "trial_small": _trial_mean(small, ok),
        "trial_big": _trial_mean(big, ok),
        "trial_out": _trial_mean(act, ok),
    }


def _trial_mean(act, ok):
    w = np.asarray(ok, float)[..., None]
    return (act * w).sum(1) / np.maximum(w.sum(1), 1.0)


def lda_probe(Ftr, ytr, Fte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    with np.errstate(divide="ignore", invalid="ignore"):
        clf.fit(Ftr, ytr)
    pred = clf.predict(Fte)
    return {"acc_val": float(accuracy_score(yte, pred)), "kappa_val": float(cohen_kappa_score(yte, pred)),
            "n_features": int(Ftr.shape[1])}


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _rel_change(net):
    W0 = net.W_front0
    return float(np.linalg.norm(net.W_front - W0) / (np.linalg.norm(W0) + 1e-12))


def _car_cosine(net):
    car = np.eye(net.ns) - np.ones((net.ns, net.ns)) / net.ns
    a, b = net.W_front, car
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def median_rel_step(net, x, y, eta):
    free, plus, minus, drive, g_u, ok = C.phases(net, x, y)
    if plus is None:
        return float("nan"), 0
    mask = free["ok"] & plus["ok"] & minus["ok"]
    if mask.mean() < 0.5:
        return float("nan"), int(mask.sum())
    g = C.contrast_grads(net, C._subset_state(plus, mask), C._subset_state(minus, mask), x[mask], g_u[mask])
    rels = []
    for name in ("W_front", "W_cross", "W_big", "A_small", "A_big"):
        step = np.abs(eta * g[name])
        base = np.abs(getattr(net, name))
        rels.append(step / (base + 1e-8))
    return float(np.median(np.concatenate([r.ravel() for r in rels]))), int(mask.sum())


def eta_for(subject_one_data, eta0=C.ETA):
    """One training-batch measurement on the scaffold at its initial weights. No validation."""
    path = OUT / "eta_scale.json"
    if path.is_file():
        return json.loads(path.read_text())
    net = C.build(np.random.default_rng(20000 + 100 * 1 + 0), **C.ARMS["scaffold"])
    X, y = _rows(subject_one_data["Xtr"], subject_one_data["ytr"])
    rng = np.random.default_rng(14000)
    take = rng.permutation(len(X))[:BATCH]
    rel, kept = median_rel_step(net, X[take], y[take], eta0)
    scale = C.eta_scale_factor(rel)
    payload = {"eta0": eta0, "median_rel": rel, "scale": scale, "eta": eta0 * scale,
               "eta_bias": C.ETA_BIAS * scale, "kept": kept, "arm": "scaffold", "subject": 1, "seed": 0}
    _write(path, payload)
    return payload


def _diag_batch(data, subject):
    X, y = _rows(data["Xtr"], data["ytr"])
    rng = np.random.default_rng(17017 + subject)
    take = rng.choice(len(X), size=DIAG_BATCH, replace=False)
    return X[take], y[take]


def train_subject(arm, subject, seed, U, data, eta_info):
    if arm not in C.ARMS:
        raise ValueError(arm)
    flags = C.ARMS[arm]
    rng = np.random.default_rng(20000 + 100 * subject + seed)
    net = C.build(rng, **flags)
    X, y = _rows(data["Xtr"], data["ytr"])
    nb = len(X) // BATCH
    order_rng = np.random.default_rng(14000 + seed)
    eta, eta_bias = float(eta_info["eta"]), float(eta_info["eta_bias"])
    refused = 0
    accepted = 0
    curve = []
    t0 = time.time()
    perm = None
    init_nudge = C.nudge_report(net, *_diag_batch(data, subject))
    for u in range(U):
        ep, bi = divmod(u, nb)
        if bi == 0:
            perm = order_rng.permutation(len(X))
        idx = perm[bi * BATCH:(bi + 1) * BATCH]
        info = C.ep_step(net, X[idx], y[idx], eta=eta, eta_bias=eta_bias)
        if info["accepted"]:
            accepted += 1
        else:
            refused += 1
        if u + 1 == 30 and accepted < 15:
            return net, {"accepted": accepted, "refused": refused, "curve": curve, "crashed": True,
                         "wall_s": time.time() - t0, "init_nudge": init_nudge}
        if (u + 1) % EVAL_EVERY == 0 and u + 1 != U:
            ev = evaluate(net, data["Xte"], data["yte"], data["ytr"])
            row = {"u": u + 1, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                   "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
                   "t": time.time() - t0, "refused": refused}
            curve.append(row)
            print(f"[{arm} A{subject:02d}] u={u + 1} acc={row['acc']:.3f} k={row['kappa']:.3f} "
                  f"settle={row['settle_rate']:.3f} refused={refused} t={row['t']:.0f}", flush=True)
    end_nudge = C.nudge_report(net, *_diag_batch(data, subject))
    ev = evaluate(net, data["Xte"], data["yte"], data["ytr"])
    return net, {"accepted": accepted, "refused": refused, "curve": curve, "crashed": False,
                 "wall_s": time.time() - t0, "init_nudge": init_nudge, "end_nudge": end_nudge, "eval": ev,
                 "front_rel": _rel_change(net), "front_cos_car": _car_cosine(net)}


def _drop_trials(ev):
    """Trial matrices stay out of the json; LDA is computed first."""
    return {k: v for k, v in ev.items() if not k.startswith("trial_")}


def run_job(arm, subject, seed, U, split="val"):
    if split != "val":
        raise PermissionError("M20F stays on the T session")
    t0 = time.time()
    data = load_windows(subject)
    # The scale is fixed from subject 1's training batch. Other subjects reuse the file.
    if subject == 1 and not (OUT / "eta_scale.json").is_file():
        eta_info = eta_for(data)
    elif not (OUT / "eta_scale.json").is_file():
        a01 = load_windows(1)
        eta_info = eta_for(a01)
    else:
        eta_info = json.loads((OUT / "eta_scale.json").read_text())
    net, tr = train_subject(arm, subject, seed, U, data, eta_info)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, W_front=net.W_front, W_cross=net.W_cross, W_big=net.W_big, A_small=net.A_small,
        A_big=net.A_big, b_s=net.b_s, b_b=net.b_b, b_is=net.b_is, b_ib=net.b_ib, n_read=net.n_read)
    ev = tr.get("eval")
    lda = None
    gate = None
    if ev is not None:
        # Fit on the training trials of this same net.
        tr_ev = evaluate(net, data["Xtr"], data["ytr"], data["ytr"])
        lda = {
            "small_e": lda_probe(tr_ev["trial_small"], data["ytr"], ev["trial_small"], data["yte"]),
            "big_e": lda_probe(tr_ev["trial_big"], data["ytr"], ev["trial_big"], data["yte"]),
            "outlet": lda_probe(tr_ev["trial_out"], data["ytr"], ev["trial_out"], data["yte"]),
        }
        nudge = tr["end_nudge"].get("nudge_ratio", 0.0) if tr["end_nudge"].get("ok") else 0.0
        gate = {"subject": subject, "arm": arm, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                "std_floor": ev["std_floor"], "nudge_ratio": nudge, "margin": ev["margin"],
                "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"]}
    blob = hashlib.sha256(np.ascontiguousarray(data["Xtr"]).tobytes()).hexdigest()
    rec = {
        "stage": "M20F", "split": "val", "arm": arm, "subject": subject, "seed": seed, "U": U,
        "eta": eta_info, "init_seed": 20000 + 100 * subject + seed, "flags": C.ARMS[arm],
        "crashed": tr["crashed"], "train": {k: v for k, v in tr.items() if k != "eval"},
        "test": None if ev is None else _drop_trials(ev), "lda": lda, "gate": gate,
        "data_sha256_Xtr": blob, "e_seal": data["seal"],
        "commit": _git("rev-parse", "HEAD"), "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # end_nudge and init_nudge are inside train and may hold nothing heavy
    out = OUT / "screen" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    _write(out, rec)
    print(f"[{arm} A{subject:02d}] DONE wall={rec['wall_s']:.0f}s -> {out}", flush=True)
    return rec


def screen_rows(U, seed, directory=None):
    directory = Path(directory or (OUT / "screen"))
    rows = []
    for path in sorted(directory.glob(f"*_s{seed}_U{U}.json")):
        rec = json.loads(path.read_text())
        if rec.get("crashed") or not rec.get("gate"):
            continue
        rows.append(rec)
    return rows


def decide(U=500, seed=0, directory=None):
    """Apply the preregistered three-subject gate. Does not train."""
    grouped = {arm: [] for arm in C.ARMS}
    for rec in screen_rows(U, seed, directory):
        if rec["subject"] in SCREEN_SUBJECTS and rec["arm"] in grouped:
            grouped[rec["arm"]].append(rec["gate"])
    decisions = {}
    for arm, gates in grouped.items():
        by_sub = {g["subject"]: g for g in gates}
        if set(by_sub) != set(SCREEN_SUBJECTS):
            decisions[arm] = {"promote": False, "reason": "incomplete", "have": sorted(by_sub)}
            continue
        ordered = [by_sub[s] for s in SCREEN_SUBJECTS]
        decisions[arm] = C.promote(ordered)
        decisions[arm]["per_subject"] = ordered
    winners = [arm for arm, d in decisions.items() if d.get("promote")]
    payload = {"U": U, "seed": seed, "subjects": list(SCREEN_SUBJECTS), "decisions": decisions, "winners": winners}
    _write(OUT / "screen_decision.json", payload)
    return payload


def append_ledger(rows):
    path = ROOT / "results.tsv"
    with path.open("a") as f:
        for r in rows:
            f.write("\t".join(str(r[k]) for k in
                              ("commit", "stage", "arm", "kappa_val", "acc_val", "settle_rate",
                               "seeds", "wall_s", "status", "description")) + "\n")


def ledger_from_decision(decision, commit):
    rows = []
    for arm, d in decision["decisions"].items():
        if "per_subject" not in d:
            continue
        status = "keep" if d["promote"] else "discard"
        for g in d["per_subject"]:
            rows.append({
                "commit": commit, "stage": "M20F", "arm": f"{arm}_A{g['subject']:02d}",
                "kappa_val": f"{g['kappa']:.6f}", "acc_val": f"{g['acc']:.6f}",
                "settle_rate": f"{g['settle_rate']:.4f}", "seeds": 1, "wall_s": 0,
                "status": status,
                "description": (f"screen seed 0 U=500 nudge={g['nudge_ratio']:.6g} "
                                f"std_floor={g['std_floor']:.6g} margin={g['margin']:.6g} "
                                f"promote={d['promote']}"),
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", required=True, choices=tuple(C.ARMS))
    run.add_argument("--subject", type=int, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--U", type=int, default=500)
    dec = sub.add_parser("decide")
    dec.add_argument("--U", type=int, default=500)
    dec.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_job(args.arm, args.subject, args.seed, args.U)
    else:
        payload = decide(args.U, args.seed)
        print(json.dumps({k: payload[k] if k != "decisions" else
                          {a: {"promote": d.get("promote"), "gates": d.get("gates"),
                               "acc_mean": d.get("acc_mean"), "nudge_median": d.get("nudge_median"),
                               "std_median": d.get("std_median"), "margin_median": d.get("margin_median")}
                           for a, d in payload["decisions"].items()}
                          for k in ("winners", "decisions")}, indent=2))


if __name__ == "__main__":
    main()
