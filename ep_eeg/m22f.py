"""M22F screen and confirmation. T session only.

Preregistration: reports/M22F_prereg.md. This file does not load an E session.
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

from ep_eeg import m21f_core as G
from ep_eeg import m22f_core as H
from ep_eeg.m20f import e_seal, load_windows
from ep_eeg.m21f import _rows, evaluate as _evaluate21

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M22F"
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


def _annotate(ev):
    ev["readout_mean"] = float(ev["trial_out"].mean())
    ev["readout_cell_mean"] = np.asarray(ev["trial_out"].mean(0), float)
    return ev


def evaluate(net, X, y, ytr):
    return _annotate(_evaluate21(net, X, y, ytr))


def _diag(data, subject):
    X, y = _rows(data["Xtr"], data["ytr"])
    rng = np.random.default_rng(17017 + subject)
    take = rng.choice(len(X), size=32, replace=False)
    return X[take], y[take]


def _drop(ev):
    return {k: v for k, v in ev.items() if not str(k).startswith("trial_")}


def train_subject(arm, subject, seed, U, data):
    rng = np.random.default_rng(32000 + 100 * subject + seed)
    net = H.build(rng, arm)
    X, y = _rows(data["Xtr"], data["ytr"])
    nb = len(X) // BATCH
    order = np.random.default_rng(35000 + 100 * subject + seed)
    accepted = refused = 0
    curve = []
    t0 = time.time()
    init_nudge = G.nudge_report(net, *_diag(data, subject))
    for u in range(U):
        if u % nb == 0:
            perm = order.permutation(len(X))
        idx = perm[(u % nb) * BATCH:(u % nb + 1) * BATCH]
        info = H.ep_step(net, X[idx], y[idx])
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
                   "readout_std": ev["layers"]["readout"], "readout_mean": ev["readout_mean"],
                   "margin": ev["margin"], "t": time.time() - t0, "refused": refused}
            curve.append(row)
            print(f"[{arm} A{subject:02d} s{seed}] u={u + 1} acc={row['acc']:.3f} "
                  f"settle={row['settle_rate']:.3f} mean={row['readout_mean']:.4g} "
                  f"margin={row['margin']:.4g} refused={refused}", flush=True)
    end_nudge = G.nudge_report(net, *_diag(data, subject))
    ev = evaluate(net, data["Xte"], data["yte"], data["ytr"])
    curve.append({"u": U, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                  "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
                  "readout_std": ev["layers"]["readout"], "readout_mean": ev["readout_mean"],
                  "margin": ev["margin"], "t": time.time() - t0, "refused": refused})
    print(f"[{arm} A{subject:02d} s{seed}] u={U} acc={ev['score']['acc']:.3f} "
          f"k={ev['score']['kappa']:.3f} settle={ev['score']['settle_rate']:.3f} "
          f"mean={ev['readout_mean']:.4g} margin={ev['margin']:.4g} refused={refused}", flush=True)
    front = float(np.linalg.norm(net.W_front - net.W_front0) / (np.linalg.norm(net.W_front0) + 1e-12))
    return net, {"accepted": accepted, "refused": refused, "curve": curve, "crashed": False,
                 "wall_s": time.time() - t0, "init_nudge": init_nudge, "end_nudge": end_nudge,
                 "eval": ev, "front_rel": front, "b_shared": float(getattr(net, "b_shared", 0.0)),
                 "b_r": np.asarray(net.b_r, float),
                 "ema_r": None if net.ema_r is None else np.asarray(net.ema_r, float),
                 "free_mass_max": float(max(float(np.max(m)) for m in G.incoming_mass(net)[:5]))}


def _save(net, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, W_front=net.W_front, W_si=net.W_si, W_sr=net.W_sr, W_ss=net.W_ss, W_big=net.W_big,
        A_small=net.A_small, A_big=net.A_big, b_s=net.b_s, b_i=net.b_i, b_r=net.b_r,
        b_is=net.b_is, b_ib=net.b_ib, b_shared=float(getattr(net, "b_shared", 0.0)),
        ema_r=np.zeros(1) if net.ema_r is None else net.ema_r)


def run_job(arm, subject, seed, U, split="val", folder="screen"):
    if split != "val":
        raise PermissionError("M22F stays on the T session")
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
        from ep_eeg.m21f import lda_probe
        tr_ev = _annotate(_evaluate_train(net, data))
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
            "readout_mean": ev["readout_mean"],
            "readout_cell_mean": ev["readout_cell_mean"],
            "nudge_ratio": nudge.get("nudge_ratio") if nudge.get("ok") else None,
            "nudge_kept": nudge.get("kept"),
        }
    rec = {
        "stage": "M22F", "split": "val", "arm": arm, "subject": subject, "seed": seed, "U": U,
        "init_seed": 32000 + 100 * subject + seed,
        "crashed": tr["crashed"], "train": {k: v for k, v in tr.items() if k != "eval"},
        "test": None if ev is None else _drop(ev), "lda": lda, "gate": gate,
        "data_sha256_Xtr": hashlib.sha256(np.ascontiguousarray(data["Xtr"]).tobytes()).hexdigest(),
        "e_seal": data["seal"], "commit": _git("rev-parse", "HEAD"),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write(OUT / folder / f"{tag}.json", rec)
    print(f"[{arm} A{subject:02d} s{seed}] DONE wall={rec['wall_s']:.0f}s", flush=True)
    return rec


def _evaluate_train(net, data):
    return evaluate(net, data["Xtr"], data["ytr"], data["ytr"])


def decide(U=500, seed=0, folder="screen"):
    grouped = {arm: {} for arm in H.ARMS}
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
        decisions[arm] = H.promote(ordered)
        decisions[arm]["per_subject"] = ordered
    winners = [a for a, d in decisions.items() if d.get("promote")]
    payload = {"U": U, "seed": seed, "subjects": list(SCREEN), "decisions": decisions, "winners": winners}
    _write(OUT / "screen_decision.json", payload)
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", required=True, choices=H.ARMS)
    run.add_argument("--subject", type=int, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--U", type=int, default=500)
    run.add_argument("--folder", default="screen")
    dec = sub.add_parser("decide")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_job(args.arm, args.subject, args.seed, args.U, folder=args.folder)
    else:
        print(json.dumps(decide(), default=_json, indent=2))


if __name__ == "__main__":
    main()
