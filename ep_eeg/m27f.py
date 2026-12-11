"""M27F screen and confirmation. T session only.

Preregistration: reports/M27F_prereg.md. This file does not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg import m27f_core as M
from ep_eeg.m20f import e_seal, load_windows
from ep_eeg.m21f import lda_probe
from ep_eeg.m24f import _diag_take, _drop, _git, _json, _nudge_hier, _rows, _write, evaluate_hier
from ep_eeg.m24f_core import condition_hier, settle_h, synaptic_hier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M27F"
BATCH = 64
EVAL_EVERY = 250
SCREEN = (1, 3, 8)
TRAIN_BUDGET = 800
EVAL_BUDGET = 1200


def _current(h, feat, y):
    free = settle_h(h, feat @ h.P.T, y, 0.0, tol=G.TRAIN_TOL, budget=TRAIN_BUDGET)
    info = synaptic_hier(h, free)
    info["settle_rate"] = float(np.mean(free["ok"]))
    info.update(M.constraint_residual(h))
    return info


def train_subject(arm, subject, seed, U, data):
    t0 = time.time()
    rng = np.random.default_rng(35000 + 100 * subject + seed)
    order = np.random.default_rng(37000 + 100 * subject + seed)
    net = M.build(rng, arm)
    X, y = _rows(data["Xtr"], data["ytr"])
    feat = G.square_pool(X)
    sense = condition_hier(net, feat)
    net.sense = sense
    nb = len(feat) // BATCH
    take = _diag_take(len(feat), subject)
    dx, dy = feat[take], y[take]
    init_nudge = _nudge_hier(net, dx, dy, budget=TRAIN_BUDGET)
    init_current = _current(net, dx, dy)
    accepted = refused = 0
    curve, bias_trace = [], []
    perm = None
    for u in range(U):
        if u % nb == 0:
            perm = order.permutation(nb * BATCH)
        idx = perm[(u % nb) * BATCH:(u % nb + 1) * BATCH]
        info = M.ep_step(net, feat[idx], y[idx], budget=TRAIN_BUDGET)
        if info["accepted"]:
            accepted += 1
        else:
            refused += 1
        bias_trace.append(float(np.mean(net.b_o)))
        if u + 1 == 30 and accepted < 15:
            return _pack(net, t0, accepted, refused, curve, bias_trace, True,
                         init_nudge, None, init_current, None, None, sense)
        if (u + 1) % EVAL_EVERY == 0 and u + 1 != U:
            ev = evaluate_hier(net, data["Xte"], data["yte"], data["ytr"], budget=EVAL_BUDGET)
            curve.append(_row(u + 1, ev, net, refused, t0))
            c = M.constraint_residual(net)
            print(f"[{arm} A{subject:02d}] u={u+1} acc={ev['score']['acc']:.3f} "
                  f"mean={ev['readout_mean']:.4g} margin={ev['margin']:.4g} "
                  f"outlet_mass={c['outlet_mass_max']:.4g} rec={c['recurrent_mass_max']:.4g} "
                  f"refused={refused}", flush=True)
    end_nudge = _nudge_hier(net, dx, dy, budget=TRAIN_BUDGET)
    end_current = _current(net, dx, dy)
    ev = evaluate_hier(net, data["Xte"], data["yte"], data["ytr"], budget=EVAL_BUDGET)
    curve.append(_row(U, ev, net, refused, t0))
    c = M.constraint_residual(net)
    print(f"[{arm} A{subject:02d}] u={U} acc={ev['score']['acc']:.3f} k={ev['score']['kappa']:.3f} "
          f"mean={ev['readout_mean']:.4g} margin={ev['margin']:.4g} "
          f"outlet_mass={c['outlet_mass_max']:.4g} rec={c['recurrent_mass_max']:.4g} refused={refused}",
          flush=True)
    return _pack(net, t0, accepted, refused, curve, bias_trace, False,
                 init_nudge, end_nudge, init_current, end_current, ev, sense)


def _pack(net, t0, accepted, refused, curve, bias_trace, crashed,
          init_nudge, end_nudge, init_current, end_current, ev, sense):
    return net, {
        "accepted": accepted, "refused": refused, "curve": curve, "bias_trace": bias_trace,
        "crashed": crashed, "wall_s": time.time() - t0, "init_nudge": init_nudge,
        "end_nudge": end_nudge, "init_current": init_current, "end_current": end_current,
        "eval": ev, "sense": sense, "budget": TRAIN_BUDGET,
        "b": np.asarray(net.b_o, float),
        "free_mass_max": M.mass_max(net),
        "constraint": M.constraint_residual(net),
    }


def _row(u, ev, net, refused, t0):
    c = M.constraint_residual(net)
    return {
        "u": u, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
        "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
        "readout_mean": ev["readout_mean"], "readout_std": ev["layers"]["readout"],
        "margin": ev["margin"], "bias_mean": float(np.mean(net.b_o)),
        "outlet_mass_max": c["outlet_mass_max"], "recurrent_mass_max": c["recurrent_mass_max"],
        "t": time.time() - t0, "refused": refused,
    }


def _save(net, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, P=net.P, bridge=net.bridge, W_ss=net.W_ss, W_bb=net.W_bb,
        W_read=net.W_read, A_s=net.A_s, A_b=net.A_b, b_o=net.b_o, b_s=net.b_s, b_b=net.b_b)


def run_job(arm, subject, seed, U, split="val", folder="screen"):
    if split != "val":
        raise PermissionError("M27F stays on the T session")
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
        tr_ev = evaluate_hier(net, data["Xtr"], data["ytr"], data["ytr"], budget=EVAL_BUDGET)
        lda = {
            "small_e": lda_probe(tr_ev["trial_small"], data["ytr"], ev["trial_small"], data["yte"]),
            "big_e": lda_probe(tr_ev["trial_big"], data["ytr"], ev["trial_big"], data["yte"]),
            "readout": lda_probe(tr_ev["trial_out"], data["ytr"], ev["trial_out"], data["yte"]),
        }
        nudge = tr.get("end_nudge") or {}
        cur = tr.get("end_current") or {}
        gate = {
            "subject": subject, "arm": arm, "seed": seed,
            "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
            "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
            "margin": ev["margin"], "layers": ev["layers"], "readout_mean": ev["readout_mean"],
            "readout_cell_mean": ev["readout_cell_mean"],
            "nudge_ratio": nudge.get("nudge_ratio") if nudge.get("ok") else None,
            "nudge_kept": nudge.get("kept"),
            "free_mass_max": tr["free_mass_max"],
            "bias_mean": float(np.mean(tr["b"])),
            "bias_abs_max": float(np.max(np.abs(tr["b"]))),
            "bias": [float(v) for v in tr["b"]],
            "synaptic_mean": cur.get("synaptic_mean"),
            "synaptic_per_cell": cur.get("synaptic_per_cell"),
            "constraint": tr.get("constraint"),
        }
    rec = {
        "stage": "M27F", "split": "val", "arm": arm, "subject": subject, "seed": seed, "U": U,
        "crashed": tr["crashed"], "train": {k: v for k, v in tr.items() if k != "eval"},
        "test": None if ev is None else _drop(ev), "lda": lda, "gate": gate,
        "data_sha256_Xtr": hashlib.sha256(np.ascontiguousarray(data["Xtr"]).tobytes()).hexdigest(),
        "e_seal": data["seal"], "commit": _git("rev-parse", "HEAD"),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write(OUT / folder / f"{tag}.json", rec)
    print(f"[{arm} A{subject:02d} s{seed}] DONE wall={rec['wall_s']:.0f}s", flush=True)
    return rec


def decide(U=500, seed=0, folder="screen"):
    grouped = {arm: {} for arm in M.ARMS}
    directory = OUT / folder
    if directory.exists():
        for path in directory.glob(f"*_s{seed}_U{U}.json"):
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
        decisions[arm] = M.promote_arm(arm, ordered)
        decisions[arm]["per_subject"] = ordered
    winners = [a for a, d in decisions.items() if d.get("promote")]
    payload = {"U": U, "seed": seed, "decisions": decisions, "winners": winners}
    _write(OUT / "screen_decision.json", payload)
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", required=True, choices=M.ARMS)
    run.add_argument("--subject", type=int, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--U", type=int, default=500)
    run.add_argument("--folder", default="screen")
    sub.add_parser("decide")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_job(args.arm, args.subject, args.seed, args.U, folder=args.folder)
    else:
        print(json.dumps(decide(), default=_json, indent=2))


if __name__ == "__main__":
    main()
