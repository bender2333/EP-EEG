"""M25F screen and confirmation. T session only.

Preregistration: reports/M25F_prereg.md. This file does not load an E session.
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
from ep_eeg import m25f_core as M
from ep_eeg.m20f import e_seal, load_windows
from ep_eeg.m21f import lda_probe
from ep_eeg.m22f import evaluate as evaluate_channel
from ep_eeg.m24f import (
    _diag_take,
    _current_hier,
    _drop,
    _git,
    _json,
    _nudge_hier,
    _rows,
    _write,
    evaluate_hier,
)
from ep_eeg.m24f_core import condition_hier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M25F"
BATCH = 64
EVAL_EVERY = 250
SCREEN = (1, 3, 8)
ARM2_TRAIN = 800
ARM2_EVAL = 1200


def _current_arm1(net, batch, y):
    from ep_eeg.m24f_core import synaptic_arm1

    drive, _ = G.channel_drive(net, batch)
    free = G.settle(net, drive, y, 0.0)
    info = synaptic_arm1(net, free)
    info["settle_rate"] = float(np.mean(free["ok"]))
    return info


def train_subject(arm, subject, seed, U, data):
    t0 = time.time()
    rng = np.random.default_rng(35000 + 100 * subject + seed)
    order = np.random.default_rng(37000 + 100 * subject + seed)
    if arm == M.ARM1:
        net = M.build_arm1(rng)
        X, y = _rows(data["Xtr"], data["ytr"])
        nb = len(X) // BATCH
        step = lambda idx: M.ep_step_arm1(net, X[idx], y[idx])
        take = _diag_take(len(X), subject)
        dx, dy = X[take], y[take]
        init_nudge = G.nudge_report(net, dx, dy)
        init_current = _current_arm1(net, dx, dy)
        budget_note = G.TRAIN_BUDGET
        sense = None
    else:
        net = M.build_arm2(rng)
        X, y = _rows(data["Xtr"], data["ytr"])
        feat = G.square_pool(X)
        sense = condition_hier(net, feat)
        nb = len(feat) // BATCH
        step = lambda idx: M.ep_step_arm2(net, feat[idx], y[idx], budget=ARM2_TRAIN)
        take = _diag_take(len(feat), subject)
        dx, dy = feat[take], y[take]
        init_nudge = _nudge_hier(net, dx, dy)
        init_current = _current_hier(net, dx, dy)
        budget_note = ARM2_TRAIN
        net.sense = sense
    accepted = refused = 0
    curve, bias_trace = [], []
    perm = order.permutation(nb * BATCH)
    for u in range(U):
        if u % nb == 0:
            perm = order.permutation(nb * BATCH)
        idx = perm[(u % nb) * BATCH:(u % nb + 1) * BATCH]
        info = step(idx)
        if info["accepted"]:
            accepted += 1
        else:
            refused += 1
        bias = net.b_r if arm == M.ARM1 else net.b_o
        bias_trace.append(float(np.mean(bias)))
        if u + 1 == 30 and accepted < 15:
            return _pack(net, arm, t0, accepted, refused, curve, bias_trace, True,
                         init_nudge, None, init_current, None, None, sense, budget_note)
        if (u + 1) % EVAL_EVERY == 0 and u + 1 != U:
            ev = _eval(arm, net, data)
            curve.append(_row(u + 1, ev, net, arm, refused, t0))
            print(f"[{arm} A{subject:02d}] u={u+1} acc={ev['score']['acc']:.3f} "
                  f"mean={ev['readout_mean']:.4g} margin={ev['margin']:.4g} refused={refused}", flush=True)
    if arm == M.ARM1:
        end_nudge = G.nudge_report(net, dx, dy)
        end_current = _current_arm1(net, dx, dy)
    else:
        end_nudge = _nudge_hier(net, dx, dy)
        end_current = _current_hier(net, dx, dy)
    ev = _eval(arm, net, data)
    curve.append(_row(U, ev, net, arm, refused, t0))
    print(f"[{arm} A{subject:02d}] u={U} acc={ev['score']['acc']:.3f} k={ev['score']['kappa']:.3f} "
          f"mean={ev['readout_mean']:.4g} margin={ev['margin']:.4g} refused={refused}", flush=True)
    return _pack(net, arm, t0, accepted, refused, curve, bias_trace, False,
                 init_nudge, end_nudge, init_current, end_current, ev, sense, budget_note)


def _pack(net, arm, t0, accepted, refused, curve, bias_trace, crashed,
          init_nudge, end_nudge, init_current, end_current, ev, sense, budget_note):
    return net, {
        "accepted": accepted, "refused": refused, "curve": curve, "bias_trace": bias_trace,
        "crashed": crashed, "wall_s": time.time() - t0, "init_nudge": init_nudge,
        "end_nudge": end_nudge, "init_current": init_current, "end_current": end_current,
        "eval": ev, "sense": sense, "budget": budget_note,
        "b": np.asarray(net.b_r if arm == M.ARM1 else net.b_o, float),
        "free_mass_max": M.mass_max(net),
        "constraint": M.constraint_residual(net),
    }


def _eval(arm, net, data):
    if arm == M.ARM1:
        return evaluate_channel(net, data["Xte"], data["yte"], data["ytr"])
    return evaluate_hier(net, data["Xte"], data["yte"], data["ytr"], budget=ARM2_EVAL)


def _row(u, ev, net, arm, refused, t0):
    bias = net.b_r if arm == M.ARM1 else net.b_o
    return {
        "u": u, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
        "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
        "readout_mean": ev["readout_mean"], "readout_std": ev["layers"]["readout"],
        "margin": ev["margin"], "bias_mean": float(np.mean(bias)),
        "t": time.time() - t0, "refused": refused,
    }


def _save(arm, net, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arm == M.ARM1:
        np.savez_compressed(
            path, W_big=net.W_big, W_sr=net.W_sr, W_si=net.W_si, W_front=net.W_front,
            A_big=net.A_big, A_small=net.A_small, b_r=net.b_r, b_s=net.b_s, b_i=net.b_i)
    else:
        np.savez_compressed(
            path, P=net.P, bridge=net.bridge, W_ss=net.W_ss, W_bb=net.W_bb,
            W_read=net.W_read, A_s=net.A_s, A_b=net.A_b, b_o=net.b_o, b_s=net.b_s, b_b=net.b_b)


def run_job(arm, subject, seed, U, split="val", folder="screen"):
    if split != "val":
        raise PermissionError("M25F stays on the T session")
    if e_seal()["matches"]:
        raise RuntimeError("E files present")
    t0 = time.time()
    data = load_windows(subject)
    net, tr = train_subject(arm, subject, seed, U, data)
    tag = f"{arm}_A{subject:02d}_s{seed}_U{U}"
    _save(arm, net, OUT / "weights" / f"{tag}.npz")
    ev = tr.get("eval")
    lda = gate = None
    if ev is not None:
        if arm == M.ARM1:
            tr_ev = evaluate_channel(net, data["Xtr"], data["ytr"], data["ytr"])
        else:
            tr_ev = evaluate_hier(net, data["Xtr"], data["ytr"], data["ytr"], budget=ARM2_EVAL)
        lda = {
            "small_e": lda_probe(tr_ev["trial_small"], data["ytr"], ev["trial_small"], data["yte"]),
            "big_e": lda_probe(tr_ev["trial_big"], data["ytr"], ev["trial_big"], data["yte"]),
            "readout": lda_probe(tr_ev["trial_out"], data["ytr"], ev["trial_out"], data["yte"]),
        }
        nudge = tr.get("end_nudge") or {}
        cur = tr.get("end_current") or {}
        bias = tr.get("b")
        gate = {
            "subject": subject, "arm": arm, "seed": seed,
            "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
            "settle_rate": ev["score"]["settle_rate"], "rejected_trials": ev["score"]["rejected_trials"],
            "margin": ev["margin"], "layers": ev["layers"], "readout_mean": ev["readout_mean"],
            "readout_cell_mean": ev["readout_cell_mean"],
            "nudge_ratio": nudge.get("nudge_ratio") if nudge.get("ok") else None,
            "nudge_kept": nudge.get("kept"),
            "free_mass_max": tr["free_mass_max"],
            "bias_mean": float(np.mean(bias)) if bias is not None else None,
            "bias": None if bias is None else [float(v) for v in bias],
            "synaptic_mean": cur.get("synaptic_mean"),
            "synaptic_per_cell": cur.get("synaptic_per_cell"),
            "constraint": tr.get("constraint"),
        }
    rec = {
        "stage": "M25F", "split": "val", "arm": arm, "subject": subject, "seed": seed, "U": U,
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
