"""M30F: divisive normalization with the private readout, and a nine-subject confirmation.

The confirmation reuses the three finished M29F seed-0 receipts. This file does
not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m29f as P
from .m26e import C_SEED, pack_log

U = 1500
ARM1 = "bsl_m27e_divisive_norm_private_wta_u1500"
ARM2 = P.ARM2
PROMOTE_AT = 0.6886111111111112
M27E_MEAN = 0.5609567901234568
OUT = D.ROOT / "receipts" / "M30F"
REUSED = (1, 3, 8)


def pack(data, divisive):
    packed = pack_log(data)
    if divisive:
        packed = dict(packed)
        packed["train"] = P.divisive_norm(packed["train"])
        packed["val"] = P.divisive_norm(packed["val"])
    return packed


def run_job(subject, arm, seed, U=U, kind="screen"):
    """Train one job. Arm 1 is divisive features plus the private readout and lateral edges."""
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    divisive = True
    packed = pack(data, divisive)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    standardize["divisive_sigma"] = P.SIGMA
    graph_arm = P.ARM1 if arm == ARM1 else P.ARM2
    g = P.prepare(subject, seed, graph_arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    if graph_arm == P.ARM1:
        P.enforce(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = P.train(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = P._mass_report(g)
    rec = {
        "stage": "M30F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "standardize": standardize,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "mass": mass, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
        "reused_from": None,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [P._checkpoint(g, packed, U)]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} mass={mass['free_mass_max']:.4g} gap={rec['symmetry_gap']:.3g} -> {path}")
    return rec


def reuse_m29_screen():
    """Copy the three finished divisive-normalization receipts without changing bytes."""
    src_dir = D.ROOT / "receipts" / "M29F"
    copied = []
    for subject in REUSED:
        name = f"{ARM2}_A{subject:02d}_s0_U{U}"
        for folder, suffix in (("screen", ".json"), ("weights", ".npz")):
            src = src_dir / folder / f"{name}{suffix}"
            dst_folder = "confirm" if suffix == ".json" else "weights"
            dst = OUT / dst_folder / f"{name}{suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if hashlib.sha256(src.read_bytes()).hexdigest() != hashlib.sha256(dst.read_bytes()).hexdigest():
                raise RuntimeError(f"copy changed {src}")
            copied.append(str(dst.relative_to(D.ROOT)))
    return copied


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _ok(rec):
    if rec is None or rec.get("crashed") or "test" not in rec:
        return False
    if not rec.get("cert_init", {}).get("certified") or not rec.get("certified_end"):
        return False
    if abs(float(rec.get("symmetry_gap", 1.0))) > 1e-12:
        return False
    if float(rec.get("mass", {}).get("free_mass_max", 9.0)) > P.FREE_CAP + 1e-8:
        return False
    return True


def screen_decision():
    rows, ready = [], True
    for subject in D.SCREEN:
        rec = _load(ARM1, subject, 0, "screen")
        if not _ok(rec):
            ready = False
            rows.append({"subject": subject, "ok": False})
            break
        rows.append({"subject": subject, "acc": rec["test"]["acc"]})
    mean = None if not ready else float(np.mean([r["acc"] for r in rows]))
    promote = bool(ready and mean >= PROMOTE_AT)
    payload = {"arm": ARM1, "ready": ready, "mean": mean, "line": PROMOTE_AT, "promote": promote, "details": rows}
    path = OUT / "screen_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


def _find(arm, subject, seed):
    for kind in ("screen", "confirm"):
        rec = _load(arm, subject, seed, kind)
        if rec is not None:
            return rec
    return None


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _find(arm, subject, seed)
        if not _ok(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _pack(diff):
    from scipy.stats import wilcoxon
    d = np.asarray(diff, float)
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": win, "tie": 9 - win - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def crown(three_seed_mean, seed0):
    record = int(seed0["win"]) >= 6 and int(seed0["loss"]) == 0
    return bool(float(three_seed_mean) > M27E_MEAN and (float(seed0["p"]) < 0.05 or record))


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    means = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        base = np.asarray(P.M27E_SEED[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        means.append(float(got.mean()))
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m27e": _pack(got - base), "versus_c": _pack(got - cvec),
        }
    if len(means) == 3:
        total = float(np.mean(means))
        out["three_seed_mean"] = total
        out["crown"] = crown(total, out["seeds"]["0"]["versus_m27e"])
    else:
        out["crown"] = False
    path = OUT / f"paired_{arm}.json"
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=(ARM1, ARM2))
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    sub.add_parser("reuse")
    sub.add_parser("decide")
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=(ARM1, ARM2))
    a = ap.parse_args(argv)
    if a.cmd == "reuse":
        print(json.dumps(reuse_m29_screen(), indent=2))
        return
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if a.cmd == "screen":
        run_job(a.subject, ARM1, a.seed, kind="screen")
        return
    if a.seed == 0 and a.arm == ARM2 and int(a.subject) in REUSED:
        raise RuntimeError("the three seed-0 divisive jobs are copied, not rerun")
    run_job(a.subject, a.arm, a.seed, kind="confirm")


if __name__ == "__main__":
    main()
