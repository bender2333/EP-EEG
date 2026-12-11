"""M28F: fixed symmetric inhibition between the four log-power outlets.

Both arms start from M26E's bsl_carry_logpower_mubeta. Outlet pairs carry
W = -0.08 in both directions and are not learned. Arm 2 then removes the
mean of the four outlet biases after every accepted update.

This file does not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from .m26e import C_SEED, build_mubeta, pack_log

GAMMA = 0.08
LATERAL = 6
FREE_CAP = 0.90
SCREEN_BASE = 0.6284722222222222
PROMOTE_AT = SCREEN_BASE + 0.025
U = 500
ARM1 = "bsl_m26e_outlet_lateral_inhibition"
ARM2 = "bsl_m26e_outlet_wta_plus_homeostasis"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M28F"
# M26E nine-subject accuracies, reports/M26E.md, subjects 1..9.
M26E_SEED = {
    0: (0.5520833333333334, 0.3958333333333333, 0.6458333333333334, 0.3854166666666667,
        0.3333333333333333, 0.3125, 0.5729166666666666, 0.6875, 0.65625),
    1: (0.6354166666666666, 0.4270833333333333, 0.71875, 0.53125, 0.3229166666666667,
        0.3333333333333333, 0.6041666666666666, 0.6770833333333334, 0.6145833333333334),
    2: (0.6041666666666666, 0.40625, 0.6875, 0.3854166666666667, 0.28125,
        0.4479166666666667, 0.5729166666666666, 0.6458333333333334, 0.6666666666666666),
}


def _install(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def add_lateral(g, gamma=GAMMA):
    """Append W_ij = W_ji = -gamma for the four outlets and rebuild the learner."""
    out = [int(i) for i in np.asarray(g["out"]).ravel()]
    extra_pre, extra_post = [], []
    for a in out:
        for b in out:
            if a == b:
                continue
            extra_pre.append(a)
            extra_post.append(b)
    extra_pre = np.asarray(extra_pre, np.int64)
    extra_post = np.asarray(extra_post, np.int64)
    pre = np.concatenate([np.asarray(g["pre"], np.int64), extra_pre])
    post = np.concatenate([np.asarray(g["post"], np.int64), extra_post])
    eff = np.concatenate([
        np.asarray(g["lr"].brain.efficacy, float),
        np.full(len(extra_pre), -float(gamma)),
    ])
    path = np.concatenate([
        np.asarray(g["path"], np.int64),
        np.full(len(extra_pre), LATERAL, np.int64),
    ])
    pl = np.concatenate([
        np.asarray(g["pl"], bool),
        np.zeros(len(extra_pre), bool),
    ])
    conn = cd.Connectome.from_synapses(g["n"], pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("lateral synapses did not match the connectome order")
    pre, post = conn.pre, conn.post
    eff, path, pl = eff[order], path[order], pl[order]
    ns = g["ns"]
    pn = np.zeros(g["n"], bool)
    pn[ns:] = True
    brain = cd.NeuralGraph(conn, g["model"], efficacy=eff, bias=np.zeros(g["n"]), dense_limit=256)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(
            brain, list(np.asarray(g["out"]).ravel()), config=g["lr"].config,
            plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    out_g = dict(g)
    out_g.update({
        "lr": lr, "conn": conn, "pre": pre, "post": post, "path": path, "pl": pl,
        "ff": (pre >= ns) & (post >= ns), "gamma_lat": float(gamma),
    })
    return out_g


def free_incoming(g):
    """Weighted free-to-free incoming mass, including the fixed lateral edges."""
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(
        g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[:g["ns"]] = 0.0
    return inc


def enforce(g):
    """Put the lateral edges back to -gamma, keep free-free mass <= 0.90, and
    on arm 2 remove the mean of the four outlet biases."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    lateral = g["path"] == LATERAL
    eff[lateral] = -float(g["gamma_lat"])
    plastic = g["ff"] & g["pl"]
    changed = False
    for _ in range(40):
        inc = np.bincount(
            g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
        inc[:g["ns"]] = 0.0
        over = inc > FREE_CAP * (1 - 1e-9)
        if not np.any(over):
            break
        changed = True
        factor = np.ones(g["n"])
        factor[over] = FREE_CAP / inc[over] * (1 - 1e-6)
        eff = eff * np.where(plastic, np.minimum(factor[g["post"]], factor[g["pre"]]), 1.0)
        eff[lateral] = -float(g["gamma_lat"])
    if g.get("arm_m28") == ARM2:
        out = np.asarray(g["out"]).ravel()
        bias[out] -= bias[out].mean()
        changed = True
    if changed or np.any(lateral):
        _install(g, eff, bias)
    return changed


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    g = add_lateral(build_mubeta(21000 + 100 * int(subject) + int(seed)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m28"] = arm
    enforce(g)
    return g


def train(g, packed, subject, seed, U, log=print):
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projected = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    try:
        diag0, ratio0 = E.ratio_against_unit(g, xb, yb)
    except Exception as exc:
        diag0, ratio0 = {"error": str(exc)}, None
    cache = np.zeros((len(X), len(g["big"].ravel())))
    for u in range(U):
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
                if D.project(g):
                    projected += 1
                enforce(g)
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > F.STEP_LIMIT_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
    diag1, ratio1 = (None, None)
    if slow and len(slow) == U:
        try:
            diag1, ratio1 = E.ratio_against_unit(g, xb, yb)
        except Exception as exc:
            diag1, ratio1 = {"error": str(exc)}, None
    return {
        "updates": 0 if not slow else int(len(slow)),
        "refused": refused,
        "projections": projected,
        "refreshes": refreshes,
        "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0,
        "delta_ratio_init": ratio0,
        "diag_final": diag1,
        "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _mass_report(g):
    inc = free_incoming(g)
    out = np.asarray(g["out"]).ravel()
    bias = np.asarray(g["lr"].brain.bias, float)
    return {
        "free_mass_max": float(inc.max()),
        "outlet_mass_max": float(inc[out].max()),
        "outlet_mass": [float(v) for v in inc[out]],
        "outlet_bias": [float(v) for v in bias[out]],
        "outlet_bias_sum": float(bias[out].sum()),
        "lateral_value": float(np.asarray(g["lr"].brain.efficacy, float)[g["path"] == LATERAL][0]),
    }


def run_job(subject, arm, seed, U=U, kind="screen"):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_log(data)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    enforce(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = train(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = _mass_report(g)
    rec = {
        "stage": "M28F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "gamma_lat": GAMMA, "standardize": standardize,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "mass": mass, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} mass={mass['free_mass_max']:.4g} gap={rec['symmetry_gap']:.3g} -> {path}")
    return rec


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
    if float(rec.get("mass", {}).get("free_mass_max", 9.0)) > FREE_CAP + 1e-8:
        return False
    return True


def screen_decision():
    report = {"baseline": SCREEN_BASE, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        rows = []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if not _ok(rec):
                ready = False
                rows.append({"subject": subject, "ok": False})
                break
            rows.append({
                "subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                "margin_mean": rec["test"].get("margin_mean"),
                "confusion": rec["test"].get("confusion"),
                "free_mass_max": rec["mass"]["free_mass_max"],
                "symmetry_gap": rec["symmetry_gap"],
                "source_lda": rec["probes"]["source"]["acc_val"],
                "small_lda": rec["probes"]["small"]["acc_val"],
                "big_lda": rec["probes"]["big"]["acc_val"],
                "delta_small_over_outlet": (rec["train"].get("diag_final") or {}).get("delta_small_over_outlet"),
            })
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": rows}
            continue
        mean = float(np.mean([r["acc"] for r in rows]))
        promote = bool(mean >= PROMOTE_AT)
        report["arms"][arm] = {"ready": True, "mean": mean, "promote": promote, "details": rows}
        if promote:
            report["promote"].append(arm)
    path = OUT / "screen_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        kind = "screen" if seed == 0 and subject in D.SCREEN else "confirm"
        rec = _load(arm, subject, seed, kind)
        if not _ok(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired(arm):
    from scipy.stats import wilcoxon
    out = {"arm": arm, "seeds": {}}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        m26 = np.asarray(M26E_SEED[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)

        def _pack(d):
            if np.allclose(d, 0):
                return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
            w = int((d > 1e-12).sum())
            loss = int((d < -1e-12).sum())
            return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
                    "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m26e": _pack(got - m26), "versus_c": _pack(got - cvec),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    sub.add_parser("decide")
    sub.add_parser("paired")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps({arm: paired(arm) for arm in ARMS}, indent=2))
        return
    kind = "screen" if a.cmd == "screen" else "confirm"
    seed = 0 if a.cmd == "screen" else a.seed
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
