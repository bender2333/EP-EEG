"""M29F: a private readout with fixed outlet inhibition, or divisive normalization.

Both arms use the M27E U=1500 log-power front. This file does not load an E session.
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
READ_BUDGET = 0.50
SIGMA = 1.0
FREE_CAP = 0.90
SCREEN_BASE = 0.6736111111111112
PROMOTE_AT = SCREEN_BASE + 0.015
U = 1500
ARM1 = "bsl_m27e_private_readout_wta_u1500"
ARM2 = "bsl_m27e_cortical_divisive_norm_u1500"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M29F"
M27E_SEED = {
    0: (0.6458333333333334, 0.4479166666666667, 0.6770833333333334, 0.4895833333333333,
        0.34375, 0.3333333333333333, 0.6770833333333334, 0.6979166666666666, 0.6979166666666666),
    1: (0.6354166666666666, 0.4479166666666667, 0.7395833333333334, 0.4166666666666667,
        0.3229166666666667, 0.375, 0.625, 0.7291666666666666, 0.71875),
    2: (0.7083333333333334, 0.4270833333333333, 0.7291666666666666, 0.4479166666666667,
        0.3333333333333333, 0.3958333333333333, 0.6354166666666666, 0.7395833333333334,
        0.7083333333333334),
}


def _install(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def _rebuild(g, pre, post, eff, path, pl):
    pre = np.asarray(pre, np.int64)
    post = np.asarray(post, np.int64)
    eff = np.asarray(eff, float)
    path = np.asarray(path, np.int64)
    pl = np.asarray(pl, bool)
    conn = cd.Connectome.from_synapses(g["n"], pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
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
    out = dict(g)
    out.update({
        "lr": lr, "conn": conn, "pre": pre, "post": post, "path": path, "pl": pl,
        "ff": (pre >= ns) & (post >= ns),
    })
    return out


def private_readout(g):
    """Keep one reciprocal edge from each lake's c-th big cell to outlet c."""
    big = np.asarray(g["big"])
    outlets = np.asarray(g["out"]).ravel()
    eff0 = np.asarray(g["lr"].brain.efficacy, float)
    read = g["path"] == D.PATHS["read"]
    sign = {}
    for a, b, w, is_read in zip(g["pre"], g["post"], eff0, read):
        if is_read and w != 0.0:
            sign[(int(a), int(b))] = 1.0 if w > 0.0 else -1.0
    keep = ~read
    pre = list(np.asarray(g["pre"], np.int64)[keep])
    post = list(np.asarray(g["post"], np.int64)[keep])
    eff = list(eff0[keep])
    path = list(np.asarray(g["path"], np.int64)[keep])
    pl = list(np.asarray(g["pl"], bool)[keep])
    for c in range(D.N_OUT):
        outlet = int(outlets[c])
        for lake in range(D.N_LAKES):
            neuron = int(big[lake, c])
            s = sign.get((neuron, outlet), sign.get((outlet, neuron), 1.0))
            for a, b in ((neuron, outlet), (outlet, neuron)):
                pre.append(a)
                post.append(b)
                eff.append(s)
                path.append(D.PATHS["read"])
                pl.append(True)
    g2 = _rebuild(g, pre, post, eff, path, pl)
    scaled = D._scale(
        np.asarray(g2["lr"].brain.efficacy, float), g2["pre"], g2["post"],
        g2["path"] == D.PATHS["read"], g2["lip"], g2["n"], READ_BUDGET)
    _install(g2, scaled, np.zeros(g2["n"]))
    return g2


def add_lateral(g, gamma=GAMMA):
    outlets = [int(i) for i in np.asarray(g["out"]).ravel()]
    extra_pre, extra_post = [], []
    for a in outlets:
        for b in outlets:
            if a == b:
                continue
            extra_pre.append(a)
            extra_post.append(b)
    pre = np.concatenate([np.asarray(g["pre"], np.int64), np.asarray(extra_pre, np.int64)])
    post = np.concatenate([np.asarray(g["post"], np.int64), np.asarray(extra_post, np.int64)])
    eff = np.concatenate([
        np.asarray(g["lr"].brain.efficacy, float), np.full(len(extra_pre), -float(gamma))])
    path = np.concatenate([
        np.asarray(g["path"], np.int64), np.full(len(extra_pre), LATERAL, np.int64)])
    pl = np.concatenate([
        np.asarray(g["pl"], bool), np.zeros(len(extra_pre), bool)])
    g2 = _rebuild(g, pre, post, eff, path, pl)
    g2["gamma_lat"] = float(gamma)
    return g2


def free_incoming(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[: g["ns"]] = 0.0
    return inc


def enforce(g):
    if "gamma_lat" not in g:
        return False
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    lateral = g["path"] == LATERAL
    eff[lateral] = -float(g["gamma_lat"])
    plastic = g["ff"] & g["pl"]
    changed = False
    for _ in range(40):
        inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
        inc[: g["ns"]] = 0.0
        over = inc > FREE_CAP * (1 - 1e-9)
        if not np.any(over):
            break
        changed = True
        factor = np.ones(g["n"])
        factor[over] = FREE_CAP / inc[over] * (1 - 1e-6)
        eff = eff * np.where(plastic, np.minimum(factor[g["post"]], factor[g["pre"]]), 1.0)
        eff[lateral] = -float(g["gamma_lat"])
    if changed or np.any(lateral):
        _install(g, eff, bias)
    return changed


def divisive_norm(feat, sigma=SIGMA):
    """Per-window z_c = x_c / sqrt(sigma^2 + mean_j x_j^2). No other window is read."""
    x = np.asarray(feat, float)
    pool = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(float(sigma) ** 2 + pool)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_mubeta(init)
    if arm == ARM1:
        g = add_lateral(private_readout(g))
        g["gamma_lat"] = GAMMA
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m29"] = arm
    if arm == ARM1:
        enforce(g)
    return g


def _checkpoint(g, packed, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    return {
        "u": int(u), "acc": te["acc"], "kappa": te["kappa"],
        "settle_rate": te["settle_rate"], "rejected_trials": te["rejected_trials"],
        "margin_mean": te["margin_mean"], "confusion": te["confusion"],
    }


def train(g, packed, subject, seed, U, log=print, checkpoints=(500, 1000)):
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    slow, marks = [], []
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    try:
        diag0, ratio0 = E.ratio_against_unit(g, xb, yb)
    except Exception as exc:
        diag0, ratio0 = {"error": str(exc)}, None
    cache = np.zeros((len(X), len(g["big"].ravel())))
    want = set(int(v) for v in checkpoints)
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
            drive = E.carry_drive(g, X, sl, E._cache_previous(cache, sl))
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
        if (u + 1) in want or (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
        if (u + 1) in want and len(slow) == u + 1:
            marks.append(_checkpoint(g, packed, u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1]['acc']}")
    diag1, ratio1 = (None, None)
    if slow and len(slow) == U:
        try:
            diag1, ratio1 = E.ratio_against_unit(g, xb, yb)
        except Exception as exc:
            diag1, ratio1 = {"error": str(exc)}, None
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused,
        "projections": projected, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "checkpoints": marks,
        "diag_init": diag0, "delta_ratio_init": ratio0, "diag_final": diag1, "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _mass_report(g):
    inc = free_incoming(g)
    out = np.asarray(g["out"]).ravel()
    return {
        "free_mass_max": float(inc.max()),
        "outlet_mass_max": float(inc[out].max()) if len(out) else 0.0,
        "outlet_mass": [float(v) for v in inc[out]],
    }


def run_job(subject, arm, seed, U=U, kind="screen"):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_log(data)
    if arm == ARM2:
        packed = dict(packed)
        packed["train"] = divisive_norm(packed["train"])
        packed["val"] = divisive_norm(packed["val"])
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    if arm == ARM2:
        standardize["divisive_sigma"] = SIGMA
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    if arm == ARM1:
        enforce(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = train(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = _mass_report(g)
    rec = {
        "stage": "M29F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "standardize": standardize,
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
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [_checkpoint(g, packed, U)]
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
        rows, ready = [], True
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
                "checkpoints": rec["train"].get("checkpoints"),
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
        base = np.asarray(M27E_SEED[seed], float)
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
            "versus_m27e": _pack(got - base), "versus_c": _pack(got - cvec),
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
