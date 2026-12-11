"""M22E: refresh the big-lake envelope at the start of each epoch.

The learning batches stay the shuffled 64 of spatial_hier. Before each epoch
the cache is rewritten by a causal free pass at the current weights. That pass
does not change a synapse. Updates during the epoch only read the cache.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21e as E

ALPHA_HALF = float(np.exp(-0.5))
ALPHA_SLOW = float(np.exp(-0.25))
HIER_SCREEN = 0.5034722222222222
C_SCREEN = 0.45486111111111116
HIER_MARGIN = 0.025
C_MARGIN = 0.06
LAG_MIN = 0.05
STEP_LIMIT_S = 8.0
ARMS = ("bsl_carry_fresh_half", "bsl_carry_fresh_slow", "bsl_carry_fresh_soft_big")
OUT = D.ROOT / "receipts" / "M22E"


def alpha_of(arm):
    if arm == "bsl_carry_fresh_slow":
        return ALPHA_SLOW
    if arm in ("bsl_carry_fresh_half", "bsl_carry_fresh_soft_big"):
        return ALPHA_HALF
    raise ValueError(arm)


def prepare(subject, seed, arm):
    g = D.build("spatial_hier", 21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    if arm == "bsl_carry_fresh_soft_big":
        g["leak"][g["big"].ravel()] = E.G_SOFT
    elif arm not in ARMS:
        raise ValueError(arm)
    g["alpha"] = alpha_of(arm)
    g["arm_m22"] = arm
    return g


def refresh_cache(g, X):
    """Causal free pass over every training trial. Returns the cache, or None if a row fails."""
    nsub = D.M.N_SUB
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    sources = np.asarray(X, float).reshape(n, nsub, g["ns"])
    big = g["big"].ravel()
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
            eq = E.equilibrate_energy(g, drive, budget=D.FREE_STEPS, tol=D.TOL)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            cache[rows] = act[:, big]
            h = act[:, big]
    return cache


def train(g, packed, subject, seed, U, log=print):
    from cadence.learning import LearningPhaseError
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
    soft = g["arm_m22"] == "bsl_carry_fresh_soft_big"
    for u in range(U):
        if u % nb == 0:
            fresh = refresh_cache(g, X)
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
                if soft:
                    if E.leak_step(g, drive, y[sl]):
                        projected += 1
                else:
                    g["lr"].step(drive, y[sl])
                    if D.project(g):
                        projected += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > STEP_LIMIT_S or refused > 10:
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


def evaluate(g, sources, y, ytr):
    sc, feats, A, ok = E.evaluate_ordered(g, sources, y, ytr)
    saved = g["alpha"]
    g["alpha"] = 0.0
    try:
        sc0, _, A0, ok0 = E.evaluate_ordered(g, sources, y, ytr)
    finally:
        g["alpha"] = saved
    sc["lag1_big"] = E.lag1_big(A, ok, g["big"].ravel())
    sc["lag1_big_alpha0"] = E.lag1_big(A0, ok0, g["big"].ravel())
    if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
        sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
    else:
        sc["lag1_gap"] = None
    sc["acc_alpha0"] = sc0["acc"]
    return sc, feats


def valid_score(rec):
    if rec.get("crashed"):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return bool(rec.get("certified_end"))


def lag_ok(rec):
    gap = (rec.get("test") or {}).get("lag1_gap")
    return gap is not None and float(gap) >= LAG_MIN


def run_job(subject, arm, seed, U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = D.pack(data, "spatial_hier")
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    if arm == "bsl_carry_fresh_soft_big":
        E.project_g(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = train(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M22E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "g_soft": E.G_SOFT if arm == "bsl_carry_fresh_soft_big" else 1.0,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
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
    rec["signature"] = bool(valid_score(rec) and lag_ok(rec))
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} lag={None if 'test' not in rec else rec['test'].get('lag1_gap')} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM22E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, U, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def screen_decision(U=500):
    report = {"hier": HIER_SCREEN, "C": C_SCREEN, "hier_line": HIER_SCREEN + HIER_MARGIN,
              "C_line": C_SCREEN + C_MARGIN, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, gaps, details = [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, U, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed"))})
                break
            accs.append(rec["test"]["acc"])
            gaps.append(rec["test"].get("lag1_gap"))
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "lag1_gap": rec["test"].get("lag1_gap"), "acc_alpha0": rec["test"].get("acc_alpha0"),
                            "settle": rec["test"]["settle_rate"]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        by_hier = mean >= HIER_SCREEN + HIER_MARGIN
        by_c = mean >= C_SCREEN + C_MARGIN and all(g is not None and float(g) >= LAG_MIN for g in gaps)
        promote = bool(by_hier or by_c)
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin_hier": mean - HIER_SCREEN,
                               "margin_C": mean - C_SCREEN, "by_hier": by_hier, "by_c": by_c,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--U", type=int, default=500)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--U", type=int, default=500)
    sub.add_parser("decide")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    kind = "screen" if a.cmd == "screen" else "confirm"
    if _load(a.arm, a.subject, a.seed, a.U, kind):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, a.U, kind=kind)


if __name__ == "__main__":
    main()
