"""M25E: hold eta at 0.30 for 500 steps, then cosine; or four big-lake timescales.

Both arms keep g = 1 and the fresh causal cache of bsl_carry_fresh_half.
The cache is rewritten at each epoch boundary and only read by the shuffled updates.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from dataclasses import replace

from . import m20d as D
from . import m21e as E
from . import m22e as F
from .m24e import C_SEED, HALF

ETA_MIN = 0.03
ETA_MAX = 0.30
PLATEAU = 500
DECAY = 1000
HALF_SCREEN = 0.53125
PROMOTE_AT = 0.55625
CROWN_DIFF = 0.025
STEP_LIMIT_S = 8.0
REPRO_U500 = {1: 0.4791666666666667, 3: 0.5104166666666666, 8: 0.6041666666666666}
SPECTRUM = np.array([np.exp(-1.0), np.exp(-0.5), np.exp(-0.25), np.exp(-1.0 / 8.0)], float)
ARM_PLATEAU = "bsl_carry_plateau500_cosine1500"
ARM_HETERO = "bsl_carry_hetero_timescales"
ARMS = (ARM_PLATEAU, ARM_HETERO)
OUT = D.ROOT / "receipts" / "M25E"


def eta_at(t):
    """Rate before update t. The first 500 updates keep the built-in constant."""
    if int(t) < PLATEAU:
        return float(D.ETA)
    u = float(t) - PLATEAU
    return ETA_MIN + 0.5 * (ETA_MAX - ETA_MIN) * (1.0 + np.cos(np.pi * u / DECAY))


def spectrum_vector():
    """Lake-major, matching big.ravel(): neuron k of every lake shares alpha_k."""
    if SPECTRUM.shape != (D.N_BIG_PER,):
        raise RuntimeError("the spectrum is one gain per neuron inside a lake")
    return np.tile(SPECTRUM, D.N_LAKES)


def _u_of(arm):
    return PLATEAU + DECAY if arm == ARM_PLATEAU else 500


def set_eta(g, eta):
    g["lr"].config = replace(g["lr"].config, eta=float(eta), eta_bias=float(eta) / 10.0)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    g = D.build("spatial_hier", 21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["arm_m25"] = arm
    if arm == ARM_HETERO:
        g["alpha"] = 0.0
        g["alpha_spectrum"] = spectrum_vector()
    else:
        g["alpha"] = F.ALPHA_HALF
        g["alpha_spectrum"] = None
    return g


def refresh_cache(g, X):
    if g.get("alpha_spectrum") is None:
        return F.refresh_cache(g, X)
    nsub = D.M.N_SUB
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    sources = np.asarray(X, float).reshape(n, nsub, g["ns"])
    big = g["big"].ravel()
    avec = np.asarray(g["alpha_spectrum"], float)
    cache = np.zeros((len(X), len(big)))
    for start in range(0, n, 32):
        sl = sources[start:start + 32]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            drive[:, big] += h * avec
            eq = E.equilibrate_energy(g, drive, budget=D.FREE_STEPS, tol=D.TOL)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            h = act[:, big]
            cache[rows] = h
    return cache


def _drive(g, X, indices, cache):
    h = E._cache_previous(cache, indices)
    if g.get("alpha_spectrum") is None:
        return E.carry_drive(g, X, indices, h)
    drive = D.drive_of(g, X[np.asarray(indices, int)])
    drive[:, g["big"].ravel()] += h * np.asarray(g["alpha_spectrum"], float)
    return drive


def _walk(g, sources, avec):
    n = len(sources)
    big = g["big"].ravel()
    avec = np.asarray(avec, float)
    A = np.zeros((n * D.M.N_SUB, g["n"]))
    OK = np.zeros(n * D.M.N_SUB, bool)
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(D.M.N_SUB):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            drive[:, big] += h * avec
            eq = E.equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * D.M.N_SUB + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    return A, OK


def _checkpoint(g, packed, subject, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    row = {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]}
    if int(subject) == 1:
        row["confusion"] = te["confusion"]
    return row


def train(g, packed, subject, seed, U, log=print, checkpoints=(), plateau=False):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projected = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
    marks = []
    eta_trace = {}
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
            fresh = refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        if plateau and u >= PLATEAU:
            set_eta(g, eta_at(u))
        if u in (0, PLATEAU, U - 1):
            eta_trace[int(u)] = float(g["lr"].config.eta)
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            drive = _drive(g, X, sl, cache)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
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
        if (u + 1) in want or (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
        if (u + 1) in want and len(slow) == u + 1:
            marks.append(_checkpoint(g, packed, subject, u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1]['acc']}")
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
        "checkpoints": marks,
        "eta_trace": eta_trace,
        "diag_init": diag0,
        "delta_ratio_init": ratio0,
        "diag_final": diag1,
        "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def evaluate(g, sources, y, ytr):
    if g.get("alpha_spectrum") is None:
        return F.evaluate(g, sources, y, ytr)
    avec = np.asarray(g["alpha_spectrum"], float)
    flat, okflat = _walk(g, sources, avec)
    sc, feats, A, ok = E._score_activation(g, flat, okflat, y, ytr)
    flat0, ok0flat = _walk(g, sources, np.zeros_like(avec))
    sc0, _, A0, ok0 = E._score_activation(g, flat0, ok0flat, y, ytr)
    big = g["big"].ravel()
    sc["lag1_big"] = E.lag1_big(A, ok, big)
    sc["lag1_big_alpha0"] = E.lag1_big(A0, ok0, big)
    if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
        sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
    else:
        sc["lag1_gap"] = None
    sc["acc_alpha0"] = sc0["acc"]
    by_k = []
    for k, alpha in enumerate(SPECTRUM):
        neurons = g["big"][:, k]
        on = E.lag1_big(A, ok, neurons)
        off = E.lag1_big(A0, ok0, neurons)
        gap = None if on is None or off is None else float(on - off)
        by_k.append({"k": int(k), "alpha": float(alpha), "lag1": on, "lag1_alpha0": off, "gap": gap})
    sc["lag1_by_timescale"] = by_k
    return sc, feats


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end") or not rec.get("cert_init", {}).get("certified", True):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    if rec["arm"] == ARM_PLATEAU and int(rec["subject"]) in REPRO_U500 and not rec.get("repro_ok", False):
        return False
    return True


def run_job(subject, arm, seed, U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = D.pack(data, "spatial_hier")
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    marks = (500, 1000) if arm == ARM_PLATEAU else ()
    tr = train(g, packed, subject, seed, U, log=log, checkpoints=marks, plateau=arm == ARM_PLATEAU)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    repro_ok = True
    if arm == ARM_PLATEAU and int(subject) in REPRO_U500:
        got = {row["u"]: row["acc"] for row in tr["checkpoints"]}
        repro_ok = 500 in got and abs(got[500] - REPRO_U500[int(subject)]) <= 1e-9
    rec = {
        "stage": "M25E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": None if g.get("alpha_spectrum") is None else [float(v) for v in SPECTRUM],
        "alpha_scalar": None if g.get("alpha_spectrum") is not None else float(g["alpha"]),
        "repro_ok": bool(repro_ok), "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
        if arm == ARM_PLATEAU:
            rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
                "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                **({"confusion": te["confusion"]} if int(subject) == 1 else {}),
            }]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} repro={repro_ok} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM25E\t{rec['arm']}\t"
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


def _kind_of(arm, subject, seed):
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, _u_of(arm), "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    report = {"half": HALF_SCREEN, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        U = _u_of(arm)
        accs, certs, details = [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, U, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed")),
                                "repro_ok": None if rec is None else rec.get("repro_ok")})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "lag1_gap": rec["test"].get("lag1_gap"), "acc_alpha0": rec["test"].get("acc_alpha0"),
                            "certified": certs[-1], "repro_ok": rec.get("repro_ok")})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= PROMOTE_AT and all(certs))
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - HALF_SCREEN,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    U = _u_of(arm)
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, U, _kind_of(arm, subject, seed))
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired(arm):
    from scipy.stats import wilcoxon
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        half = np.asarray(HALF[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        got = np.asarray(got, float)
        dh, dc = got - half, got - cvec

        def _pack(d):
            if np.allclose(d, 0):
                return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
            w = int((d > 1e-12).sum())
            loss = int((d < -1e-12).sum())
            return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
                    "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_half": _pack(dh), "versus_c": _pack(dc)}
    seed0 = out["seeds"].get("0") or {}
    versus = seed0.get("versus_half") or {}
    out["crown"] = bool(seed0.get("ready") and versus.get("mean", -1) >= CROWN_DIFF and versus.get("p", 1) < 0.05)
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
    U = _u_of(a.arm)
    if _load(a.arm, a.subject, seed, U, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, U, kind=kind)


if __name__ == "__main__":
    main()
