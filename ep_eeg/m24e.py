"""M24E: a cosine learning rate, and a zero-sum outlet, on the fresh half-life carry.

Both arms keep g = 1 and alpha = exp(-1/2) on the big lake. The cache is
refreshed by a causal free pass at each epoch boundary and is not rewritten
by the shuffled updates.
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

ETA_MIN = 0.03
ETA_MAX = 0.30
COSINE_T = 1500
HALF_SCREEN = 0.53125
PROMOTE_AT = 0.55625
CROWN_DIFF = 0.025
STEP_LIMIT_S = 8.0
ARM_COSINE = "bsl_carry_fresh_half_u1500_cosine"
ARM_DIFF = "bsl_carry_fresh_half_diff_out"
ARMS = (ARM_COSINE, ARM_DIFF)
OUT = D.ROOT / "receipts" / "M24E"

# Published bsl_carry_fresh_half nine-subject accuracies. Not retrained.
HALF = {
    0: [0.4791666666666667, 0.23958333333333334, 0.5104166666666666, 0.25,
        0.2708333333333333, 0.2604166666666667, 0.4166666666666667, 0.6041666666666666, 0.53125],
    1: [0.5208333333333334, 0.28125, 0.5208333333333334, 0.3020833333333333, 0.28125,
        0.25, 0.3333333333333333, 0.5416666666666666, 0.5],
    2: [0.6354166666666666, 0.2604166666666667, 0.53125, 0.40625, 0.2708333333333333,
        0.34375, 0.3958333333333333, 0.5833333333333334, 0.59375],
}
C_SEED = {
    1: [0.25, 0.25, 0.2916666666666667, 0.25, 0.25, 0.2916666666666667, 0.25,
        0.3645833333333333, 0.4270833333333333],
    2: [0.4479166666666667, 0.25, 0.3854166666666667, 0.25, 0.25, 0.2916666666666667,
        0.34375, 0.5104166666666666, 0.4166666666666667],
}


def eta_at(t, horizon=COSINE_T):
    """Learning rate before update t, t = 0 .. horizon-1."""
    return ETA_MIN + 0.5 * (ETA_MAX - ETA_MIN) * (1.0 + np.cos(np.pi * float(t) / float(horizon)))


def _u_of(arm):
    return COSINE_T if arm == ARM_COSINE else 500


def _read_index(g):
    read = g["path"] == D.PATHS["read"]
    return {(int(a), int(b)): i for i, (a, b) in enumerate(zip(g["pre"], g["post"])) if read[i]}


def repair_signs(signs):
    """Turn four ±1 signs into two plus and two minus. See the preregistration."""
    s = np.asarray(signs, float).copy()
    if s.shape != (4,) or not np.all(np.isin(s, (-1.0, 1.0))):
        raise RuntimeError("readout signs must be four values of ±1")
    total = int(np.round(s.sum()))
    if total == 0:
        return s
    if total == 4:
        s[2] = -1.0
        s[3] = -1.0
        return s
    if total == -4:
        s[2] = 1.0
        s[3] = 1.0
        return s
    if total == 2:
        for i in range(4):
            if s[i] > 0:
                s[i] = -1.0
                return s
    if total == -2:
        for i in range(4):
            if s[i] < 0:
                s[i] = 1.0
                return s
    raise RuntimeError(f"sign sum {total} is not a ±1 pattern")


def balance_readout_signs(g):
    """Flip readout signs so each big-lake neuron has a zero-sum column. Magnitudes stay."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    index = _read_index(g)
    out = [int(c) for c in g["out"]]
    for b in g["big"].ravel():
        b = int(b)
        mags, signs = [], []
        for c in out:
            w = float(eff[index[(b, c)]])
            mags.append(abs(w))
            signs.append(1.0 if w >= 0.0 else -1.0)
        if max(mags) - min(mags) > 1e-9:
            raise RuntimeError("readout magnitudes of one neuron are not equal")
        fixed = repair_signs(signs)
        for c, sign, mag in zip(out, fixed, mags):
            val = float(sign * mag)
            eff[index[(b, c)]] = val
            eff[index[(c, b)]] = val
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))


def zero_sum_readout(g):
    """Subtract the mean of each neuron's four outlet weights, and of the four biases."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    index = _read_index(g)
    out = [int(c) for c in g["out"]]
    moved = 0.0
    for b in g["big"].ravel():
        b = int(b)
        pairs = [(index[(b, c)], index[(c, b)]) for c in out]
        vals = np.array([eff[i_fwd] for i_fwd, _ in pairs], float)
        centered = vals - float(vals.mean())
        moved = max(moved, float(np.max(np.abs(centered - vals))))
        for (i_fwd, i_rev), val in zip(pairs, centered):
            eff[i_fwd] = float(val)
            eff[i_rev] = float(val)
    b_out = bias[out]
    centered_b = b_out - float(b_out.mean())
    moved = max(moved, float(np.max(np.abs(centered_b - b_out))))
    bias[out] = centered_b
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=bias)
    return moved > 1e-15


def cap_readout(g, free_cap=D.FREE_CAP):
    """One scale on every readout edge, so the zero-sum columns stay zero-sum."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    pre, post, lip, n, ns = g["pre"], g["post"], g["lip"], g["n"], g["ns"]
    read = (g["path"] == D.PATHS["read"]) & g["ff"]
    ff = g["ff"]
    inc_all = np.bincount(post, np.abs(eff) * lip[pre] * ff, minlength=n)
    inc_read = np.bincount(post, np.abs(eff) * lip[pre] * read, minlength=n)
    inc_non = inc_all - inc_read
    cap = free_cap * (1.0 - 1e-6)
    scale = 1.0
    for i in range(ns, n):
        if inc_read[i] > 0.0:
            scale = min(scale, (cap - float(inc_non[i])) / float(inc_read[i]))
    scale = float(min(1.0, max(0.0, scale)))
    if scale >= 1.0:
        return False
    eff = np.where(read, eff * scale, eff)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    return True


def project_diff(g):
    changed = bool(D.project(g))
    changed = zero_sum_readout(g) or changed
    changed = cap_readout(g) or changed
    return changed


def readout_balance(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    bias = np.asarray(g["lr"].brain.bias, float)
    index = _read_index(g)
    out = [int(c) for c in g["out"]]
    sums = []
    for b in g["big"].ravel():
        b = int(b)
        sums.append(sum(float(eff[index[(b, c)]]) for c in out))
    return {
        "max_abs_column_sum": float(np.max(np.abs(sums))) if sums else 0.0,
        "bias_sum": float(bias[out].sum()),
    }


def set_eta(g, eta):
    g["lr"].config = replace(g["lr"].config, eta=float(eta), eta_bias=float(eta) / 10.0)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    g = D.build("spatial_hier", 21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m24"] = arm
    if arm == ARM_DIFF:
        balance_readout_signs(g)
    return g


def _checkpoint(g, packed, subject, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    row = {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]}
    if int(subject) == 1:
        row["confusion"] = te["confusion"]
    return row


def train(g, packed, subject, seed, U, log=print, checkpoints=(), cosine=False, diff=False):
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
    etas = []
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
        if cosine:
            eta = float(eta_at(u))
            set_eta(g, eta)
            etas.append(eta)
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if diff:
                if project_diff(g):
                    projected += 1
            elif D.project(g):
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
        "eta_first": None if not etas else etas[0],
        "eta_last": None if not etas else etas[-1],
        "diag_init": diag0,
        "delta_ratio_init": ratio0,
        "diag_final": diag1,
        "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end") or not rec.get("cert_init", {}).get("certified", True):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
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
    marks = (500, 1000) if arm == ARM_COSINE else ()
    tr = train(g, packed, subject, seed, U, log=log, checkpoints=marks,
               cosine=arm == ARM_COSINE, diff=arm == ARM_DIFF)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M24E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": F.ALPHA_HALF,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "readout_balance": readout_balance(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
        if arm == ARM_COSINE:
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
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM24E\t{rec['arm']}\t"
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
                                "crashed": bool(rec and rec.get("crashed"))})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "lag1_gap": rec["test"].get("lag1_gap"), "acc_alpha0": rec["test"].get("acc_alpha0"),
                            "certified": certs[-1]})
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
        kind = _kind_of(arm, subject, seed)
        rec = _load(arm, subject, seed, U, kind)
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
            l = int((d < -1e-12).sum())
            return {"mean": float(d.mean()), "win": w, "tie": 9 - w - l, "loss": l,
                    "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

        row = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
               "versus_half": _pack(dh), "versus_c": _pack(dc)}
        out["seeds"][str(seed)] = row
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
