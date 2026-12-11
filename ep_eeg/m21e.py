"""M21E: leak and a shuffled-batch envelope on the M20D spatial hierarchy.

The graph, budgets, and sensory map are spatial_hier. Leak is a diagonal
conductance in the same symmetric energy: g_i v_i = (W ρ)_i + b_i + I_i.
Cadence integrates that critical point as v = (W ρ + b + I) / g. Free-free
row mass is measured on |W| / g_post and projected to 0.90, so the cascade
certificate still bounds the map that actually runs.

The envelope arm keeps spatial_hier's shuffled batches of 64. The big-lake
drive of a sub-window adds α times the free-phase big-lake state of the
previous sub-window of the same trial. That state is settled under the
current weights and is not itself a learning step. α = exp(-1/2).
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D

# Upper end of the requested (0.3, 0.5] interval. Init free mass is 0.70 on
# small lakes and 0.73 on the big lake, so g = 0.5 is the mildest value in
# that interval: scaled mass is 1.40 and 1.46, and one projection back to
# 0.90 leaves a free-edge factor 0.90/0.70 and 0.90/0.73 rather than the
# harder cut at g = 0.3. Not chosen on a validation accuracy.
G_SOFT = 0.5
ALPHA = float(np.exp(-0.5))
HIER_SCREEN = 0.5034722222222222
C_SCREEN = 0.45486111111111116
HIER_MARGIN = 0.025
C_MARGIN = 0.06
STEP_LIMIT_S = 8.0
ARMS = ("bsl_soft_small", "bsl_soft_big", "bsl_carry_shuffled")
OUT = D.ROOT / "receipts" / "M21E"
BASE_ARM = "spatial_hier"


def leak_vector(g, arm):
    gv = np.ones(g["n"], float)
    if arm == "bsl_soft_small":
        gv[g["small"].ravel()] = G_SOFT
    elif arm == "bsl_soft_big":
        gv[g["big"].ravel()] = G_SOFT
    elif arm != "bsl_carry_shuffled":
        raise ValueError(arm)
    return gv


def prepare(subject, seed, arm):
    g = D.build(BASE_ARM, 21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = leak_vector(g, arm)
    g["arm_m21"] = arm
    g["alpha"] = ALPHA if arm == "bsl_carry_shuffled" else 0.0
    return g


def _physical(g):
    brain = g["lr"].brain
    return np.asarray(brain.efficacy, float).copy(), np.asarray(brain.bias, float).copy()


def _install(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def scale_nudge(nudge, gv):
    if nudge is None:
        return None
    from dataclasses import replace
    return replace(nudge, mask=np.asarray(nudge.mask, float) / gv)


def equilibrate_energy(g, drive, state=None, nudge=None, budget=None, tol=None):
    """Settle the g-leak critical point, then put the physical parameters back."""
    budget = D.FREE_STEPS if budget is None else budget
    tol = D.TOL if tol is None else tol
    eff, bias = _physical(g)
    gv = np.asarray(g["leak"], float)
    try:
        _install(g, eff / gv[g["post"]], bias / gv)
        return g["lr"].brain.equilibrate(
            np.asarray(drive, float) / gv, budget=budget, tolerance=tol, damping=3,
            state=state, nudge=scale_nudge(nudge, gv))
    finally:
        _install(g, eff, bias)


def project_g(g, free_cap=D.FREE_CAP, sense_cap=D.SENSE_CAP):
    """M20D projection, with free-free mass computed on |W| / g_post."""
    lr, pre, post, n, ns = g["lr"], g["pre"], g["post"], g["n"], g["ns"]
    gv = np.asarray(g["leak"], float)
    eff = np.asarray(lr.brain.efficacy, float).copy()
    changed = False
    ff = g["ff"] & g["pl"]
    lip = g["lip"]
    for _ in range(80):
        inc = np.bincount(post, np.abs(eff) / gv[post] * lip[pre] * ff, minlength=n)
        inc[:ns] = 0.0
        over = inc > free_cap * (1 - 1e-9)
        if not over.any():
            break
        f = np.ones(n)
        f[over] = free_cap / inc[over] * (1 - 1e-6)
        eff = eff * np.where(ff, np.minimum(f[post], f[pre]), 1.0)
        changed = True
    sense = (g["path"] == D.PATHS["sense"]) & g["pl"]
    for _ in range(40):
        inc = np.bincount(post, np.abs(eff) * lip[pre] * sense, minlength=n)
        over = inc > sense_cap * (1 - 1e-9)
        if not over.any():
            break
        f = np.ones(n)
        f[over] = sense_cap / inc[over] * (1 - 1e-6)
        eff = eff * np.where(sense, f[post], 1.0)
        changed = True
    if changed:
        lr.brain = lr.brain.with_parameters(efficacy=eff, bias=np.asarray(lr.brain.bias, float))
    return changed


def certificate_now(g):
    eff, bias = _physical(g)
    gv = np.asarray(g["leak"], float)
    try:
        _install(g, eff / gv[g["post"]], bias / gv)
        return D.certificate(g)
    finally:
        _install(g, eff, bias)


def symmetry_gap(g):
    rev = np.asarray(g["lr"].reverse)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    idx = np.arange(len(rev))
    m = (rev >= 0) & (idx < rev)
    if not np.any(m):
        return 0.0
    return float(np.max(np.abs(eff[m] - eff[rev[m]])))


def _phases(g, drive, y):
    from cadence.learning import LearningPhaseError
    lr = g["lr"]
    beta = float(lr.config.beta)
    target = lr.targets(np.asarray(y))
    phases = {}
    phases["free"] = equilibrate_energy(g, drive, budget=int(lr.config.free_steps), tol=float(lr.config.tolerance))
    if not np.all(phases["free"].converged):
        raise LearningPhaseError("free", phases)
    for name, sign in (("nudged", 1.0), ("opposite", -1.0)):
        phases[name] = equilibrate_energy(
            g, drive, state=phases["free"].state, budget=int(lr.config.nudged_steps),
            tol=float(lr.config.tolerance), nudge=lr.nudge_for(target, sign * beta))
        if not np.all(phases[name].converged):
            raise LearningPhaseError(name, phases)
    return phases["free"], phases["nudged"], phases["opposite"]


def leak_step(g, drive, y):
    free, nudged, opposite = _phases(g, drive, y)
    g["lr"].update(free.state, nudged.state, opposite.state)
    return project_g(g)


def _hop(g, slope_m, lid):
    w = np.asarray(g["lr"].brain.efficacy, float) / np.asarray(g["leak"], float)[g["post"]]
    gains = {}
    for a, b in ((0, 1), (1, 2), (2, 1), (2, 3), (3, 2), (1, 1), (2, 2)):
        key = f"{D.LAYER_NAMES[a]}->{D.LAYER_NAMES[b]}"
        gains[key] = D.hop_gain(g["pre"], g["post"], w, slope_m, lid, lid, a, b)
    back = [gains.get("outlet->big"), gains.get("big->small")]
    product = None if any(v is None for v in back) else float(np.prod(back))
    return gains, product


def measure(g, sources, y):
    free, nudged, opposite = _phases(g, D.drive_of(g, sources), y)
    s_free = np.asarray(free.state.activation)
    ds = np.abs(np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation))
    slope = np.abs(g["model"].slope_at(np.asarray(free.state.v)))
    lid = D.layer_index(g)
    layers = {}
    for i, name in enumerate(D.LAYER_NAMES):
        m = lid == i
        layers[name] = {
            "n": int(m.sum()),
            "abs_s": D._med(np.mean(np.abs(s_free[:, m]), 0)),
            "abs_delta": D._med(np.mean(ds[:, m], 0)),
            "abs_slope": D._med(np.mean(slope[:, m], 0)),
        }
    gains, product = _hop(g, np.mean(slope, 0), lid)
    def ratio(num, den):
        if num is None or den is None or den == 0:
            return None
        return float(num / den)
    return {
        "phase_ok": {"free": float(np.mean(free.converged)), "nudged": float(np.mean(nudged.converged)),
                     "opposite": float(np.mean(opposite.converged))},
        "layers": layers,
        "hop_gain": gains,
        "backward_gain_product": product,
        "delta_small_over_outlet": ratio(layers["small"]["abs_delta"], layers["outlet"]["abs_delta"]),
        "delta_big_over_outlet": ratio(layers["big"]["abs_delta"], layers["outlet"]["abs_delta"]),
        "symmetry_gap": symmetry_gap(g),
    }


def ratio_against_unit(g, sources, y):
    own = measure(g, sources, y)
    saved = g["leak"].copy()
    g["leak"] = np.ones(g["n"], float)
    try:
        unit = measure(g, sources, y)
    finally:
        g["leak"] = saved
    ratios = {}
    for name in ("small", "big", "outlet"):
        a = own["layers"][name]["abs_delta"]
        b = unit["layers"][name]["abs_delta"]
        ratios[name] = None if a is None or b is None or b == 0 else float(a / b)
    return own, ratios


def settle_rows(g, sources, budget, tol):
    A, OK = [], []
    for i in range(0, len(sources), 256):
        eq = equilibrate_energy(g, D.drive_of(g, sources[i:i + 256]), budget=budget, tol=tol)
        a = np.asarray(eq.state.activation)
        A.append(a)
        OK.append(np.asarray(eq.converged) & np.all(np.isfinite(a), 1))
    return np.concatenate(A), np.concatenate(OK)


def _cache_previous(cache, indices):
    """Row t reads the cache of row t-1 in the same trial. Row 0 of a trial reads zeros."""
    h = np.zeros((len(indices), cache.shape[1]))
    nsub = D.M.N_SUB
    for k, i in enumerate(np.asarray(indices, int)):
        if int(i) % nsub == 0:
            continue
        h[k] = cache[int(i) - 1]
    return h


def carry_drive(g, X, indices, h):
    drive = D.drive_of(g, X[np.asarray(indices, int)])
    if g["alpha"] != 0.0:
        drive[:, g["big"].ravel()] += float(g["alpha"]) * h
    return drive


def train(g, packed, subject, seed, U, log=print):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projected = 0
    slow = []
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    try:
        diag0, ratio0 = ratio_against_unit(g, xb, yb)
    except Exception as exc:
        diag0, ratio0 = {"error": str(exc)}, None
    arm = g["arm_m21"]
    # Last accepted free-phase big-lake state of every training row. A shuffled
    # batch reads the previous sub-window from this cache (0 until that row has
    # been taught). The batch indices and the single update stay those of spatial_hier.
    cache = np.zeros((len(X), len(g["big"].ravel())))
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            if arm == "bsl_carry_shuffled":
                h = _cache_previous(cache, sl)
                drive = carry_drive(g, X, sl, h)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    learned, _report = g["lr"].step(drive, y[sl])
                wrote = np.asarray(learned.free.activation)[:, g["big"].ravel()]
                if wrote.shape[0] != len(sl):
                    raise RuntimeError("free phase did not return one row per batch index")
                cache[np.asarray(sl, int)] = wrote
                if D.project(g):
                    projected += 1
            else:
                drive = D.drive_of(g, X[sl])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if leak_step(g, drive, y[sl]):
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
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
    diag1, ratio1 = (None, None)
    if slow and len(slow) == U:
        try:
            diag1, ratio1 = ratio_against_unit(g, xb, yb)
        except Exception as exc:
            diag1, ratio1 = {"error": str(exc)}, None
    return {
        "updates": 0 if not slow else int(len(slow)),
        "refused": refused,
        "projections": projected,
        "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0,
        "delta_ratio_init": ratio0,
        "diag_final": diag1,
        "delta_ratio": ratio1,
        "certified_end": bool(certificate_now(g).get("certified")),
    }


def _score_activation(g, A, ok_flat, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    n = len(y)
    ok = ok_flat.reshape(n, D.M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, D.M.N_SUB, D.N_OUT)
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    pooled = D.trial_mean(out_act, ok)
    sc.update(D._margin_stats(pooled))
    sc["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()
    sc["pred"] = pred.tolist()
    small_idx = g["small"].ravel()
    big_idx = g["big"].ravel()
    feats = {
        "source": D.trial_mean(A[:, :g["ns"]].reshape(n, D.M.N_SUB, g["ns"]), ok),
        "small": D.trial_mean(A[:, small_idx].reshape(n, D.M.N_SUB, len(small_idx)), ok),
        "big": D.trial_mean(A[:, big_idx].reshape(n, D.M.N_SUB, len(big_idx)), ok),
    }
    return sc, feats, A.reshape(n, D.M.N_SUB, g["n"]), ok


def evaluate_independent(g, sources, y, ytr):
    n = len(y)
    A, ok = settle_rows(g, sources.reshape(n * D.M.N_SUB, -1), D.EVAL_STEPS, D.EVAL_TOL)
    return _score_activation(g, A, ok, y, ytr)


def evaluate_ordered(g, sources, y, ytr):
    """Causal envelope. sources is (trials, 11, n_sources)."""
    n = len(y)
    big = g["big"].ravel()
    A = np.zeros((n * D.M.N_SUB, g["n"]))
    OK = np.zeros(n * D.M.N_SUB, bool)
    alpha = float(g["alpha"])
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(D.M.N_SUB):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * D.M.N_SUB + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    return _score_activation(g, A, OK, y, ytr)


def lag1_big(A_trials, ok, big):
    """Median over trials of the median per-neuron lag-1 correlation. A is (n, 11, neurons)."""
    s = A_trials[:, :, big]
    trial_med = []
    for i in range(len(s)):
        if not np.all(ok[i]):
            continue
        rs = []
        for j in range(s.shape[-1]):
            a, b = s[i, :-1, j], s[i, 1:, j]
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                continue
            rs.append(float(np.corrcoef(a, b)[0, 1]))
        if rs:
            trial_med.append(float(np.median(rs)))
    if not trial_med:
        return None
    return float(np.median(trial_med))


def evaluate(g, sources, y, ytr):
    if g["arm_m21"] == "bsl_carry_shuffled":
        sc, feats, A, ok = evaluate_ordered(g, sources, y, ytr)
        saved = g["alpha"]
        g["alpha"] = 0.0
        try:
            sc0, _, A0, ok0 = evaluate_ordered(g, sources, y, ytr)
        finally:
            g["alpha"] = saved
        sc["lag1_big"] = lag1_big(A, ok, g["big"].ravel())
        sc["lag1_big_alpha0"] = lag1_big(A0, ok0, g["big"].ravel())
        if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
            sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
        else:
            sc["lag1_gap"] = None
        # alpha=0 ordered accuracy is a measurement, not a second arm
        sc["acc_alpha0"] = sc0["acc"]
        return sc, feats
    sc, feats, A, ok = evaluate_independent(g, sources, y, ytr)
    sc["lag1_big"] = lag1_big(A, ok, g["big"].ravel())
    sc["lag1_big_alpha0"] = None
    sc["lag1_gap"] = None
    return sc, feats


def _in(value, lo, hi):
    return value is not None and lo <= float(value) <= hi


def signature_ok(arm, rec):
    if rec.get("crashed") or not rec.get("certified_end", rec.get("train", {}).get("certified_end")):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    ratio = rec.get("train", {}).get("delta_ratio") or {}
    if arm == "bsl_soft_small":
        return _in(ratio.get("small"), 1.4, 2.6) and _in(ratio.get("big"), 0.5, 2.0)
    if arm == "bsl_soft_big":
        return _in(ratio.get("big"), 1.4, 2.6) and _in(ratio.get("small"), 0.5, 2.0)
    if arm == "bsl_carry_shuffled":
        gap = test.get("lag1_gap")
        return gap is not None and float(gap) >= 0.05
    return False


def run_job(subject, arm, seed, U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = D.pack(data, BASE_ARM)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    if arm != "bsl_carry_shuffled":
        project_g(g)
    cert0 = certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}: free mass on the scaled graph is not contractive")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = train(g, packed, subject, seed, U, log=log)
    folder = "screen" if kind == "screen" else "confirm"
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M21E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "g_soft": G_SOFT, "base_arm": BASE_ARM,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": symmetry_gap(g),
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
    rec["signature"] = bool((not rec["crashed"]) and signature_ok(arm, rec))
    path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} refused={tr['refused']} sig={rec['signature']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM21E\t{rec['arm']}\t"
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
        accs, sigs, details = [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, U, "screen")
            if rec is None or rec.get("crashed") or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None, "crashed": bool(rec and rec.get("crashed"))})
                break
            accs.append(rec["test"]["acc"])
            sig = signature_ok(arm, rec)
            sigs.append(sig)
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "signature": sig, "delta_ratio": rec["train"].get("delta_ratio"),
                            "lag1_gap": rec["test"].get("lag1_gap"), "settle": rec["test"]["settle_rate"]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        by_hier = mean >= HIER_SCREEN + HIER_MARGIN
        by_c = mean >= C_SCREEN + C_MARGIN and all(sigs)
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
    have = _load(a.arm, a.subject, a.seed, a.U, kind)
    if have is not None and not have.get("crashed"):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, a.U, kind=kind)


if __name__ == "__main__":
    main()
