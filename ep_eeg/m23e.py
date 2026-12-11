"""M23E: private readout, a faster small-lake carry, and a longer budget.

All three arms keep the fresh half-life schedule of bsl_carry_fresh_half:
a causal free pass at each epoch boundary, then shuffled batches of 64 that
only read the cache. Leak is 1 everywhere.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig

from . import m20d as D
from . import m21e as E
from . import m22e as F

ALPHA_BIG = float(np.exp(-0.5))
ALPHA_SMALL = float(np.exp(-1.0))
READ_PRIVATE = 0.50
HALF_SCREEN = 0.53125
PROMOTE_AT = 0.55625
REPRO_U500 = {1: 0.4791666666666667, 3: 0.5104166666666666, 8: 0.6041666666666666}
STEP_LIMIT_S = 8.0
ARMS = ("bsl_carry_fresh_half_private", "bsl_carry_dual_timescale", "bsl_carry_fresh_half_u1500")
OUT = D.ROOT / "receipts" / "M23E"


def _finish_graph(bucket, small, big, out, n, n_sources, owners, read_budget, eta):
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    from cadence.learning import evenodd_neuron_model
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(n_sources), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    for name, budget in D.BUDGET.items():
        if name == "joint":
            continue
        use = read_budget if name == "read" else budget
        eff = D._scale(eff, pre, post, path == D.PATHS[name], lip, n, use)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[n_sources:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    ff = (pre >= n_sources) & (post >= n_sources)
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": ff, "ns": n_sources, "n": n, "small": small, "big": big,
        "out": out, "owners": owners, "arm": "spatial_hier",
        "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def build_spatial(init_seed, private, eta=D.ETA):
    """Same draws as spatial_hier up to the readout. Private readout draws only 12 pairs."""
    rng = np.random.default_rng(init_seed)
    n_sources = D.NL
    owners = D.source_owners(True)
    small, big, out, n = D.layout(n_sources)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(n_sources):
        posts = small[int(owners[s])]
        mag = rng.uniform(0.5, 1.5, size=len(posts))
        D._push(bucket, np.full(len(posts), s), posts, mag, "sense")
    for li in range(D.N_LAKES):
        nodes = small[li]
        for a in range(D.N_SMALL):
            for b in range(a + 1, D.N_SMALL):
                D._pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    D._bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(D.N_BIG):
        for b in range(a + 1, D.N_BIG):
            D._pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    if private:
        for c in range(D.N_OUT):
            for li in range(D.N_LAKES):
                sign = 1.0 if rng.random() < 0.5 else -1.0
                D._pair(bucket, int(big[li, c]), int(out[c]), sign, "read")
        read_budget = READ_PRIVATE
    else:
        D._bipartite(bucket, big_all, out, rng, "read")
        read_budget = D.BUDGET["read"]
    return _finish_graph(bucket, small, big, out, n, n_sources, owners, read_budget, eta)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    private = arm == "bsl_carry_fresh_half_private"
    g = build_spatial(21000 + 100 * int(subject) + int(seed), private=private)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = ALPHA_BIG
    g["alpha_small"] = ALPHA_SMALL if arm == "bsl_carry_dual_timescale" else 0.0
    g["arm_m23"] = arm
    g["U_target"] = 1500 if arm == "bsl_carry_fresh_half_u1500" else 500
    return g


def refresh_caches(g, X):
    """Causal free pass. Returns (small_cache, big_cache), or None if a row fails."""
    nsub = D.M.N_SUB
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    sources = np.asarray(X, float).reshape(n, nsub, g["ns"])
    small = g["small"].ravel()
    big = g["big"].ravel()
    cache_s = np.zeros((len(X), len(small)))
    cache_b = np.zeros((len(X), len(big)))
    a_s, a_b = float(g["alpha_small"]), float(g["alpha"])
    for start in range(0, n, 32):
        sl = sources[start:start + 32]
        B = len(sl)
        h_s = np.zeros((B, len(small)))
        h_b = np.zeros((B, len(big)))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if a_s != 0.0:
                drive[:, small] += a_s * h_s
            if a_b != 0.0:
                drive[:, big] += a_b * h_b
            eq = E.equilibrate_energy(g, drive, budget=D.FREE_STEPS, tol=D.TOL)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            h_s = act[:, small]
            h_b = act[:, big]
            cache_s[rows] = h_s
            cache_b[rows] = h_b
    return cache_s, cache_b


def _drive(g, X, indices, cache_s, cache_b):
    drive = D.drive_of(g, X[np.asarray(indices, int)])
    if g["alpha_small"] != 0.0:
        drive[:, g["small"].ravel()] += float(g["alpha_small"]) * E._cache_previous(cache_s, indices)
    if g["alpha"] != 0.0:
        drive[:, g["big"].ravel()] += float(g["alpha"]) * E._cache_previous(cache_b, indices)
    return drive


def _checkpoint(g, packed, subject, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    row = {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]}
    if int(subject) == 1:
        row["confusion"] = te["confusion"]
    return row


def train(g, packed, subject, seed, U, log=print, checkpoints=()):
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
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    try:
        diag0, ratio0 = E.ratio_against_unit(g, xb, yb)
    except Exception as exc:
        diag0, ratio0 = {"error": str(exc)}, None
    cache_s = np.zeros((len(X), len(g["small"].ravel())))
    cache_b = np.zeros((len(X), len(g["big"].ravel())))
    want = set(int(v) for v in checkpoints)
    for u in range(U):
        if u % nb == 0:
            fresh = refresh_caches(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache_s, cache_b = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            drive = _drive(g, X, sl, cache_s, cache_b)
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
        "diag_init": diag0,
        "delta_ratio_init": ratio0,
        "diag_final": diag1,
        "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def evaluate(g, sources, y, ytr):
    if g.get("arm_m23") != "bsl_carry_dual_timescale":
        return F.evaluate(g, sources, y, ytr)
    A, ok = _walk(g, sources, float(g["alpha_small"]), float(g["alpha"]))
    flat = A.reshape(len(y) * D.M.N_SUB, g["n"])
    sc, feats, _, _ = E._score_activation(g, flat, ok.reshape(-1), y, ytr)
    A0, ok0 = _walk(g, sources, 0.0, 0.0)
    flat0 = A0.reshape(len(y) * D.M.N_SUB, g["n"])
    sc0, _, _, _ = E._score_activation(g, flat0, ok0.reshape(-1), y, ytr)
    sc["lag1_big"] = E.lag1_big(A, ok, g["big"].ravel())
    sc["lag1_big_alpha0"] = E.lag1_big(A0, ok0, g["big"].ravel())
    if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
        sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
    else:
        sc["lag1_gap"] = None
    sc["acc_alpha0"] = sc0["acc"]
    sc.update(_small_lag_walk(g, sources, float(g["alpha_small"])))
    return sc, feats


def _walk(g, sources, alpha_small, alpha_big):
    n = len(sources)
    small = g["small"].ravel()
    big = g["big"].ravel()
    A = np.zeros((n * D.M.N_SUB, g["n"]))
    OK = np.zeros(n * D.M.N_SUB, bool)
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h_s = np.zeros((B, len(small)))
        h_b = np.zeros((B, len(big)))
        for t in range(D.M.N_SUB):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha_small != 0.0:
                drive[:, small] += alpha_small * h_s
            if alpha_big != 0.0:
                drive[:, big] += alpha_big * h_b
            eq = E.equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * D.M.N_SUB + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h_s = act[:, small]
            h_b = act[:, big]
    return A.reshape(n, D.M.N_SUB, g["n"]), OK.reshape(n, D.M.N_SUB)


def _small_lag_walk(g, sources, alpha_small):
    A, ok = _walk(g, sources, alpha_small, float(g["alpha"]))
    A0, ok0 = _walk(g, sources, 0.0, float(g["alpha"]))
    on = E.lag1_big(A, ok, g["small"].ravel())
    off = E.lag1_big(A0, ok0, g["small"].ravel())
    gap = None if on is None or off is None else float(on - off)
    return {"lag1_small": on, "lag1_small_alpha0": off, "lag1_small_gap": gap}


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end") or not rec.get("cert_init", {}).get("certified", True):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    if rec["arm"] == "bsl_carry_fresh_half_u1500" and not rec.get("repro_ok", False):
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
    marks = (500, 1000) if arm == "bsl_carry_fresh_half_u1500" else ()
    tr = train(g, packed, subject, seed, U, log=log, checkpoints=marks)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    repro_ok = True
    if arm == "bsl_carry_fresh_half_u1500" and int(subject) in REPRO_U500:
        got = {row["u"]: row["acc"] for row in tr["checkpoints"]}
        target = REPRO_U500[int(subject)]
        repro_ok = 500 in got and abs(got[500] - target) <= 1e-9
    rec = {
        "stage": "M23E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha_big": ALPHA_BIG, "alpha_small": float(g["alpha_small"]),
        "read_budget": READ_PRIVATE if arm == "bsl_carry_fresh_half_private" else D.BUDGET["read"],
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "repro_ok": bool(repro_ok),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        if arm == "bsl_carry_dual_timescale":
            te.update(_small_lag_walk(g, packed["val"], ALPHA_SMALL))
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        if arm == "bsl_carry_fresh_half_u1500":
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM23E\t{rec['arm']}\t"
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


def _u_of(arm):
    return 1500 if arm == "bsl_carry_fresh_half_u1500" else 500


def screen_decision():
    report = {"half": HALF_SCREEN, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        U = _u_of(arm)
        accs, certs, details = [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, U, "screen")
            if rec is None or rec.get("crashed") or "test" not in rec or not valid_score(rec):
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed")),
                                "repro_ok": None if rec is None else rec.get("repro_ok")})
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
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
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
