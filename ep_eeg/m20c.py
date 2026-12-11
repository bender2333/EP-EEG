"""M20C: eight-band log-power drives on the M27E half-life carry.

CAR uses one 22-vector per band. CSP uses 32 train-only one-versus-rest
filters. Neither arm copies a 32-sample waveform into the equilibrium.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, LearningPhaseError, evenodd_neuron_model

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as M27
from .m24e import C_SEED

BANDS8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
BASELINE = 0.6736111111111112
PROMOTE_AT = BASELINE + 0.015
U = 1500
ARM_CAR = "m27e_8band_car_logpower_u1500"
ARM_CSP = "m27e_8band_train_csp_logpower_u1500"
ARMS = (ARM_CAR, ARM_CSP)
OUT = D.ROOT / "receipts" / "M20C"
M27E = {
    0: [0.6458333333333334, 0.4479166666666667, 0.6770833333333334, 0.4895833333333333,
        0.34375, 0.3333333333333333, 0.6770833333333334, 0.6979166666666666, 0.6979166666666666],
    1: [0.6354166666666666, 0.4479166666666667, 0.7395833333333334, 0.4166666666666667,
        0.3229166666666667, 0.375, 0.625, 0.7291666666666666, 0.71875],
    2: [0.7083333333333334, 0.4270833333333333, 0.7291666666666666, 0.4479166666666667,
        0.3333333333333333, 0.3958333333333333, 0.6354166666666666, 0.7395833333333334,
        0.7083333333333334],
}


def fit_ovr(seg, y, bands=BANDS8):
    """One leading alternate-CSP row per class per band. Training trials only."""
    from mne.decoding import CSP
    seg = np.asarray(seg, np.float64)
    y = np.asarray(y, int)
    if len(seg) != len(y):
        raise ValueError("CSP fit needs one label per training trial")
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)
        rows = []
        for c in range(4):
            yb = (y == c).astype(np.int64)
            if len(np.unique(yb)) < 2:
                raise RuntimeError(f"class {c} is missing from the training trials")
            csp = CSP(n_components=2, component_order="alternate", transform_into="csp_space", log=None)
            csp.fit(x, yb)
            rows.append(np.asarray(csp.filters_, float)[0].copy())
        filters.append(np.stack(rows, 0))
    return np.stack(filters, 0)


def csp_logpower(seg, filters, bands=BANDS8):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for b, (lo, hi) in enumerate(bands):
        sw = subwindows(D.bandpass(seg, lo, hi))
        for k in range(filters.shape[1]):
            proj = np.einsum("nict,c->nit", sw, filters[b, k])
            parts.append(np.log(L.EPS + np.mean(proj * proj, axis=-1)))
    return np.ascontiguousarray(np.stack(parts, axis=-1))


def _standardize(raw_tr, raw_va, meta):
    width = raw_tr.shape[-1]
    mean, std = M27.fit_standardize(raw_tr.reshape(-1, width), width)
    meta = dict(meta)
    meta.update({"mean": mean, "std": std, "eps": L.EPS, "bands": [list(b) for b in BANDS8]})
    return {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "standardize": meta,
    }


def pack_car(data):
    raw_tr = M27.logpower_raw(data["train"]["seg"], BANDS8)
    raw_va = M27.logpower_raw(data["val"]["seg"], BANDS8)
    packed = _standardize(raw_tr, raw_va, {"kind": "car"})
    packed["ytrain"] = np.asarray(data["train"]["y"], int)
    packed["yval"] = np.asarray(data["val"]["y"], int)
    packed["filters"] = None
    return packed


def pack_csp(data):
    ytr = np.asarray(data["train"]["y"], int)
    filters = fit_ovr(data["train"]["seg"], ytr, BANDS8)
    raw_tr = csp_logpower(data["train"]["seg"], filters, BANDS8)
    raw_va = csp_logpower(data["val"]["seg"], filters, BANDS8)
    packed = _standardize(raw_tr, raw_va, {"kind": "csp", "n_train": int(len(ytr))})
    packed["ytrain"] = ytr
    packed["yval"] = np.asarray(data["val"]["y"], int)
    packed["filters"] = filters
    return packed


def build_csp(init_seed, eta=D.ETA):
    """spatial_hier free synapses, 32 one-way sources into every small-lake neuron."""
    src = D.build("spatial_hier", init_seed, eta=eta)
    ns = 32
    shift = ns - D.NL
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    if np.any((pre[~sense] < D.NL) | (post[~sense] < D.NL)):
        raise RuntimeError("a free edge touches a source")
    small, big, out, n = D.layout(ns)
    rng = np.random.default_rng(init_seed)
    posts = small.ravel()
    pre_s, post_s, eff_s = [], [], []
    for s in range(ns):
        pre_s.append(np.full(len(posts), s, np.int64))
        post_s.append(posts.astype(np.int64))
        eff_s.append(rng.uniform(0.5, 1.5, size=len(posts)))
    pre_n = np.concatenate([pre[~sense] + shift, np.concatenate(pre_s)])
    post_n = np.concatenate([post[~sense] + shift, np.concatenate(post_s)])
    eff_n = np.concatenate([eff[~sense], np.concatenate(eff_s)])
    path_n = np.concatenate([path[~sense], np.full(ns * len(posts), D.PATHS["sense"], int)])
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
    if np.any((pre_n < ns) & (post_n < ns)):
        raise RuntimeError("a source receives a synapse")
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff_n, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[ns:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": np.full(ns, -1, int),
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = M27.build_bands(init, 8) if arm == ARM_CAR else build_csp(init)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m20c"] = arm
    return g


def _checkpoint(g, packed, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    return {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "rejected_trials": te["rejected_trials"]}


def train_job(g, packed, subject, seed, U, log=print):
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
    cache = np.zeros((len(X), len(g["big"].ravel())))
    want = {500, 1000}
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
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > M27.STEP_LIMIT_S or refused > 10:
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
        "updates": 0 if not slow else int(len(slow)),
        "refused": refused, "projections": projected, "refreshes": refreshes,
        "refresh_failures": refresh_failures, "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "step_s": [float(v) for v in slow],
        "crashed": bool(not slow or len(slow) < U), "checkpoints": marks,
        "diag_init": diag0, "delta_ratio_init": ratio0, "diag_final": diag1, "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "filters"}
    return obj


def run_job(subject, arm, seed, U=U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_car(data) if arm == ARM_CAR else pack_csp(data)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = train_job(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {"eff": np.asarray(g["lr"].brain.efficacy, float), "bias": np.asarray(g["lr"].brain.bias, float)}
    if packed["filters"] is not None:
        payload["csp_filters"] = packed["filters"]
    np.savez_compressed(wpath, **payload)
    rec = {
        "stage": "M20C", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "csp_fit_on": "train" if arm == ARM_CSP else None,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "rejected_trials": te["rejected_trials"],
        }]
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
    # step_s is kept; it is the per-update wall clock.
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} sym={rec['symmetry_gap']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else rec["kind"]
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM20C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    report = {"baseline": BASELINE, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, certs, sym, details = [], [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed")),
                                "symmetry_gap": None if rec is None else rec.get("symmetry_gap")})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            sym.append(rec["symmetry_gap"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "source_lda": rec["probes"]["source"]["acc_val"],
                            "small_lda": rec["probes"]["small"]["acc_val"],
                            "big_lda": rec["probes"]["big"]["acc_val"],
                            "certified": certs[-1], "symmetry_gap": sym[-1]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= PROMOTE_AT and all(certs) and all(s == 0.0 for s in sym))
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - BASELINE,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
        if rec is None or not valid_score(rec) or "test" not in rec:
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
        base = np.asarray(M27E[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        got = np.asarray(got, float)

        def _pack(d):
            if np.allclose(d, 0):
                return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
            w = int((d > 1e-12).sum())
            loss = int((d < -1e-12).sum())
            return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
                    "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_m27e": _pack(got - base), "versus_c": _pack(got - cvec)}
    means = [out["seeds"][str(s)]["mean"] for s in (0, 1, 2) if out["seeds"].get(str(s), {}).get("ready")]
    out["three_seed_mean"] = None if len(means) < 3 else float(np.mean(means))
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
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    kind = "screen" if a.cmd == "screen" else "confirm"
    seed = 0 if a.cmd == "screen" else a.seed
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, U, kind=kind)


if __name__ == "__main__":
    main()
