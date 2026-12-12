"""M21C: both extremal CSP rows, and a causal trial baseline.

Eight bands, four one-versus-rest classes, two rows of the alternate CSP
each. That is 64 sources. The second arm subtracts a baseline that moves
only after a trial has finished. The graph is the M20C half-life carry.
"""
from __future__ import annotations
import argparse, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from .m24e import C_SEED

U = 1500
N_SRC = 64
LAMBDA = 0.05
SCREEN_BASE = 0.7326388888888888
PROMOTE_AT = SCREEN_BASE + 0.01
ARM_PAIR = "m21c_csp_8band_extremal_pairs"
ARM_EMA = "m21c_csp_8band_extremal_pairs_causal_ema"
ARMS = (ARM_PAIR, ARM_EMA)
OUT = D.ROOT / "receipts" / "M21C"

# Frozen nine-subject vectors, subjects 1..9. Not retrained here.
M20C_CSP = {
    0: [0.7395833333333334, 0.4895833333333333, 0.7604166666666666, 0.40625, 0.625,
        0.3229166666666667, 0.875, 0.6979166666666666, 0.7604166666666666],
    1: [0.7291666666666666, 0.4895833333333333, 0.7708333333333334, 0.4166666666666667,
        0.6354166666666666, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666,
        0.7604166666666666],
    2: [0.7395833333333334, 0.4895833333333333, 0.75, 0.4375, 0.6458333333333334,
        0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666],
}
M31E = {
    0: [0.75, 0.4791666666666667, 0.75, 0.46875, 0.4375, 0.40625, 0.71875,
        0.7708333333333334, 0.65625],
    1: [0.7708333333333334, 0.4479166666666667, 0.8333333333333334, 0.46875,
        0.4895833333333333, 0.40625, 0.71875, 0.7708333333333334, 0.6979166666666666],
    2: [0.78125, 0.4375, 0.75, 0.53125, 0.3645833333333333, 0.4375,
        0.7708333333333334, 0.8020833333333334, 0.625],
}


def fit_extremal(seg, y, bands=C20.BANDS8):
    """Both alternate-CSP rows per class per band. Training trials only."""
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
            w = np.asarray(csp.filters_, float)
            if w.shape[0] < 2:
                raise RuntimeError("alternate CSP returned fewer than two rows")
            rows.append(w[0].copy())
            rows.append(w[1].copy())
        filters.append(np.stack(rows, 0))
    out = np.stack(filters, 0)
    if out.shape[1] != 8:
        raise RuntimeError(f"expected 8 filters per band, got {out.shape[1]}")
    return out


def build_sources(init_seed, n_src=N_SRC, eta=D.ETA):
    """Same free graph as M20C, with one-way sources of the requested width."""
    src = D.build("spatial_hier", init_seed, eta=eta)
    ns = int(n_src)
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
    import cadence as cd
    from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model
    import warnings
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


def causal_adapt(train, val, lam=LAMBDA):
    """Per-source causal EMA. mu enters the trial, then moves by the trial mean."""
    tr = np.asarray(train, np.float64)
    va = np.asarray(val, np.float64)
    if tr.ndim != 3 or va.ndim != 3 or tr.shape[1:] != va.shape[1:]:
        raise ValueError("train and val must be (trials, subwindows, sources)")
    rows = tr.reshape(-1, tr.shape[-1])
    mu0 = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    mu = mu0.copy()

    def _walk(x, mu):
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = (x[i] - mu) / std
            trial_mean = x[i].mean(axis=0)
            mu = (1.0 - lam) * mu + lam * trial_mean
        return out, mu

    ztr, mu = _walk(tr, mu)
    mu_after_train = mu.copy()
    zva, mu = _walk(va, mu)
    info = {
        "kind": "causal_ema", "lambda": float(lam), "mean": mu0, "std": std,
        "mu_after_train": mu_after_train, "mu_after_val": mu.copy(), "eps": L.EPS,
        "bands": [list(b) for b in C20.BANDS8],
    }
    return np.ascontiguousarray(ztr), np.ascontiguousarray(zva), info


def pack(data, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    ytr = np.asarray(data["train"]["y"], int)
    filters = fit_extremal(data["train"]["seg"], ytr, C20.BANDS8)
    raw_tr = C20.csp_logpower(data["train"]["seg"], filters, C20.BANDS8)
    raw_va = C20.csp_logpower(data["val"]["seg"], filters, C20.BANDS8)
    if raw_tr.shape[-1] != N_SRC:
        raise RuntimeError(f"expected {N_SRC} sources, got {raw_tr.shape[-1]}")
    if arm == ARM_EMA:
        ztr, zva, meta = causal_adapt(raw_tr, raw_va, LAMBDA)
        packed = {"train": ztr, "val": zva, "standardize": meta}
    else:
        packed = C20._standardize(raw_tr, raw_va, {"kind": "extremal"})
    packed["ytrain"] = ytr
    packed["yval"] = np.asarray(data["val"]["y"], int)
    packed["filters"] = filters
    return packed


def prepare(subject, seed):
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_sources(init, N_SRC)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    return g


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
    packed = pack(data, arm)
    g = prepare(subject, seed)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = C20.train_job(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath,
        eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=packed["filters"],
    )
    rec = {
        "stage": "M21C", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "csp_fit_on": "train", "csp_rows_per_class": 2,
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM21C\t{rec['arm']}\t"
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
    report = {"baseline": SCREEN_BASE, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, certs, sym, details = [], [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if rec is None or not C20.valid_score(rec) or "test" not in rec:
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
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - SCREEN_BASE,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
        if rec is None or not C20.valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _pack_diff(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        got = np.asarray(got, float)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m20c": _pack_diff(got - np.asarray(M20C_CSP[seed], float)),
            "versus_m31e": _pack_diff(got - np.asarray(M31E[seed], float)),
            "versus_m27e": _pack_diff(got - np.asarray(C20.M27E[seed], float)),
            "versus_c": _pack_diff(got - cvec),
        }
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
