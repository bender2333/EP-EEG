"""M33E: a causal baseline on the dual, and CAR + Laplacian + train-only CSP.

The neighbor table is imported from M31E and is not rebuilt.
This file does not load an E session.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as P
from .m31e import ARM_DUAL as M31_DUAL, C_MEAN, M28_MEAN, NEIGHBORS, features_of
from .m32e import (
    C_SEEDS, LAM, M28_SEEDS, M29_MEAN, M29_SEEDS, M31_MEAN, M31_SEEDS, causal_adapt,
)
from .m29e import BANDS7

U = 500
LINE = 0.7917
CROWN_DIFF = 0.020
N_CSP = 28
N_DUAL = D.NL * 14
ARM_EMA = "m33e_dual_car_laplacian_causal_ema_u500"
ARM_TRI = "m33e_triscale_car_csd_csp_u500"
ARMS = (ARM_EMA, ARM_TRI)
OUT = D.ROOT / "receipts" / "M33E"
M32_MEAN = [0.8020833333333334, 0.48263888888888884, 0.7604166666666666, 0.5277777777777778,
            0.4583333333333333, 0.4166666666666667, 0.7708333333333334, 0.78125, 0.7222222222222223]
M32_SEEDS = [
    [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5, 0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333, 0.375, 0.78125, 0.78125, 0.7083333333333334],
    [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667, 0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334],
]
M20_SEEDS = [
    [0.7395833333333334, 0.4895833333333333, 0.7604166666666666, 0.40625, 0.625, 0.3229166666666667, 0.875, 0.6979166666666666, 0.7604166666666666],
    [0.7291666666666666, 0.4895833333333333, 0.7708333333333334, 0.4166666666666667, 0.6354166666666666, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666],
    [0.7395833333333334, 0.4895833333333333, 0.75, 0.4375, 0.6458333333333334, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666],
]
M20_MEAN = [0.7361111111111112, 0.4895833333333333, 0.7604166666666666, 0.4201388888888889, 0.6354166666666666,
            0.3645833333333333, 0.8680555555555557, 0.6979166666666666, 0.7604166666666666]


def fit_ovr(seg, y, bands=BANDS7):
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


def csp_logpower(seg, filters, bands=BANDS7):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for b, (lo, hi) in enumerate(bands):
        sw = subwindows(D.bandpass(seg, lo, hi))
        for k in range(filters.shape[1]):
            proj = np.einsum("nict,c->nit", sw, filters[b, k])
            parts.append(np.log(L.EPS + np.mean(proj * proj, axis=-1)))
    return np.ascontiguousarray(np.stack(parts, axis=-1))


def build_triscale(init_seed, eta=D.ETA):
    """Dual 308-source graph, plus 28 CSP sources into every small-lake neuron."""
    src = P.build_bands(init_seed, 14, eta=eta)
    if int(src["ns"]) != N_DUAL:
        raise RuntimeError("the dual block is not 308 sources")
    ns = N_DUAL + N_CSP
    pre, post = np.asarray(src["pre"], np.int64), np.asarray(src["post"], np.int64)
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = np.asarray(src["path"], np.int64)
    moved = pre >= N_DUAL
    pre = pre + np.where(moved, N_CSP, 0)
    moved = post >= N_DUAL
    post = post + np.where(moved, N_CSP, 0)
    small, big, out, n = D.layout(ns)
    if not np.array_equal(small, src["small"] + N_CSP):
        raise RuntimeError("the lakes did not shift by the CSP sources")
    rng = np.random.default_rng(init_seed)
    posts = small.ravel()
    pre_s, post_s, eff_s = [], [], []
    for s in range(N_CSP):
        pre_s.append(np.full(len(posts), N_DUAL + s, np.int64))
        post_s.append(posts.astype(np.int64))
        eff_s.append(rng.uniform(0.5, 1.5, size=len(posts)))
    pre_n = np.concatenate([pre, np.concatenate(pre_s)])
    post_n = np.concatenate([post, np.concatenate(post_s)])
    eff_n = np.concatenate([eff, np.concatenate(eff_s)])
    path_n = np.concatenate([path, np.full(N_CSP * len(posts), D.PATHS["sense"], np.int64)])
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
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
    owners = np.concatenate([np.asarray(src["owners"], int), np.full(N_CSP, -1, int)])
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == ARM_EMA:
        g = P.build_bands(init, 14)
    elif arm == ARM_TRI:
        g = build_triscale(init)
    else:
        raise ValueError(arm)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m33"] = arm
    return g


def _zscore(raw_tr, raw_va):
    width = raw_tr.shape[-1]
    mean, std = P.fit_standardize(raw_tr.reshape(-1, width), width)
    return L.apply_standardize(raw_tr, mean, std), L.apply_standardize(raw_va, mean, std), mean, std


def pack_for(data, arm):
    ytr = np.asarray(data["train"]["y"], int)
    yva = np.asarray(data["val"]["y"], int)
    if arm == ARM_EMA:
        raw_tr = features_of(data["train"]["seg"], M31_DUAL)
        raw_va = features_of(data["val"]["seg"], M31_DUAL)
        train, val, stats = causal_adapt(raw_tr, raw_va, LAM)
        return {
            "train": train, "val": val, "ytrain": ytr, "yval": yva,
            "standardize": {
                "mean": stats["mean"], "std": stats["std"], "eps": L.EPS, "lambda": stats["lambda"],
                "bands": [list(b) for b in BANDS7], "adaptation": "causal_trial_mean",
            },
        }
    if arm != ARM_TRI:
        raise ValueError(arm)
    raw_tr = features_of(data["train"]["seg"], M31_DUAL)
    raw_va = features_of(data["val"]["seg"], M31_DUAL)
    filters = fit_ovr(data["train"]["seg"], ytr, BANDS7)
    csp_tr = csp_logpower(data["train"]["seg"], filters, BANDS7)
    csp_va = csp_logpower(data["val"]["seg"], filters, BANDS7)
    raw_tr = np.concatenate([raw_tr, csp_tr], axis=-1)
    raw_va = np.concatenate([raw_va, csp_va], axis=-1)
    train, val, mean, std = _zscore(raw_tr, raw_va)
    return {
        "train": train, "val": val, "ytrain": ytr, "yval": yva, "filters": filters,
        "standardize": {
            "mean": mean, "std": std, "eps": L.EPS, "bands": [list(b) for b in BANDS7],
            "csp": "train_ovr_leading", "n_csp": N_CSP,
        },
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


def run_job(subject, arm, seed, U=U, kind="confirm"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=())
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M33E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]),
        "standardize": standardize, "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM33E\t{rec['arm']}\t"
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
    if arm == ARM_EMA and seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    arm = ARM_EMA
    accs, certs, sym, details = [], [], [], []
    ready = True
    for subject in D.SCREEN:
        rec = _load(arm, subject, 0, "screen")
        if rec is None or not valid_score(rec) or "test" not in rec:
            ready = False
            details.append({"subject": subject, "missing": rec is None})
            break
        accs.append(rec["test"]["acc"])
        certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
        sym.append(rec["symmetry_gap"])
        details.append({"subject": subject, "acc": rec["test"]["acc"]})
    if not ready:
        return {"line": LINE, "promote": False, "details": details}
    mean = float(np.mean(accs))
    return {"line": LINE, "mean": mean, "acc": accs,
            "promote": bool(mean >= LINE and all(certs) and all(s == 0.0 for s in sym)),
            "details": details}


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _subject_means(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def _pack(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def _versus(diff, table):
    return {name: _pack(diff - np.asarray(vec)) for name, vec in table.items()}


def _tables(seed=None):
    if seed is None:
        return {"m32": M32_MEAN, "m20": M20_MEAN, "m31": M31_MEAN, "m28": M28_MEAN, "c": C_MEAN}
    return {
        "m32": M32_SEEDS[seed], "m20": M20_SEEDS[seed], "m31": M31_SEEDS[seed],
        "m28": M28_SEEDS[seed], "c": C_SEEDS[seed],
    }


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float)
        out["seeds"][str(seed)] = {"acc": got, "mean": float(diff.mean()), "versus": _versus(diff, _tables(seed))}
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = _versus(means, _tables())
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": float(means.mean()), "versus": versus}
    m32, m20 = versus["m32"], versus["m20"]
    beat = lambda row: row["mean"] >= CROWN_DIFF and row["p"] < 0.05
    if arm == ARM_EMA:
        out["crown"] = bool(beat(m32))
    elif arm == ARM_TRI:
        out["crown"] = bool(beat(m32) and beat(m20))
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
    if a.cmd == "screen" and a.arm == ARM_TRI:
        kind = "confirm"
        seed = a.seed
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
