"""M22C: the two CSP rows enter different small-lake neurons, or the outlets compete.

Both arms use the M21C causal-baseline drive. Arm 1 deletes sensory edges.
Arm 2 replaces the readout with the M22G Hadamard signs and negative outlets.
No session is read at import.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m24e import C_SEED

U = 1500
WTA_BUDGET = 0.30
HIDDEN_BUDGET = 0.10
READ_BUDGET = 0.50
RHO_CAP = 0.80
WTA_PATH = 6
ARM_SPLIT = "m22c_split_erd_ers_small_lakes"
ARM_WTA = "m22c_csp64_ema_plus_wta_readout"
ARMS = (ARM_SPLIT, ARM_WTA)
OUT = D.ROOT / "receipts" / "M22C"

# Frozen nine-subject accuracies, A01..A09. Not retrained.
M21C_PAIR = {
    0: [0.78125, 0.5625, 0.7604166666666666, 0.5104166666666666, 0.5520833333333334,
        0.4166666666666667, 0.8854166666666666, 0.75, 0.71875],
    1: [0.78125, 0.6145833333333334, 0.8020833333333334, 0.5104166666666666, 0.5625,
        0.3854166666666667, 0.8854166666666666, 0.71875, 0.71875],
    2: [0.8020833333333334, 0.625, 0.8020833333333334, 0.4791666666666667, 0.59375,
        0.375, 0.90625, 0.75, 0.7291666666666666],
}
M21C_EMA = {
    0: [0.75, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6875,
        0.4375, 0.8541666666666666, 0.7604166666666666, 0.7083333333333334],
    1: [0.7708333333333334, 0.59375, 0.7916666666666666, 0.5208333333333334,
        0.6458333333333334, 0.3854166666666667, 0.84375, 0.7395833333333334,
        0.7083333333333334],
    2: [0.78125, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666,
        0.6770833333333334, 0.40625, 0.8854166666666666, 0.78125, 0.7291666666666666],
}
M32E = {
    0: [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5,
        0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    1: [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625,
        0.4270833333333333, 0.375, 0.78125, 0.78125, 0.7083333333333334],
    2: [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334,
        0.4479166666666667, 0.4479166666666667, 0.71875, 0.7708333333333334,
        0.7083333333333334],
}


def paley_read_signs():
    """Four balanced orthogonal columns of the order-12 Paley Hadamard."""
    q = 11
    residues = {pow(i, 2, q) for i in range(1, q)}

    def chi(x):
        x %= q
        if x == 0:
            return 0
        return 1.0 if x in residues else -1.0

    quad = np.array([[chi((j - i) % q) for j in range(q)] for i in range(q)], float)
    H = np.zeros((12, 12))
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = quad - np.eye(q)
    return H[:, 1:5]


def _scale_mask(eff, pre, post, mask, lip, n, budget):
    mass = np.bincount(post, np.abs(eff) * lip[pre] * mask, minlength=n)
    peak = float(mass.max()) if np.any(mask) else 0.0
    if peak <= 0.0:
        raise RuntimeError("pathway has no mass")
    out = eff.copy()
    out[mask] *= budget / peak
    return out


def _relearner(ns, pre, post, eff, path, small, big, out, eta, owners):
    n = int(max(pre.max(), post.max())) + 1
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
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
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": (pre >= ns) & (post >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def _rebuild(g, pre, post, eff, path):
    return _relearner(
        g["ns"], pre, post, eff, path, g["small"], g["big"], np.asarray(g["out"], int),
        g["eta"], g["owners"],
    )


def free_row_mass(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def halves(g):
    small = np.asarray(g["small"], int)
    return set(small[:, :2].ravel().tolist()), set(small[:, 2:].ravel().tolist())


def build_split(init_seed):
    """M21C sensory weights, then drop the edges that cross the two halves."""
    g = C21.build_sources(init_seed, C21.N_SRC)
    first, second = halves(g)
    if len(first) != 6 or len(second) != 6 or first & second:
        raise RuntimeError("small-lake halves are not a partition of 12")
    sense = g["path"] == D.PATHS["sense"]
    keep = np.ones(len(g["pre"]), bool)
    for i in np.flatnonzero(sense):
        src, dst = int(g["pre"][i]), int(g["post"][i])
        allowed = first if src % 2 == 0 else second
        keep[i] = dst in allowed
    if int(keep.sum()) == len(keep):
        raise RuntimeError("split deleted nothing")
    return _rebuild(g, g["pre"][keep], g["post"][keep], np.asarray(g["lr"].brain.efficacy, float)[keep], g["path"][keep])


def build_wta(init_seed, eta=D.ETA):
    """M21C graph with the M22G zero-sum readout and negative outlets."""
    g = C21.build_sources(init_seed, C21.N_SRC, eta=eta)
    pre = np.asarray(g["pre"]).copy()
    post = np.asarray(g["post"]).copy()
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    path = np.asarray(g["path"]).copy()
    lip = g["lip"]
    n = g["n"]
    local = path == D.PATHS["local_b"]
    eff[local] = np.abs(eff[local])
    eff = _scale_mask(eff, pre, post, local, lip, n, HIDDEN_BUDGET)
    read = path == D.PATHS["read"]
    signs = paley_read_signs()
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    loc_b = {int(i): k for k, i in enumerate(big)}
    loc_o = {int(i): k for k, i in enumerate(out)}
    for i in np.flatnonzero(read):
        a, b = int(pre[i]), int(post[i])
        if a in loc_b and b in loc_o:
            sgn = signs[loc_b[a], loc_o[b]]
        elif b in loc_b and a in loc_o:
            sgn = signs[loc_b[b], loc_o[a]]
        else:
            raise RuntimeError("read edge is not between the big lake and an outlet")
        eff[i] = sgn * abs(float(eff[i]))
    eff = _scale_mask(eff, pre, post, read, lip, n, READ_BUDGET)
    iu, ju = np.triu_indices(len(out), 1)
    extra_pre = np.concatenate([out[iu], out[ju]])
    extra_post = np.concatenate([out[ju], out[iu]])
    pre = np.concatenate([pre, extra_pre])
    post = np.concatenate([post, extra_post])
    eff = np.concatenate([eff, -np.ones(extra_pre.size)])
    path = np.concatenate([path, np.full(extra_pre.size, WTA_PATH, np.int64)])
    built = _relearner(g["ns"], pre, post, eff, path, g["small"], g["big"], out, eta, g["owners"])
    wta = built["path"] == WTA_PATH
    eff2 = _scale_mask(
        np.asarray(built["lr"].brain.efficacy, float), built["pre"], built["post"], wta,
        built["lip"], built["n"], WTA_BUDGET,
    )
    built["lr"].brain = built["lr"].brain.with_parameters(
        efficacy=eff2, bias=np.asarray(built["lr"].brain.bias, float)
    )
    return built


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_split(init) if arm == ARM_SPLIT else build_wta(init)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22c"] = arm
    return g


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "filters"}
    return obj


def valid_score(rec):
    if not C20.valid_score(rec):
        return False
    if rec["arm"] == ARM_WTA and not (rec.get("free_row_mass_init", 1.0) <= RHO_CAP + 1e-8):
        return False
    return True


def run_job(subject, arm, seed, U=U):
    import hashlib
    if arm not in ARMS:
        raise ValueError(arm)
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = C21.pack(data, C21.ARM_EMA)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    mass = free_row_mass(g)
    if arm == ARM_WTA and mass > RHO_CAP + 1e-8:
        raise RuntimeError(f"free row mass {mass} exceeds {RHO_CAP}")
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    if E.symmetry_gap(g) != 0.0:
        raise RuntimeError(f"init symmetry gap is not 0 for {arm}")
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
        "stage": "M22C", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "csp_fit_on": "train", "csp_rows_per_class": 2, "lambda": C21.LAMBDA,
        "free_row_mass_init": mass,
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
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} sym={rec['symmetry_gap']} mass={mass:.4f} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM22C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} confirm\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec) or "test" not in rec:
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


def _baselines(seed):
    cvec = [D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed]
    return {
        "m21c_ema": np.asarray(M21C_EMA[seed], float),
        "m21c_pair": np.asarray(M21C_PAIR[seed], float),
        "m20c": np.asarray(C21.M20C_CSP[seed], float),
        "m32e": np.asarray(M32E[seed], float),
        "c": np.asarray(cvec, float),
    }


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    got_seeds = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            got_seeds.append(None)
            continue
        got = np.asarray(got, float)
        got_seeds.append(got)
        bases = _baselines(seed)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            **{f"versus_{name}": _pack_diff(got - vec) for name, vec in bases.items()},
        }
    means = [out["seeds"][str(s)]["mean"] for s in (0, 1, 2) if out["seeds"].get(str(s), {}).get("ready")]
    out["three_seed_mean"] = None if len(means) < 3 else float(np.mean(means))
    if all(v is not None for v in got_seeds):
        sub = np.mean(np.stack(got_seeds, 0), axis=0)
        base_sub = {name: np.mean(np.stack([_baselines(s)[name] for s in (0, 1, 2)], 0), axis=0)
                    for name in _baselines(0)}
        out["subject_mean"] = {
            "acc": sub.tolist(), "mean": float(sub.mean()),
            **{f"versus_{name}": _pack_diff(sub - vec) for name, vec in base_sub.items()},
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, U)


if __name__ == "__main__":
    main()
