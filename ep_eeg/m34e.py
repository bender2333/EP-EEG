"""M34E: three scale pools, each with one third of the sensory and bridge mass.

The 336 features are the M33E tri-scale features. This file does not load an E session.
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
from . import m27e as P
from .m31e import C_MEAN, M28_MEAN, NEIGHBORS
from .m32e import C_SEEDS, M28_SEEDS, M31_MEAN, M31_SEEDS
from .m33e import (
    ARM_TRI, M20_MEAN, M20_SEEDS, M32_MEAN, M32_SEEDS, N_CSP, N_DUAL, build_triscale, pack_for as pack_tri,
)

U_SHORT = 500
U_LONG = 1500
LINE = 0.7813
CROWN_DIFF = 0.020
SENSE_MASS = 0.10
BRIDGE_MASS = 0.40
ROW_LIMIT = 0.80
M32_GRAND = 0.6358024691358025
M20_GRAND = 0.6369598765432098
ARM_500 = "m34e_balanced_triscale_u500"
ARM_1500 = "m34e_balanced_triscale_u1500"
ARMS = (ARM_500, ARM_1500)
POOLS = ("car", "laplacian", "csp")
RANGES = ((0, N_DUAL // 2), (N_DUAL // 2, N_DUAL), (N_DUAL, N_DUAL + N_CSP))
OUT = D.ROOT / "receipts" / "M34E"
M33_MEAN = [0.7152777777777777, 0.4583333333333333, 0.8020833333333334, 0.5868055555555555,
            0.4583333333333333, 0.3506944444444444, 0.857638888888889, 0.7465277777777778, 0.6944444444444445]
M33_SEEDS = [
    [0.71875, 0.4270833333333333, 0.8125, 0.5416666666666666, 0.46875, 0.3125, 0.8645833333333334, 0.75, 0.7083333333333334],
    [0.6979166666666666, 0.4583333333333333, 0.8333333333333334, 0.6458333333333334, 0.4479166666666667, 0.3645833333333333, 0.8333333333333334, 0.71875, 0.7083333333333334],
    [0.7291666666666666, 0.4895833333333333, 0.7604166666666666, 0.5729166666666666, 0.4583333333333333, 0.375, 0.875, 0.7708333333333334, 0.6666666666666666],
]


def _quartet(neuron, small, big):
    neuron = int(neuron)
    for qi, nodes in enumerate(small):
        if neuron in set(int(v) for v in nodes):
            return qi
    for qi, nodes in enumerate(big):
        if neuron in set(int(v) for v in nodes):
            return qi
    return None


def row_mass(g, mask=None):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    lip = np.asarray(g["lip"], float)
    if mask is None:
        mask = np.ones(len(eff), dtype=bool)
    return np.bincount(g["post"], np.abs(eff) * lip[g["pre"]] * mask, minlength=g["n"])


def build_balanced(init_seed, eta=D.ETA):
    """M33E free synapses, pool-private bridge, and equal sensory row mass."""
    src = build_triscale(init_seed, eta=eta)
    pre = np.asarray(src["pre"], np.int64)
    post = np.asarray(src["post"], np.int64)
    eff = np.asarray(src["lr"].brain.efficacy, float).copy()
    path = np.asarray(src["path"], np.int64)
    small, big = src["small"], src["big"]
    bridge = path == D.PATHS["bridge"]
    keep = np.ones(len(eff), dtype=bool)
    for i, (a, b) in enumerate(zip(pre, post)):
        if not bridge[i]:
            continue
        if _quartet(a, small, big) != _quartet(b, small, big):
            keep[i] = False
    keep &= path != D.PATHS["sense"]
    pre_k, post_k, eff_k, path_k = pre[keep], post[keep], eff[keep], path[keep]
    lip = np.asarray(src["lip"], float)
    bridge_k = path_k == D.PATHS["bridge"]
    mass = np.bincount(post_k, np.abs(eff_k) * lip[pre_k] * bridge_k, minlength=src["n"])
    peak = float(mass[big.ravel()].max())
    if peak <= 0:
        raise RuntimeError("the within-pool bridge has no mass")
    eff_k = eff_k.copy()
    eff_k[bridge_k] *= BRIDGE_MASS / peak
    pre_s, post_s, eff_s = [], [], []
    weights = []
    for qi, (a, b) in enumerate(RANGES):
        n_src = b - a
        weight = SENSE_MASS / n_src
        weights.append(weight)
        posts = np.asarray(small[qi], np.int64)
        for s in range(a, b):
            pre_s.append(np.full(len(posts), s, np.int64))
            post_s.append(posts)
            eff_s.append(np.full(len(posts), weight))
    pre_n = np.concatenate([pre_k, np.concatenate(pre_s)])
    post_n = np.concatenate([post_k, np.concatenate(post_s)])
    eff_n = np.concatenate([eff_k, np.concatenate(eff_s)])
    path_n = np.concatenate([path_k, np.full(sum(len(v) for v in pre_s), D.PATHS["sense"], np.int64)])
    ns, n = int(src["ns"]), int(src["n"])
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
        lr = Learner(brain, list(src["out"]), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    g = {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": src["out"], "owners": np.asarray(src["owners"], int),
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
        "scale_weights": weights,
    }
    total = float(row_mass(g).max())
    if total > ROW_LIMIT + 1e-8:
        raise RuntimeError(f"initial row mass {total} exceeds {ROW_LIMIT}")
    return g


def _u_of(arm):
    return U_SHORT if arm == ARM_500 else U_LONG


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    g = build_balanced(21000 + 100 * int(subject) + int(seed))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m34"] = arm
    return g


def pack_for(data, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return pack_tri(data, ARM_TRI)


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if float(rec.get("row_mass_max", 9.0)) > ROW_LIMIT + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    if rec.get("arm") == ARM_1500 and not _identity_ok(rec):
        return False
    return True


def _identity_ok(rec):
    other = _load(ARM_500, rec["subject"], rec["seed"], "confirm")
    if other is None or "test" not in other:
        return True
    marks = [c for c in rec.get("train", {}).get("checkpoints", []) if int(c.get("u", -1)) == U_SHORT]
    if not marks:
        return False
    return abs(float(marks[0]["acc"]) - float(other["test"]["acc"])) <= 1e-9


def run_job(subject, arm, seed, U=None, kind="confirm"):
    import hashlib
    U = _u_of(arm) if U is None else int(U)
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    mass = row_mass(g)
    if float(mass.max()) > ROW_LIMIT + 1e-8:
        raise RuntimeError("initial row mass exceeds 0.80")
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    marks = (500, 1000) if arm == ARM_1500 else ()
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=marks)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M34E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]),
        "scale_weights": [float(v) for v in g["scale_weights"]],
        "row_mass_max": float(mass.max()),
        "standardize": standardize, "cert_init": cert0, "train": tr,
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
        if arm == ARM_1500:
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM34E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{_u_of(arm)}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if arm == ARM_1500 and seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    accs, certs, sym, details = [], [], [], []
    ready = True
    for subject in D.SCREEN:
        rec = _load(ARM_1500, subject, 0, "screen")
        if rec is None or not valid_score(rec) or "test" not in rec:
            ready = False
            details.append({"subject": subject, "missing": rec is None})
            break
        accs.append(rec["test"]["acc"])
        certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
        sym.append(rec["symmetry_gap"])
        details.append({"subject": subject, "acc": rec["test"]["acc"]})
    screen_ok = False
    mean = None
    if ready:
        mean = float(np.mean(accs))
        screen_ok = bool(mean >= LINE and all(certs) and all(s == 0.0 for s in sym))
    arm1 = paired(ARM_500)
    beat = False
    if arm1["three_seed"].get("ready"):
        grand = float(arm1["three_seed"]["mean"])
        beat = grand > M32_GRAND and grand > M20_GRAND
    return {"line": LINE, "mean": mean, "acc": accs, "screen_pass": screen_ok,
            "arm1_beats_both": beat, "promote": bool(screen_ok or beat), "details": details}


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
        return {"m32": M32_MEAN, "m20": M20_MEAN, "m33": M33_MEAN, "m31": M31_MEAN, "c": C_MEAN}
    return {
        "m32": M32_SEEDS[seed], "m20": M20_SEEDS[seed], "m33": M33_SEEDS[seed],
        "m31": M31_SEEDS[seed], "c": C_SEEDS[seed],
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
    beat = lambda row: row["mean"] >= CROWN_DIFF and row["p"] < 0.05
    out["crown"] = bool(beat(versus["m32"]) and beat(versus["m20"]))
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
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
