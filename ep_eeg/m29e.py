"""M29E: alpha 0, a seven-band bank, or one small lake per rhythm.

The alpha-0 and seven-band arms keep the three spatial lakes. The rhythm arm
gives each of the four bands its own lake of four neurons and a matched
quarter of a 16-neuron big lake.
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
from .m24e import C_SEED

BASELINE = 0.701388888888889
PROMOTE_AT = BASELINE + 0.015
SEVEN_AT = 0.710
CROWN_DIFF = 0.025
U = 1500
N_RHYTHM = 4
N_PER = 4
BANDS7 = ((4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 28.0), (28.0, 32.0))
M28 = {
    0: [0.6458333333333334, 0.4270833333333333, 0.7083333333333334, 0.5208333333333334,
        0.3854166666666667, 0.3854166666666667, 0.7708333333333334, 0.75, 0.71875],
    1: [0.6041666666666666, 0.4791666666666667, 0.6875, 0.3854166666666667, 0.3854166666666667,
        0.3958333333333333, 0.75, 0.7604166666666666, 0.7083333333333334],
    2: [0.6770833333333334, 0.3854166666666667, 0.7291666666666666, 0.4479166666666667, 0.375,
        0.3854166666666667, 0.7708333333333334, 0.7604166666666666, 0.7291666666666666],
}
ARM_A0 = "bsl_logpower_4band_alpha0_u1500"
ARM_7 = "bsl_carry_logpower_7band_4_32hz_u1500"
ARM_R = "bsl_carry_logpower_4band_rhythm_lakes_u1500"
ARMS = (ARM_A0, ARM_7, ARM_R)
OUT = D.ROOT / "receipts" / "M29E"


def _layout(n_sources):
    small0 = n_sources
    big0 = small0 + N_RHYTHM * N_PER
    out0 = big0 + N_RHYTHM * N_PER
    n = out0 + D.N_OUT
    small = np.arange(small0, big0).reshape(N_RHYTHM, N_PER)
    big = np.arange(big0, out0).reshape(N_RHYTHM, N_PER)
    out = np.arange(out0, n)
    return small, big, out, n


def build_rhythm(init_seed, eta=D.ETA):
    """Four rhythm lakes. Each band's 22 leads enter only that band's lake."""
    rng = np.random.default_rng(init_seed)
    ns = D.NL * N_RHYTHM
    owners = np.repeat(np.arange(N_RHYTHM), D.NL)
    small, big, out, n = _layout(ns)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(ns):
        posts = small[int(owners[s])]
        mag = rng.uniform(0.5, 1.5, size=len(posts))
        D._push(bucket, np.full(len(posts), s), posts, mag, "sense")
    for li in range(N_RHYTHM):
        nodes = small[li]
        for a in range(N_PER):
            for b in range(a + 1, N_PER):
                D._pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    D._bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(len(big_all)):
        for b in range(a + 1, len(big_all)):
            D._pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    D._bipartite(bucket, big_all, out, rng, "read")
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
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    for name, budget in D.BUDGET.items():
        if name == "joint":
            continue
        eff = D._scale(eff, pre, post, path == D.PATHS[name], lip, n, budget)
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


def bands_of(arm):
    if arm == ARM_7:
        return BANDS7
    if arm in (ARM_A0, ARM_R):
        return P.BANDS4
    raise ValueError(arm)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == ARM_R:
        g = build_rhythm(init)
    elif arm == ARM_7:
        g = P.build_bands(init, len(BANDS7))
    else:
        g = P.build_bands(init, 4)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = 0.0 if arm == ARM_A0 else F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m29"] = arm
    return g


def pack_for(data, arm):
    bands = bands_of(arm)
    raw_tr = P.logpower_raw(data["train"]["seg"], bands)
    raw_va = P.logpower_raw(data["val"]["seg"], bands)
    width = raw_tr.shape[-1]
    mean, std = P.fit_standardize(raw_tr.reshape(-1, width), width)
    return {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {"mean": mean, "std": std, "eps": L.EPS, "bands": [list(b) for b in bands]},
    }


def line_of(arm):
    return SEVEN_AT if arm == ARM_7 else PROMOTE_AT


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


def run_job(subject, arm, seed, U=U, kind="screen"):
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
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M29E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_small": int(g["small"].size), "n_big": int(g["big"].size),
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM29E\t{rec['arm']}\t"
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
    report = {"baseline": BASELINE, "line": PROMOTE_AT, "seven_line": SEVEN_AT, "promote": [], "arms": {}}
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
                            "big_lda": rec["probes"]["big"]["acc_val"],
                            "certified": certs[-1], "symmetry_gap": sym[-1]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= line_of(arm) and all(certs) and all(s == 0.0 for s in sym))
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - BASELINE,
                               "line": line_of(arm), "promote": promote, "details": details}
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
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        base = np.asarray(M28[seed], float)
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
                                   "versus_m28": _pack(got - base), "versus_c": _pack(got - cvec)}
    seed0 = out["seeds"].get("0") or {}
    versus = seed0.get("versus_m28") or {}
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
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
