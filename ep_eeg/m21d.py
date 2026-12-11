"""M21D: class-private readout, wider band lakes, and a region-by-band hybrid.

The energy is the M20D hierarchical energy. What changes is the support of R,
and, on two arms, how many neurons sit in each small lake. T session only.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np

from . import m20d as D

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M21D"
N_OUT = D.N_OUT
READ_BUDGET = 0.50
N_PER = {"spatial_hier_private": 4, "band_hier_wide_private": 16, "spatial_band_hybrid_private": 4}
# 16 is the wider of the two widths named before any run. 12 is not a second arm.
WIDE = 16
ARMS = ("spatial_hier_private", "band_hier_wide_private", "spatial_band_hybrid_private")
SCREEN = D.SCREEN
# M20D spatial_hier, seed 0, U=500. Screen mean and the mean of (big-lake LDA - argmax).
SPATIAL_HIER_SCREEN = 0.5034722222222222
M20D_SCREEN_GAP = 0.09027777777777778
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
GAP_TARGET = M20D_SCREEN_GAP / 2.0
ACC_FLOOR = SPATIAL_HIER_SCREEN - 0.02
U_LONG = 1500
# Same seeds as M20D so spatial_hier_private shares every draw up to the readout.
INIT_BASE = 21000
TRAIN_BASE = 24000


def kind_of(arm):
    if arm == "spatial_hier_private":
        return "spatial"
    if arm == "band_hier_wide_private":
        return "band"
    if arm == "spatial_band_hybrid_private":
        return "hybrid"
    raise ValueError(arm)


def n_lakes_of(arm):
    return 9 if kind_of(arm) == "hybrid" else 3


def owners_of(arm):
    kind = kind_of(arm)
    if kind == "spatial":
        return D.lake_of_channel()
    if kind == "band":
        return np.concatenate([np.full(D.NL, i, int) for i in range(3)])
    region = D.lake_of_channel()
    owners = np.empty(D.NL * 3, int)
    for band in range(3):
        for ch in range(D.NL):
            owners[band * D.NL + ch] = int(region[ch]) * 3 + band
    return owners


def _private_read(bucket, big, out, rng):
    """Outlet c is reciprocal only with big[lake, c], one neuron from each lake."""
    big = np.asarray(big, int)
    out = np.asarray(out, int)
    n_lakes, n_per = big.shape
    if n_per < len(out):
        raise RuntimeError("a lake needs one neuron per outlet")
    for c, outlet in enumerate(out):
        for lake in range(n_lakes):
            sign = 1.0 if rng.random() < 0.5 else -1.0
            D._pair(bucket, int(big[lake, c]), int(outlet), sign, "read")


def build(arm, init_seed, eta=D.ETA):
    rng = np.random.default_rng(init_seed)
    n_lakes = n_lakes_of(arm)
    n_per = N_PER[arm]
    owners = owners_of(arm)
    n_sources = int(owners.shape[0])
    n_free_block = n_lakes * n_per
    small0 = n_sources
    big0 = small0 + n_free_block
    out0 = big0 + n_free_block
    n = out0 + N_OUT
    small = np.arange(small0, big0).reshape(n_lakes, n_per)
    big = np.arange(big0, out0).reshape(n_lakes, n_per)
    out = np.arange(out0, n)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(n_sources):
        posts = small[int(owners[s])]
        mag = rng.uniform(0.5, 1.5, size=len(posts))
        D._push(bucket, np.full(len(posts), s), posts, mag, "sense")
    for li in range(n_lakes):
        nodes = small[li]
        for a in range(n_per):
            for b in range(a + 1, n_per):
                D._pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    D._bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(n_free_block):
        for b in range(a + 1, n_free_block):
            D._pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    _private_read(bucket, big, out, rng)
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    import cadence as cd
    from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model
    import warnings
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(n_sources), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    budget = dict(D.BUDGET)
    budget["read"] = READ_BUDGET
    for name, value in budget.items():
        if name == "joint":
            continue
        eff = D._scale(eff, pre, post, path == D.PATHS[name], lip, n, value)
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
        "out": out, "owners": owners, "arm": arm, "eta": float(eta), "pl": pl,
        "n_lakes": n_lakes, "n_per": n_per,
    }


def pack(data, arm):
    spatial = kind_of(arm) == "spatial"
    out = {}
    for split, key in (("train", "train"), ("val", "val")):
        seg = np.asarray(data[key]["seg"], np.float64)
        out[split] = D.sensory(seg, spatial)
        out["y" + split] = np.asarray(data[key]["y"], int)
    return out


def promotes(mean_acc, mean_gap):
    """mean_gap is the mean of (big-lake LDA - argmax) on the screen subjects."""
    by_acc = mean_acc >= ACC_PROMOTE - 1e-12
    by_gap = mean_gap <= GAP_TARGET + 1e-12 and mean_acc >= ACC_FLOOR - 1e-12
    return bool(by_acc or by_gap)


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm", "long"):
        p = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if p.is_file():
            return p
    return None


def run_job(subject, arm, seed, U, log=print):
    import hashlib
    import time
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    init = INIT_BASE + 100 * int(subject) + int(seed)
    g = build(arm, init, eta=D.ETA)
    xtr, _ytr = D._flat(packed, "train")
    sense_cond = D.condition_sensory(g, xtr)
    cert0 = D.certificate(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    tr = D.train(g, packed, subject, seed, U, log=log)
    te, te_feats, _ = D.evaluate_split(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, _ = D.evaluate_split(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M21D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "init_seed": init, "updates": tr["updates"],
        "config": {
            "beta": D.BETA, "temp": D.TEMP, "tol": D.TOL, "read_budget": READ_BUDGET,
            "n_per": g["n_per"], "n_lakes": g["n_lakes"], "n_big": int(g["big"].size),
            "neurons": g["n"], "sources": g["ns"], "synapses": int(g["conn"].synapses),
            "kind": kind_of(arm), "free_cap": D.FREE_CAP,
        },
        "cert_init": cert0, "sense_condition": sense_cond, "train": tr, "test": te,
        "train_score": {k: v for k, v in tr_sc.items() if k != "pred"},
        "probes": probed, "pred": pred, "y": packed["yval"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if int(U) == U_LONG:
        folder = "long"
    elif int(subject) in SCREEN and int(seed) == 0:
        folder = "screen"
    else:
        folder = "confirm"
    out = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(out, rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} settle={te['settle_rate']:.3f} "
        f"rej={te['rejected_trials']} margin={te['margin_mean']:.4f} "
        f"bigLDA={probed['big']['acc_val']:.4f} product={tr['diag_final']['backward_gain_product'] if tr['diag_final'] else None}")
    return rec


def screen_rows(U=500):
    rows = {}
    for arm in ARMS:
        acc, gap, missing = [], [], []
        for s in SCREEN:
            path = _existing(arm, s, 0, U)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            gap.append(rec["probes"]["big"]["acc_val"] - rec["test"]["acc"])
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean_acc = float(np.mean(acc))
        mean_gap = float(np.mean(gap))
        rows[arm] = {
            "acc": acc, "gap": gap, "mean": mean_acc, "mean_gap": mean_gap,
            "promote": promotes(mean_acc, mean_gap),
            "by_acc": bool(mean_acc >= ACC_PROMOTE - 1e-12),
            "by_gap": bool(mean_gap <= GAP_TARGET + 1e-12 and mean_acc >= ACC_FLOOR - 1e-12),
        }
    return rows


def _run_missing(arm, subjects, seeds, U):
    for seed in seeds:
        for subject in subjects:
            if _existing(arm, subject, seed, U):
                print("exists", arm, subject, seed, U, flush=True)
                continue
            run_job(subject, arm, seed, U, log=lambda m, arm=arm, s=subject, seed=seed, U=U: print(
                f"[{arm} A{s:02d} s{seed} U{U}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in ARMS:
            _run_missing(arm, SCREEN, [0], a.U)
        print(json.dumps(screen_rows(a.U), indent=2), flush=True)
        return
    if a.confirm:
        decision = screen_rows(500)
        winners = [arm for arm, row in decision.items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds, 500)
        return
    if a.long:
        decision = screen_rows(500)
        winners = [arm for arm, row in decision.items() if row.get("promote")]
        print("long winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, SCREEN, [0], U_LONG)
            climbed = []
            base = decision[arm]["mean"]
            for s in SCREEN:
                path = _existing(arm, s, 0, U_LONG)
                if path is None:
                    break
                climbed.append(json.loads(path.read_text())["test"]["acc"])
            if len(climbed) != len(SCREEN):
                continue
            mean_long = float(np.mean(climbed))
            print(arm, "U1500 screen", mean_long, "minus U500", mean_long - base, flush=True)
            if mean_long >= base + 0.03 - 1e-12:
                _run_missing(arm, range(1, 10), [0], U_LONG)
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen, --confirm, or --long")
    run_job(a.subject, a.arm, a.seed, a.U, log=print)


if __name__ == "__main__":
    main()
