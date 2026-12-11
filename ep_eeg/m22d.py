"""M22D: uncapped wide band lakes, and winner-take-all outlets. T session only.

Two arms. The free-to-free certificate stays the Lyapunov condition, cap 0.90.
Unidirectional sensory weights are not part of that certificate.
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path

import numpy as np

from . import m20d as D

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M22D"
ARMS = ("band_hier_wide_uncapped", "spatial_hier_wta_outlets")
SCREEN = D.SCREEN
N_PER = 16
N_LAKES = 3
WTA_PATH = 6
WTA_BUDGET = 0.27  # 0.63 readout + 0.27 inhibition = 0.90 on each outlet
SPATIAL_HIER_SCREEN = 0.5034722222222222
M20D_SCREEN_GAP = 0.09027777777777778
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
GAP_TARGET = M20D_SCREEN_GAP / 2.0
ACC_FLOOR = 0.4835
U_LONG = 1500
UNCAPPED = 1e12  # no scientific clip; finite so a receipt can store it


def promotes(mean_acc, mean_gap):
    by_acc = mean_acc >= ACC_PROMOTE - 1e-12
    by_gap = mean_gap <= GAP_TARGET + 1e-12 and mean_acc >= ACC_FLOOR - 1e-12
    return bool(by_acc or by_gap)


def _assemble(pre, post, eff, path, n, n_sources, small, big, out, owners, arm, eta):
    import cadence as cd
    from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = np.asarray(eff, float)[order], np.asarray(path)[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(n_sources), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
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
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": (pre >= n_sources) & (post >= n_sources), "ns": n_sources, "n": n,
        "small": small, "big": big, "out": out, "owners": owners, "arm": arm, "eta": float(eta),
        "pl": pl, "n_lakes": int(small.shape[0]), "n_per": int(small.shape[1]),
        "wta": arm == "spatial_hier_wta_outlets", "sense_cap": D.SENSE_CAP,
    }


def build_wide(init_seed, eta=D.ETA):
    """16 neurons per band, dense 48-to-4 readout, sensory cap not applied."""
    rng = np.random.default_rng(init_seed)
    owners = np.concatenate([np.full(D.NL, i, int) for i in range(N_LAKES)])
    n_sources = int(owners.shape[0])
    n_block = N_LAKES * N_PER
    small0 = n_sources
    big0 = small0 + n_block
    out0 = big0 + n_block
    n = out0 + D.N_OUT
    small = np.arange(small0, big0).reshape(N_LAKES, N_PER)
    big = np.arange(big0, out0).reshape(N_LAKES, N_PER)
    out = np.arange(out0, n)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(n_sources):
        posts = small[int(owners[s])]
        D._push(bucket, np.full(len(posts), s), posts, rng.uniform(0.5, 1.5, size=len(posts)), "sense")
    for li in range(N_LAKES):
        nodes = small[li]
        for a in range(N_PER):
            for b in range(a + 1, N_PER):
                D._pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    D._bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(n_block):
        for b in range(a + 1, n_block):
            D._pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    D._bipartite(bucket, big_all, out, rng, "read")
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    g = _assemble(pre, post, eff, path, n, n_sources, small, big, out, owners, "band_hier_wide_uncapped", eta)
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    for name, value in D.BUDGET.items():
        if name == "joint":
            continue
        eff = D._scale(eff, g["pre"], g["post"], g["path"] == D.PATHS[name], g["lip"], n, value)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.zeros(n))
    g["sense_cap"] = None
    return g


def build_wta(init_seed, eta=D.ETA):
    """M20D spatial_hier plus symmetric inhibitory edges among the four outlets."""
    base = D.build("spatial_hier", init_seed, eta=eta)
    out = np.asarray(base["out"], int)
    extra_pre, extra_post, extra_eff = [], [], []
    for i in range(D.N_OUT):
        for j in range(i + 1, D.N_OUT):
            extra_pre += [int(out[i]), int(out[j])]
            extra_post += [int(out[j]), int(out[i])]
            extra_eff += [-1.0, -1.0]
    pre = np.concatenate([base["pre"], np.asarray(extra_pre, np.int64)])
    post = np.concatenate([base["post"], np.asarray(extra_post, np.int64)])
    eff = np.concatenate([np.asarray(base["lr"].brain.efficacy, float), np.asarray(extra_eff, float)])
    path = np.concatenate([base["path"], np.full(len(extra_pre), WTA_PATH, np.int64)])
    g = _assemble(pre, post, eff, path, base["n"], base["ns"], base["small"], base["big"], base["out"],
                  base["owners"], "spatial_hier_wta_outlets", eta)
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    eff = D._scale(eff, g["pre"], g["post"], g["path"] == WTA_PATH, g["lip"], g["n"], WTA_BUDGET)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.zeros(g["n"]))
    g["sense_cap"] = D.SENSE_CAP
    return g


def build(arm, init_seed, eta=D.ETA):
    if arm == "band_hier_wide_uncapped":
        return build_wide(init_seed, eta)
    if arm == "spatial_hier_wta_outlets":
        return build_wta(init_seed, eta)
    raise ValueError(arm)


def constrain(g):
    """Keep WTA weights negative and outlet biases zero-sum. No-op without WTA."""
    if not g.get("wta"):
        return
    eff = np.array(g["lr"].brain.efficacy, float)
    bias = np.array(g["lr"].brain.bias, float)
    rev = np.asarray(g["lr"].reverse)
    m = np.flatnonzero(g["path"] == WTA_PATH)
    mag = 0.5 * (np.abs(eff[m]) + np.abs(eff[rev[m]]))
    eff[m] = -mag
    bias[g["out"]] -= bias[g["out"]].mean()
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=bias)


def pack(data, arm):
    spatial = arm == "spatial_hier_wta_outlets"
    out = {}
    for split, key in (("train", "train"), ("val", "val")):
        seg = np.asarray(data[key]["seg"], np.float64)
        out[split] = D.sensory(seg, spatial)
        out["y" + split] = np.asarray(data[key]["y"], int)
    return out


def train(g, packed, subject, seed, U, log=print, crash_s=2.0):
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = 0
    slow, curve = [], []
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    diag0 = D.diagnose(g, xb, yb)
    sense_cap = np.inf if g["sense_cap"] is None else g["sense_cap"]
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(D.drive_of(g, X[sl]), y[sl])
        except D.LearningPhaseError:
            refused += 1
        if D.project(g, sense_cap=sense_cap):
            projected += 1
        constrain(g)
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > crash_s or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} proj={projected} med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
            curve.append({"u": u + 1, "refused": refused, "t": time.time() - t0})
    diag1 = D.diagnose(g, xb, yb) if slow else None
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "curve": curve, "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1,
        "certified_end": bool(D.certificate(g).get("certified")), "free_mass_end": D.free_mass(g),
        "outlet_bias": np.asarray(g["lr"].brain.bias, float)[g["out"]].tolist(),
        "wta_max": None if not g.get("wta") else float(np.max(np.asarray(g["lr"].brain.efficacy, float)[g["path"] == WTA_PATH])),
    }


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm", "long"):
        p = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if p.is_file():
            return p
    return None


def run_job(subject, arm, seed, U, log=print):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = build(arm, init, eta=D.ETA)
    xtr, _ytr = D._flat(packed, "train")
    cap = np.inf if g["sense_cap"] is None else g["sense_cap"]
    sense_cond = D.condition_sensory(g, xtr, cap=cap)
    if g["sense_cap"] is None:
        sense_cond["sense_cap"] = None
    cert0 = D.certificate(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    tr = train(g, packed, subject, seed, U, log=log)
    te, te_feats, _ = D.evaluate_split(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, _ = D.evaluate_split(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M22D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "init_seed": init, "updates": tr["updates"],
        "config": {"n_per": g["n_per"], "n_lakes": g["n_lakes"], "wta_budget": WTA_BUDGET if g.get("wta") else None,
                   "sense_cap": g["sense_cap"], "read_budget": D.BUDGET["read"], "neurons": g["n"],
                   "sources": g["ns"], "synapses": int(g["conn"].synapses)},
        "cert_init": cert0, "sense_condition": sense_cond, "train": tr, "test": te,
        "train_score": {k: v for k, v in tr_sc.items() if k != "pred"},
        "probes": probed, "pred": pred, "y": packed["yval"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if int(U) == U_LONG:
        folder = "long"
    elif int(subject) in SCREEN and int(seed) == 0:
        folder = "screen"
    else:
        folder = "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} margin={te['margin_mean']:.4f} "
        f"rms={sense_cond['v_rms_median']:.4f} bigLDA={probed['big']['acc_val']:.4f} "
        f"product={tr['diag_final']['backward_gain_product'] if tr['diag_final'] else None}")
    return rec


def screen_rows(U=500):
    rows = {}
    for arm in ARMS:
        acc, gap, missing, rms = [], [], [], []
        for s in SCREEN:
            path = _existing(arm, s, 0, U)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            gap.append(rec["probes"]["big"]["acc_val"] - rec["test"]["acc"])
            rms.append(rec["sense_condition"]["v_rms_median"])
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean_acc, mean_gap = float(np.mean(acc)), float(np.mean(gap))
        rows[arm] = {"acc": acc, "gap": gap, "rms": rms, "mean": mean_acc, "mean_gap": mean_gap,
                     "promote": promotes(mean_acc, mean_gap),
                     "rms_ok": bool(min(rms) >= 0.95)}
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
        winners = [arm for arm, row in screen_rows(500).items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds, 500)
        return
    if a.long:
        decision = screen_rows(500)
        for arm, row in decision.items():
            if not row.get("promote"):
                continue
            _run_missing(arm, SCREEN, [0], U_LONG)
            climbed = []
            for s in SCREEN:
                path = _existing(arm, s, 0, U_LONG)
                if path is None:
                    break
                climbed.append(json.loads(path.read_text())["test"]["acc"])
            if len(climbed) != len(SCREEN):
                continue
            mean_long = float(np.mean(climbed))
            print(arm, "U1500", mean_long, "minus U500", mean_long - row["mean"], flush=True)
            if mean_long >= row["mean"] + 0.03 - 1e-12:
                _run_missing(arm, range(1, 10), [0], U_LONG)
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen, --confirm, or --long")
    run_job(a.subject, a.arm, a.seed, a.U, log=print)


if __name__ == "__main__":
    main()
