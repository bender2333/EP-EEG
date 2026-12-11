"""M32D: run the four-band model to 3000 updates, or widen the seven-band lakes.

T session only. No learnable spatial filter. Arm 1 is the certified four-band
loop continued past 1500. Arm 2 keeps the seven bands and gives each small
lake and each big-lake group eight neurons instead of four.
"""
from __future__ import annotations
import argparse, hashlib, json, time, warnings

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m27e as P
from . import m28e as E4
from . import m29e as S

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M32D"
M28E_SCREEN = 0.701388888888889
M29E_SCREEN = 0.7291666666666666
ARM1_LINE = M28E_SCREEN + 0.015
ARM2_LINE = M29E_SCREEN + 0.010
ARM1 = "m32d_m28e_4band_u3000"
ARM2 = "m32d_m29e_7band_2x_width_u1500"
N_PER = 8
REPRO = {
    500: {1: 0.5520833333333334, 3: 0.6770833333333334, 8: 0.6979166666666666},
    1000: {1: 0.6145833333333334, 3: 0.65625, 8: 0.7291666666666666},
    1500: {1: 0.6458333333333334, 3: 0.7083333333333334, 8: 0.75},
}


def promotes(mean_acc, line, certified=True, crashed=False, symmetry=None, repro=True):
    sym_ok = bool(symmetry) and all(s == 0.0 for s in symmetry)
    return bool(mean_acc >= line - 1e-12 and certified and not crashed and sym_ok and repro)


def _layout(n_sources, n_per):
    small0 = n_sources
    big0 = small0 + D.N_LAKES * n_per
    out0 = big0 + D.N_LAKES * n_per
    n = out0 + D.N_OUT
    small = np.arange(small0, big0).reshape(D.N_LAKES, n_per)
    big = np.arange(big0, out0).reshape(D.N_LAKES, n_per)
    out = np.arange(out0, n)
    return small, big, out, n


def _finish_graph(bucket, small, big, out, n, ns, owners, eta):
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


def build_wide_base(init_seed, n_per=N_PER, eta=D.ETA):
    """spatial_hier rules with n_per neurons in each small lake and big-lake group."""
    rng = np.random.default_rng(init_seed)
    ns = D.NL
    owners = D.lake_of_channel()
    small, big, out, n = _layout(ns, n_per)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(ns):
        posts = small[int(owners[s])]
        mag = rng.uniform(0.5, 1.5, size=len(posts))
        D._push(bucket, np.full(len(posts), s), posts, mag, "sense")
    for li in range(D.N_LAKES):
        nodes = small[li]
        for a in range(n_per):
            for b in range(a + 1, n_per):
                D._pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    D._bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(len(big_all)):
        for b in range(a + 1, len(big_all)):
            D._pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    D._bipartite(bucket, big_all, out, rng, "read")
    return _finish_graph(bucket, small, big, out, n, ns, owners, eta)


def build_wide_bands(init_seed, n_bands, n_per=N_PER, eta=D.ETA):
    """Duplicate the wide sensory map once per band. Free synapses stay one copy."""
    src = build_wide_base(init_seed, n_per=n_per, eta=eta)
    shift = D.NL * (n_bands - 1)
    ns = D.NL * n_bands
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    pieces_pre = [pre[~sense] + shift]
    pieces_post = [post[~sense] + shift]
    pieces_eff = [eff[~sense]]
    pieces_path = [path[~sense]]
    for b in range(n_bands):
        pieces_pre.append(pre[sense] + b * D.NL)
        pieces_post.append(post[sense] + shift)
        pieces_eff.append(eff[sense])
        pieces_path.append(path[sense])
    pre_n = np.concatenate(pieces_pre)
    post_n = np.concatenate(pieces_post)
    eff_n = np.concatenate(pieces_eff)
    path_n = np.concatenate(pieces_path)
    small, big, out, n = _layout(ns, n_per)
    if not np.array_equal(small, src["small"] + shift):
        raise RuntimeError("lake indices did not shift by the extra sources")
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
    owners = np.concatenate([D.lake_of_channel() for _ in range(n_bands)])
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def _rich(g, packed, subject, u):
    te, te_feats, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, _, _ = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    return {
        "u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
        "confusion": te["confusion"], "margin_mean": te["margin_mean"],
        "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
        "big": probed["big"]["acc_val"],
    }


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if path.is_file():
            return path
    return None


def run_arm1(subject, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = E4.pack_for(data, E4.ARM_4)
    g = E4.prepare(subject, seed, E4.ARM_4)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    tr = P.train_long(g, packed, subject, seed, 3000, log=log,
                      checkpoints=(500, 1000, 1500, 2000, 2500), checkpoint_fn=_rich)
    return _save(ARM1, subject, seed, 3000, g, packed, sense, cert0, tr, t0, seal, log, repro=True)


def run_arm2(subject, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = build_wide_bands(21000 + 100 * int(subject) + int(seed), len(S.BANDS7))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    raw_tr = P.logpower_raw(data["train"]["seg"], S.BANDS7)
    raw_va = P.logpower_raw(data["val"]["seg"], S.BANDS7)
    from . import m26e as L
    mean, std = P.fit_standardize(raw_tr.reshape(-1, raw_tr.shape[-1]), raw_tr.shape[-1])
    packed = {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
    }
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    tr = P.train_long(g, packed, subject, seed, 1500, log=log,
                      checkpoints=(500, 1000), checkpoint_fn=_rich)
    return _save(ARM2, subject, seed, 1500, g, packed, sense, cert0, tr, t0, seal, log, repro=False)


def _save(arm, subject, seed, U, g, packed, sense, cert0, tr, t0, seal, log, repro):
    from ep_eeg.m13_common import env_info, write_receipt
    te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    got = {row["u"]: row["acc"] for row in tr["checkpoints"]}
    repro_ok = True
    if repro and int(seed) == 0 and int(subject) in REPRO[500]:
        repro_ok = all(u in got and abs(got[u] - REPRO[u][int(subject)]) <= 1e-9 for u in (500, 1000, 1500))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M32D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "repro_ok": bool(repro_ok), "n_small": int(g["small"].shape[1]),
        "n_big": int(g["big"].size), "ns": int(g["ns"]),
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # final point is also a trajectory sample
    rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [_rich(g, packed, subject, U)]
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} repro={repro_ok} sym={rec['symmetry_gap']} "
        f"bigLDA={probed['big']['acc_val']:.4f}")
    return rec


def screen_rows():
    spec = {ARM1: (3000, ARM1_LINE, True), ARM2: (1500, ARM2_LINE, False)}
    rows = {}
    for arm, (U, line, need_repro) in spec.items():
        acc, certs, crashes, syms, repros, missing = [], [], [], [], [], []
        for s in D.SCREEN:
            path = _existing(arm, s, 0, U)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]) and bool(rec["cert_init"]["certified"]))
            crashes.append(bool(rec["train"]["crashed"]))
            syms.append(rec.get("symmetry_gap"))
            repros.append(bool(rec.get("repro_ok", True)))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        repro = all(repros) if need_repro else True
        rows[arm] = {"acc": acc, "mean": mean, "certified": ok, "repro_ok": repro, "symmetry": syms,
                     "promote": promotes(mean, line, ok, False, syms, repro)}
    return rows


def _run(which, subjects, seeds):
    fn = run_arm1 if which == ARM1 else run_arm2
    U = 3000 if which == ARM1 else 1500
    for seed in seeds:
        for subject in subjects:
            if _existing(which, subject, seed, U):
                print("exists", which, subject, seed, flush=True)
                continue
            fn(subject, seed, log=lambda m, which=which, s=subject, seed=seed: print(
                f"[{which} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in (ARM1, ARM2):
            _run(arm, D.SCREEN, [0])
        print(json.dumps(screen_rows(), indent=2), flush=True)
        return
    if a.confirm:
        rows = screen_rows()
        winners = [arm for arm, row in rows.items() if row.get("promote")]
        if ARM2 in winners:
            winners = [ARM2] + [arm for arm in winners if arm != ARM2]
        print("winners", winners, flush=True)
        for arm in winners:
            _run(arm, range(1, 10), a.seeds)
        return
    ap.error("--screen or --confirm")


if __name__ == "__main__":
    main()
