"""M35F: Riemannian tangent covariances as the sensory drive of the lake graph.

This file does not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings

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
from .m32e import C_SEEDS, M28_SEEDS, M31_SEEDS

GAMMA = 0.05
FREE_CAP = 0.90
U = 500
GATE = 73.0 / 96.0
CROWN_DIFF = 0.025
SENSE_SEED_OFFSET = 17
ARM1 = "m35f_full22_mubeta_riemann_u500"
ARM2 = "m35f_motor13_4band_riemann_u500"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M35F"
BANDS_MU_BETA = ((8.0, 14.0), (14.0, 30.0))
BANDS_MOTOR4 = ((4.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 30.0))
# Central FC/C/CP with the lateral fringe FC3, FC4, C5, C6 removed.
MOTOR13 = (2, 3, 4, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)
DUAL = (
    (0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5, 0.4270833333333333,
     0.8125, 0.7916666666666666, 0.75),
    (0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333,
     0.375, 0.78125, 0.78125, 0.7083333333333334),
    (0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667,
     0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334),
)
M20C = (
    (0.7395833333333334, 0.4895833333333333, 0.7604166666666666, 0.40625, 0.625,
     0.3229166666666667, 0.875, 0.6979166666666666, 0.7604166666666666),
    (0.7291666666666666, 0.4895833333333333, 0.7708333333333334, 0.4166666666666667,
     0.6354166666666666, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666,
     0.7604166666666666),
    (0.7395833333333334, 0.4895833333333333, 0.75, 0.4375, 0.6458333333333334,
     0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666),
)


def n_upper(n):
    return n * (n + 1) // 2


def upper_vector(matrices):
    """Upper triangle, diagonal unchanged, off-diagonal times sqrt(2)."""
    mats = np.asarray(matrices, float)
    n = mats.shape[-1]
    ii, jj = np.triu_indices(n)
    scale = np.where(ii == jj, 1.0, np.sqrt(2.0))
    return mats[..., ii, jj] * scale


def shrink(cov, gamma=GAMMA):
    cov = np.asarray(cov, float)
    n = cov.shape[-1]
    trace = np.trace(cov, axis1=-2, axis2=-1)
    eye = np.eye(n)
    return (1.0 - gamma) * cov + gamma * (trace / n)[..., None, None] * eye


def _sym(matrices, fn, positive):
    values, vectors = np.linalg.eigh(np.asarray(matrices, float))
    if positive and np.any(values <= 0.0):
        raise RuntimeError("a covariance eigenvalue is not positive")
    scaled = vectors * fn(values)[..., None, :]
    return scaled @ np.swapaxes(vectors, -1, -2)


def sym_log(matrices):
    return _sym(matrices, np.log, True)


def sym_exp(matrices):
    return _sym(matrices, np.exp, False)


def sym_invsqrt(matrices):
    return _sym(matrices, lambda w: 1.0 / np.sqrt(w), True)


def tangent_from_covariances(train_cov, query_cov):
    """Log-Euclidean reference from ``train_cov``, affine-invariant log of ``query_cov``."""
    train_cov = np.asarray(train_cov, float)
    query_cov = np.asarray(query_cov, float)
    flat = train_cov.reshape(-1, train_cov.shape[-1], train_cov.shape[-1])
    mean_log = sym_log(flat).mean(axis=0)
    reference = sym_exp(mean_log)
    invsqrt = sym_invsqrt(reference)
    congruent = invsqrt @ query_cov @ invsqrt
    return upper_vector(sym_log(congruent))


def covariances_of(seg, channels, bands):
    """(n, 11, n_vec) is not returned here. One shrunk covariance per subwindow per band."""
    from eval.preprocess import subwindows
    seg = np.asarray(seg, float)
    chosen = list(channels)
    out = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))[:, :, chosen, :]
        sw = sw - sw.mean(axis=2, keepdims=True)
        cov = np.einsum("abct,abdt->abcd", sw, sw) / 124.0
        out.append(shrink(cov))
    return out


def tangent_features(train_seg, val_seg, channels, bands):
    train_c = covariances_of(train_seg, channels, bands)
    val_c = covariances_of(val_seg, channels, bands)
    train_parts, val_parts = [], []
    for tr, va in zip(train_c, val_c):
        flat_tr = tr.reshape(-1, tr.shape[-1], tr.shape[-1])
        flat_va = va.reshape(-1, va.shape[-1], va.shape[-1])
        train_parts.append(tangent_from_covariances(flat_tr, flat_tr).reshape(tr.shape[0], tr.shape[1], -1))
        val_parts.append(tangent_from_covariances(flat_tr, flat_va).reshape(va.shape[0], va.shape[1], -1))
    return np.concatenate(train_parts, axis=-1), np.concatenate(val_parts, axis=-1)


def lake_groups(channels, n_bands):
    lake = D.lake_of_channel()
    groups = []
    n = len(channels)
    for _band in range(n_bands):
        for i in range(n):
            for j in range(i, n):
                a = int(lake[channels[i]])
                b = int(lake[channels[j]])
                groups.append((a,) if a == b else tuple(sorted((a, b))))
    return groups


def arm_spec(arm):
    if arm == ARM1:
        return tuple(range(D.NL)), BANDS_MU_BETA
    if arm == ARM2:
        return MOTOR13, BANDS_MOTOR4
    raise ValueError(arm)


def build_graph(init_seed, n_sources, groups, eta=D.ETA):
    if len(groups) != n_sources:
        raise ValueError("each tangent source needs a lake group")
    src = D.build("spatial_hier", init_seed, eta=eta)
    shift = n_sources - D.NL
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    if np.any(pre[~sense] < D.NL) or np.any(post[~sense] < D.NL):
        raise RuntimeError("a hidden synapse touches a source")
    small, big, out, n = D.layout(n_sources)
    bucket = {"pre": [pre[~sense] + shift], "post": [post[~sense] + shift],
              "eff": [eff[~sense]], "path": [path[~sense]]}
    rng = np.random.default_rng(int(init_seed) + SENSE_SEED_OFFSET)
    for s, lakes in enumerate(groups):
        for li in lakes:
            posts = small[int(li)]
            mag = rng.uniform(0.5, 1.5, size=len(posts))
            D._push(bucket, np.full(len(posts), s), posts, mag, "sense")
    pre_n = np.concatenate(bucket["pre"])
    post_n = np.concatenate(bucket["post"])
    eff_n = np.concatenate(bucket["eff"])
    path_n = np.concatenate(bucket["path"])
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(n_sources), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    eff_n = D._scale(eff_n, pre_n, post_n, path_n == D.PATHS["sense"], lip, n, D.BUDGET["sense"])
    brain = cd.NeuralGraph(conn, model, efficacy=eff_n, bias=np.zeros(n), dense_limit=256)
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
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= n_sources) & (post_n >= n_sources), "ns": n_sources, "n": n,
        "small": small, "big": big, "out": out, "eta": float(eta), "pl": pl,
    }


def prepare_and_pack(data, subject, seed, arm):
    channels, bands = arm_spec(arm)
    raw_tr, raw_va = tangent_features(data["train"]["seg"], data["val"]["seg"], channels, bands)
    width = raw_tr.shape[-1]
    mean, std = P.fit_standardize(raw_tr.reshape(-1, width), width)
    packed = {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {
            "mean": mean, "std": std, "eps": L.EPS, "gamma": GAMMA,
            "bands": [list(b) for b in bands], "channels": list(channels),
        },
    }
    init = 21000 + 100 * int(subject) + int(seed)
    groups = lake_groups(channels, len(bands))
    g = build_graph(init, width, groups)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m35"] = arm
    return g, packed


def free_mass_max(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def run_job(subject, arm, seed, U=U, kind="screen"):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g, packed = prepare_and_pack(data, subject, seed, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=())
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = free_mass_max(g)
    rec = {
        "stage": "M35F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]), "standardize": standardize,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "free_mass_max": mass, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
    log(f"DONE acc={acc} mass={mass:.4g} gap={rec['symmetry_gap']:.3g} ns={g['ns']} -> {path}")
    return rec


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _ok(rec):
    if rec is None or rec.get("crashed") or "test" not in rec:
        return False
    if not rec.get("cert_init", {}).get("certified") or not rec.get("certified_end"):
        return False
    if abs(float(rec.get("symmetry_gap", 1.0))) > 1e-12:
        return False
    if float(rec.get("free_mass_max", 9.0)) > FREE_CAP + 1e-8:
        return False
    return True


def screen_decision():
    report = {"line": GATE, "promote": [], "arms": {}}
    scored = []
    for arm in ARMS:
        rows, ready = [], True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if not _ok(rec):
                ready = False
                rows.append({"subject": subject, "ok": False})
                break
            rows.append({"subject": subject, "acc": rec["test"]["acc"]})
        mean = None if not ready else float(np.mean([r["acc"] for r in rows]))
        promote = bool(ready and mean >= GATE)
        report["arms"][arm] = {"ready": ready, "mean": mean, "promote": promote, "details": rows}
        if promote:
            scored.append((mean, arm))
    scored.sort(reverse=True)
    report["promote"] = [arm for _mean, arm in scored]
    path = OUT / "screen_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        kind = "screen" if seed == 0 and subject in D.SCREEN else "confirm"
        rec = _load(arm, subject, seed, kind)
        if rec is None:
            rec = _load(arm, subject, seed, "confirm")
        if not _ok(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _pack(diff):
    from scipy.stats import wilcoxon
    d = np.asarray(diff, float)
    if np.allclose(d, 0.0):
        return {"mean": 0.0, "win": 0, "tie": int(d.size), "loss": 0, "p": 1.0}
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {
        "mean": float(d.mean()), "win": win, "tie": int(d.size) - win - loss, "loss": loss,
        "p": float(wilcoxon(d, alternative="two-sided").pvalue),
    }


def _rows(table, seed):
    return np.asarray(table[seed], float)


def _subject_means(table):
    return np.mean(np.stack([_rows(table, seed) for seed in (0, 1, 2)]), axis=0)


def paired(arm):
    tables = {
        "versus_dual": DUAL, "versus_m20c": M20C, "versus_m31e": M31_SEEDS, "versus_m28e": M28_SEEDS,
    }
    out = {"arm": arm, "seeds": {}}
    got_seeds = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        got_seeds.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            **{name: _pack(got - _rows(table, seed)) for name, table in tables.items()},
            "versus_c": _pack(got - np.asarray(C_SEEDS[seed], float)),
        }
    if len(got_seeds) == 3:
        subj = np.mean(np.stack(got_seeds), axis=0)
        versus = {name: _pack(subj - _subject_means(table)) for name, table in tables.items()}
        versus["versus_c"] = _pack(subj - np.mean(np.stack([np.asarray(v, float) for v in C_SEEDS]), axis=0))
        dual = versus["versus_dual"]
        out["subject_means"] = subj.tolist()
        out["three_seed_mean"] = float(subj.mean())
        out["subject_mean_tests"] = versus
        out["crown"] = bool(dual["mean"] >= CROWN_DIFF and dual["p"] < 0.05)
    path = OUT / f"paired_{arm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kind", default="screen")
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
    run_job(a.subject, a.arm, a.seed, kind=a.kind)


if __name__ == "__main__":
    main()
