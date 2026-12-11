"""M21B: rhythm meso-lakes on the M38E Arm 1 graph, and a BNCI2014-004 benchmark.

IV-2a comparisons use T runs 0-3 and 4-5 only. BNCI2014-004 uses the T file
(sessions 1-3) for training and the E file (sessions 4-5) for validation.
This file does not request AxxE.mat.
"""
from __future__ import annotations
import argparse, json, os, time
from dataclasses import replace
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21e as E21
from . import m22e as F
from .m36e import RHO_CAP, _relearner, _scale_mask, paley_read_signs
from .m37e import DECAY, pack as pack_phasic

U = 1500
N_SRC = 128
N_BANDS = 8
N_SMALL = 4
N_MESO = 4
N_BIG = 12
N_OUT = 4
# 4-8 Hz and 32-36 Hz versus 8-32 Hz. Band index follows 4 + 4*k.
MU_BETA = (1, 2, 3, 4, 5, 6)
THETA_GAMMA = (0, 7)
BUDGET = {
    "local_s": 0.15,
    "bridge": 0.20,
    "local_b": 0.10,
    "meso_big": 0.20,
    "read": 0.40,
    "skip": 0.10,
    "wta": 0.30,
}
PATH = {"sense": 0, "local_s": 1, "bridge": 2, "local_b": 3, "read": 4, "meso_big": 7, "skip": 8, "wta": 6}
ARM = "m21b_meso_m38e_u1500"
ARM_EXT = "m21b_bnci2014_004_meso"
M38_MEAN = np.array([
    0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
    0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
    0.8159722222222222,
], float)
M37_MEAN = np.array([
    0.7534722222222222, 0.517361111111111, 0.8541666666666666, 0.5833333333333334,
    0.6944444444444443, 0.5034722222222222, 0.8715277777777778, 0.7881944444444443,
    0.826388888888889,
], float)
M38_GRAND = 0.7141203703703703
M37_GRAND = 0.7102623456790123
OUT = D.ROOT / "receipts" / "M21B"
EXT_ROOT = Path("/workspace/mne_data/MNE-bnci-data/004-2014")


def _push(bucket, pre, post, weight, path):
    pre = np.asarray(pre, np.int64).ravel()
    post = np.asarray(post, np.int64).ravel()
    weight = np.asarray(weight, float).ravel()
    bucket["pre"].append(pre)
    bucket["post"].append(post)
    bucket["eff"].append(weight)
    bucket["path"].append(np.full(pre.size, path, np.int64))


def _pair(bucket, a, b, weight, path):
    _push(bucket, [a, b], [b, a], [weight, weight], path)


def _all_pairs(bucket, nodes, path, rng):
    nodes = [int(i) for i in np.asarray(nodes, int).ravel()]
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            _pair(bucket, a, b, 1.0 if rng.random() < 0.5 else -1.0, path)


def _bipartite(bucket, left, right, path, rng, signs=None):
    left = [int(i) for i in np.asarray(left, int).ravel()]
    right = [int(i) for i in np.asarray(right, int).ravel()]
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if signs is None:
                w = 1.0 if rng.random() < 0.5 else -1.0
            else:
                w = float(signs[i, j])
            _pair(bucket, a, b, w, path)


def build_hierarchy(init_seed, n_src=N_SRC, n_out=N_OUT):
    """Eight band small-lakes, two rhythm meso-lakes, one global big lake."""
    if n_src % (2 * N_BANDS) != 0:
        raise ValueError("sources must split into tonic and phasic across 8 bands")
    rng = np.random.default_rng(init_seed)
    per = n_src // (2 * N_BANDS)
    tonic = n_src // 2
    ns = int(n_src)
    small = np.arange(ns, ns + N_BANDS * N_SMALL).reshape(N_BANDS, N_SMALL)
    meso0 = int(small.ravel()[-1]) + 1
    meso = np.arange(meso0, meso0 + 2 * N_MESO).reshape(2, N_MESO)
    big0 = int(meso.ravel()[-1]) + 1
    big = np.arange(big0, big0 + N_BIG).reshape(3, 4)
    out0 = int(big.ravel()[-1]) + 1
    out = np.arange(out0, out0 + n_out)
    n = int(out[-1]) + 1
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for b in range(N_BANDS):
        srcs = list(range(b * per, (b + 1) * per)) + list(range(tonic + b * per, tonic + (b + 1) * per))
        for s in srcs:
            half = small[b, :2] if s % 2 == 0 else small[b, 2:]
            mag = rng.uniform(0.5, 1.5, size=len(half))
            _push(bucket, np.full(len(half), s), half, mag, PATH["sense"])
        _all_pairs(bucket, small[b], PATH["local_s"], rng)
    for b in range(N_BANDS):
        which = 0 if b in MU_BETA else 1
        _bipartite(bucket, small[b], meso[which], PATH["bridge"], rng)
    for k in range(2):
        _all_pairs(bucket, meso[k], PATH["local_s"], rng)
    _all_pairs(bucket, big, PATH["local_b"], rng)
    _bipartite(bucket, meso.ravel(), big.ravel(), PATH["meso_big"], rng)
    signs = paley_read_signs()[:, :n_out]
    if signs.shape != (N_BIG, n_out):
        raise RuntimeError(f"Hadamard shape {signs.shape}")
    _bipartite(bucket, big.ravel(), out, PATH["read"], rng, signs=signs)
    _bipartite(bucket, meso.ravel(), out, PATH["skip"], rng)
    for i in range(n_out):
        for j in range(i + 1, n_out):
            _pair(bucket, int(out[i]), int(out[j]), -1.0, PATH["wta"])
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    # Scale after a temporary lipschitz from the same even/odd model the learner uses.
    from cadence.learning import evenodd_neuron_model
    lip0 = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5).lipschitz_per_neuron(n)
    for name, budget in BUDGET.items():
        eff = _scale_mask(eff, pre, post, path == PATH[name], lip0, n, budget)
    ff = (pre >= ns) & (post >= ns)
    inc = np.bincount(post, np.abs(eff) * lip0[pre] * ff, minlength=n)
    inc[:ns] = 0.0
    peak = float(inc.max())
    gscale = 1.0
    if peak > RHO_CAP:
        gscale = RHO_CAP / peak
        eff = np.where(ff, eff * gscale, eff)
    g = _relearner(ns, pre, post, eff, path, small, big, out, D.ETA, np.full(ns, -1, int))
    g["meso"] = meso
    g["band_of_small"] = np.arange(N_BANDS)
    g["global_scale"] = float(gscale)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["n_out"] = int(n_out)
    return g


def measure_init(seed=21000):
    g = build_hierarchy(seed)
    from .m36e import free_row_mass
    return {
        "certified": bool(E21.certificate_now(g).get("certified")),
        "symmetry": E21.symmetry_gap(g),
        "row_mass": free_row_mass(g),
        "global_scale": g["global_scale"],
        "n": int(g["n"]),
        "ns": int(g["ns"]),
        "n_small": int(g["small"].size),
        "n_meso": int(g["meso"].size),
        "n_big": int(g["big"].size),
    }


def _labels(n_out):
    return list(range(int(n_out)))


def evaluate(g, sources, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    n = len(y)
    big = g["big"].ravel()
    A = np.zeros((n * D.M.N_SUB, g["n"]))
    OK = np.zeros(n * D.M.N_SUB, bool)
    alpha = float(g["alpha"])
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(D.M.N_SUB):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = E21.equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * D.M.N_SUB + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    ok = OK.reshape(n, D.M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, D.M.N_SUB, g["n_out"])
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    sc["confusion"] = confusion_matrix(y, pred, labels=_labels(g["n_out"])).tolist()
    sc["pred"] = pred.tolist()
    sc["n_classes_pred"] = int(len(set(int(p) for p in pred)))
    return sc


def train(g, packed, subject, seed, U, log):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = 0
    slow, marks = [], []
    t0 = time.time()
    perm = None
    cache = np.zeros((len(X), len(g["big"].ravel())))
    for u in range(U):
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            if fresh is not None:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E21._cache_previous(cache, sl)
            drive = E21.carry_drive(g, X, sl, h)
            g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000, U) and len(slow) == u + 1:
            te = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"],
                          "settle_rate": te["settle_rate"], "rejected_trials": te.get("rejected_trials", 0)})
            log(f"u={u + 1} acc={te['acc']:.6f} k={te['kappa']:.6f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks,
        "certified_end": bool(E21.certificate_now(g).get("certified")),
    }


def run_iv2a(subject, seed, U=U):
    from .m36e import free_row_mass
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject, seed=seed: print(f"[{ARM} A{s:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    g = build_hierarchy(21000 + 100 * int(subject) + int(seed), N_SRC, N_OUT)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E21.certificate_now(g)
    sym0 = E21.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init failed rho={rho0} sym={sym0} cert={cert0.get('certified')}")
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    wpath = OUT / "weights" / f"{ARM}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float))
    rec = {
        "stage": "M21B", "arm": ARM, "protocol": "iv2a_T_runs_0_3_train_4_5_val",
        "subject": int(subject), "seed": int(seed), "U": int(U),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "global_scale": g["global_scale"], "sense_condition": sense,
        "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E21.symmetry_gap(g),
        "test": te, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
        "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compare_to": {"m37e_arm2": M37_GRAND, "m38e_arm1": M38_GRAND},
    }
    path = OUT / "iv2a" / f"{ARM}_A{subject:02d}_s{seed}_U{U}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    def _default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    path.write_text(json.dumps(rec, default=_default))
    acc = None if te is None else te["acc"]
    log(f"DONE acc={acc} rho0={rho0} -> {path}")
    return rec


def _epoch_session(sess, fs=250):
    """[3.0, 6.0) s after the trial index. Drop artifact==1. EEG only."""
    X = np.asarray(sess.X, np.float64)
    trial = np.asarray(sess.trial, int).ravel()
    y = np.asarray(sess.y, int).ravel() - 1
    art = np.asarray(sess.artifacts, int).ravel()
    start = int(round(3.0 * fs))
    length = int(round(3.0 * fs))
    xs, ys = [], []
    kept = dropped = 0
    for t0, lab, bad in zip(trial, y, art):
        if bad:
            dropped += 1
            continue
        a = int(t0) + start
        b = a + length
        if a < 0 or b > len(X):
            dropped += 1
            continue
        xs.append(X[a:b, :3].T)
        ys.append(int(lab))
        kept += 1
    if not xs:
        return np.zeros((0, 3, length)), np.zeros((0,), np.int64), kept, dropped
    return np.stack(xs, 0), np.asarray(ys, np.int64), kept, dropped


def load_004(subject):
    """T file is sessions 1-3. E file is sessions 4-5. No AxxE request."""
    from scipy.io import loadmat
    from moabb.datasets.bnci.base import BNCI_URL, data_path
    out = {}
    for tag, split in (("T", "train"), ("E", "val")):
        url = f"{BNCI_URL}004-2014/B{int(subject):02d}{tag}.mat"
        filename = data_path(url, path="/workspace/mne_data")[0]
        if "001-2014" in str(filename) or Path(filename).name.startswith("A"):
            raise RuntimeError(f"refusing a IV-2a file {filename}")
        mat = loadmat(filename, squeeze_me=True, struct_as_record=False)
        sessions = np.atleast_1d(mat["data"])
        xs, ys = [], []
        meta = []
        for i, sess in enumerate(sessions):
            x, y, kept, dropped = _epoch_session(sess)
            if len(y):
                xs.append(x)
                ys.append(y)
            meta.append({"session_in_file": i, "kept": kept, "dropped_artifact": dropped})
        if not xs:
            raise RuntimeError(f"subject {subject} {tag} has no trials")
        out[split] = {"seg": np.concatenate(xs, 0), "y": np.concatenate(ys, 0), "sessions": meta,
                      "file": Path(filename).name}
    return out


def pack_004(subject):
    """Eight-band CSP log-power plus a phasic copy. Fit on the T file only."""
    from mne.decoding import CSP
    from . import m20c as C20
    from .m37e import _train_standardize, phasic_of
    loaded = load_004(subject)
    seg_tr = loaded["train"]["seg"]
    ytr = loaded["train"]["y"]
    seg_va = loaded["val"]["seg"]
    filters = []
    for lo, hi in C20.BANDS8:
        x = D.bandpass(seg_tr, lo, hi)
        csp = CSP(n_components=2, reg=0.05, log=None, transform_into="csp_space")
        csp.fit(x, ytr)
        filters.append(np.asarray(csp.filters_, float)[:2].copy())
    filters = np.stack(filters, 0)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    rows = raw_tr.reshape(-1, raw_tr.shape[-1])
    mu0 = rows.mean(0)
    std = rows.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    mu = mu0.copy()

    def _walk(x, mu):
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = (x[i] - mu) / std
            mu = 0.95 * mu + 0.05 * x[i].mean(0)
        return out, mu

    ztr, mu = _walk(raw_tr, mu)
    zva, _ = _walk(raw_va, mu)
    ptr, pva, pmu, pstd = _train_standardize(phasic_of(ztr), phasic_of(zva))
    train = np.ascontiguousarray(np.concatenate([ztr, ptr], -1))
    val = np.ascontiguousarray(np.concatenate([zva, pva], -1))
    if train.shape[-1] != 32:
        raise RuntimeError(f"expected 32 sources, got {train.shape[-1]}")
    def _logvar(seg):
        cols = []
        for b, (lo, hi) in enumerate(C20.BANDS8):
            x = D.bandpass(seg, lo, hi)
            for k in range(2):
                proj = np.einsum("nct,c->nt", x, filters[b, k])
                cols.append(np.log(np.mean(proj * proj, axis=-1) + 1e-12))
        return np.stack(cols, 1)
    fbcsp = _shrink_lda(_logvar(seg_tr), ytr, _logvar(seg_va), loaded["val"]["y"])
    return {
        "train": train, "val": val, "ytrain": ytr, "yval": loaded["val"]["y"],
        "filters": filters, "files": {"train": loaded["train"]["file"], "val": loaded["val"]["file"]},
        "sessions": {"train": loaded["train"]["sessions"], "val": loaded["val"]["sessions"]},
        "phasic_mean": pmu, "phasic_std": pstd, "fbcsp": fbcsp,
    }


def _shrink_lda(xtr, ytr, xva, yva):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(xtr, ytr)
    pred = clf.predict(xva)
    return {"acc": float(accuracy_score(yva, pred)), "kappa": float(cohen_kappa_score(yva, pred)),
            "n": int(len(yva))}


def baselines_004(packed):
    """Trial-mean of the tonic log-power the EP sees, and classical log-variance FBCSP."""
    tonic = packed["train"].shape[-1] // 2
    tr = packed["train"][..., :tonic].mean(1)
    va = packed["val"][..., :tonic].mean(1)
    same = _shrink_lda(tr, packed["ytrain"], va, packed["yval"])
    return {"same_input_shrinkage_lda": same, "fbcsp_logvar_lda": packed["fbcsp"]}


def run_004(subject, seed=0, U=U):
    from .m36e import free_row_mass
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject: print(f"[{ARM_EXT} B{s:02d} s{seed}] {m}", flush=True)
    packed = pack_004(subject)
    base = baselines_004(packed)
    g = build_hierarchy(31000 + 100 * int(subject) + int(seed), n_src=32, n_out=2)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 32:
        raise RuntimeError(f"drive width {xtr.shape[1]}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E21.certificate_now(g)
    sym0 = E21.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init failed rho={rho0} sym={sym0}")
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    rec = {
        "stage": "M21B", "arm": ARM_EXT, "protocol": "bnci2014_004_Tfile_sessions_1to3_train_Efile_sessions_4to5_val",
        "dataset": "BNCI2014-004", "subject": int(subject), "seed": int(seed), "U": int(U),
        "files": packed["files"], "sessions": packed["sessions"],
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "baselines": base,
        "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "test": te,
        "e_seal": seal, "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = OUT / "bnci2014_004" / f"{ARM_EXT}_B{subject:02d}_s{seed}_U{U}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    def _default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    path.write_text(json.dumps(rec, default=_default))
    acc = None if te is None else te["acc"]
    log(f"DONE acc={acc} lda={base['same_input_shrinkage_lda']['acc']} -> {path}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure")
    c = sub.add_parser("iv2a")
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--U", type=int, default=U)
    e = sub.add_parser("bnci004")
    e.add_argument("--subject", type=int, required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--U", type=int, default=U)
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        print(json.dumps(measure_init(), indent=2))
        return
    if a.cmd == "bnci004":
        path = OUT / "bnci2014_004" / f"{ARM_EXT}_B{a.subject:02d}_s{a.seed}_U{a.U}.json"
        if path.is_file():
            print("exists", path.name, flush=True)
            return
        run_004(a.subject, a.seed, a.U)
        return
    path = OUT / "iv2a" / f"{ARM}_A{a.subject:02d}_s{a.seed}_U{a.U}.json"
    if path.is_file():
        print("exists", path.name, flush=True)
        return
    run_iv2a(a.subject, a.seed, a.U)


if __name__ == "__main__":
    main()
