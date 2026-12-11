"""M22B: flat M38E on BNCI2014-004, and a four-way small lake on IV-2a.

IV-2a uses T runs 0-3 and 4-5 only. BNCI2014-004 uses BxxT.mat for training
and BxxE.mat for validation. This file does not request an IV-2a E session.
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
from . import m21c as C21
from . import m21e as E21
from . import m22e as F
from .m36e import (
    HIDDEN_BUDGET, READ_BUDGET, RHO_CAP, WTA_BUDGET, _relearner, _scale_mask,
    free_row_mass, paley_read_signs,
)
from .m37e import DECAY, pack as pack_phasic, split_sensory

U = 1500
ARM_FLAT = "m22b_flat_m38e_bnci2014_004"
ARM_WIDE = "m22b_wide4_iv2a_u1500"
M38_GRAND = 0.7141203703703703
M37_GRAND = 0.7102623456790123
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
# M21B seed-0 baselines, frozen for the secondary comparison.
LDA_M21 = np.array([
    0.6885964912280702, 0.5224489795918368, 0.5739130434782609, 0.9511400651465798,
    0.9084249084249084, 0.7808764940239044, 0.7887931034482759, 0.9347826086956522,
    0.8285714285714286,
], float)
FBCSP_M21 = np.array([
    0.6754385964912281, 0.5020408163265306, 0.5608695652173913, 0.9218241042345277,
    0.8901098901098901, 0.7729083665338645, 0.7543103448275862, 0.8739130434782608,
    0.7591836734693878,
], float)
WIDE_BUDGET = {"local_s": 0.20, "bridge": 0.20, "local_b": HIDDEN_BUDGET, "read": READ_BUDGET, "wta": WTA_BUDGET}
OUT = D.ROOT / "receipts" / "M22B"


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _finish_graph(g):
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["n_out"] = int(len(g["out"]))
    return g


def restrict_outlets(g, n_out):
    out = np.asarray(g["out"], int)
    if n_out > len(out):
        raise RuntimeError("cannot add outlets")
    drop = set(int(i) for i in out[n_out:])
    keep = np.array([(int(a) not in drop and int(b) not in drop) for a, b in zip(g["pre"], g["post"])])
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return _relearner(
        g["ns"], g["pre"][keep], g["post"][keep], eff[keep], g["path"][keep],
        g["small"], g["big"], out[:n_out], g["eta"], g["owners"],
    )


def apply_wta_n(g, n_out, eta=D.ETA):
    """Same outlet rule as apply_wta, with the first n_out Paley columns."""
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
    signs = paley_read_signs()[:, :n_out]
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    if len(big) != 12 or len(out) != n_out or signs.shape != (12, n_out):
        raise RuntimeError(f"Hadamard {signs.shape} does not match big {len(big)} out {len(out)}")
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
    extra_eff = -np.ones(extra_pre.size)
    extra_path = np.full(extra_pre.size, 6, np.int64)
    pre = np.concatenate([pre, extra_pre])
    post = np.concatenate([post, extra_post])
    eff = np.concatenate([eff, extra_eff])
    path = np.concatenate([path, extra_path])
    built = _relearner(g["ns"], pre, post, eff, path, g["small"], g["big"], out, eta, g["owners"])
    wta = built["path"] == 6
    eff2 = _scale_mask(
        np.asarray(built["lr"].brain.efficacy, float), built["pre"], built["post"], wta,
        built["lip"], built["n"], WTA_BUDGET,
    )
    built["lr"].brain = built["lr"].brain.with_parameters(
        efficacy=eff2, bias=np.asarray(built["lr"].brain.bias, float)
    )
    return built


def build_flat(init_seed, n_src, n_out):
    """M38E Arm 1: even/odd small lakes, matched big lake, Paley readout, outlet WTA."""
    g = split_sensory(C21.build_sources(init_seed, n_src))
    if int(n_out) != 4:
        g = restrict_outlets(g, n_out)
    g = apply_wta_n(g, int(n_out))
    g["kind"] = "flat_m38e"
    return _finish_graph(g)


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


def build_wide(init_seed, n_src=128, n_out=4):
    """Three lakes of eight. Four columns: tonic/phasic by even/odd. No meso layer."""
    if n_src != 128 or n_out != 4:
        raise ValueError("the wide arm is the 128-source four-class graph")
    rng = np.random.default_rng(init_seed)
    ns = 128
    small = np.arange(ns, ns + 24).reshape(3, 8)
    big = np.arange(ns + 24, ns + 36).reshape(3, 4)
    out = np.arange(ns + 36, ns + 40)
    n = int(out[-1]) + 1
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    for s in range(ns):
        q = (0 if s < 64 else 2) + (s % 2)
        posts = small[:, 2 * q:2 * q + 2].ravel()
        _push(bucket, np.full(len(posts), s), posts, rng.uniform(0.5, 1.5, size=len(posts)), D.PATHS["sense"])
    for row in small:
        nodes = [int(i) for i in row]
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                _pair(bucket, a, b, 1.0 if rng.random() < 0.5 else -1.0, D.PATHS["local_s"])
    big_nodes = [int(i) for i in big.ravel()]
    for a in small.ravel():
        for b in big_nodes:
            _pair(bucket, int(a), int(b), 1.0, D.PATHS["bridge"])
    for i, a in enumerate(big_nodes):
        for b in big_nodes[i + 1:]:
            _pair(bucket, a, b, 1.0, D.PATHS["local_b"])
    signs = paley_read_signs()
    for i, a in enumerate(big_nodes):
        for j, b in enumerate(out):
            _pair(bucket, a, int(b), float(signs[i, j]), D.PATHS["read"])
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            _pair(bucket, int(a), int(b), -1.0, 6)
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    from cadence.learning import evenodd_neuron_model
    lip = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5).lipschitz_per_neuron(n)
    for name, budget in WIDE_BUDGET.items():
        mask = path == (6 if name == "wta" else D.PATHS[name])
        eff = _scale_mask(eff, pre, post, mask, lip, n, budget)
    g = _relearner(ns, pre, post, eff, path, small, big, out, D.ETA, np.full(ns, -1, int))
    g["kind"] = "wide4"
    return _finish_graph(g)


def measure():
    flat = build_flat(31000, 32, 2)
    wide = build_wide(21000)
    def snap(g):
        cert = E21.certificate_now(g)
        return {
            "certified": bool(cert.get("certified")),
            "symmetry": E21.symmetry_gap(g),
            "row_mass": free_row_mass(g),
            "n": int(g["n"]), "ns": int(g["ns"]),
            "n_small": int(np.asarray(g["small"]).size),
            "n_big": int(np.asarray(g["big"]).size),
            "n_out": int(len(g["out"])),
        }
    return {"flat32": snap(flat), "wide128": snap(wide)}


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
    labels = list(range(g["n_out"]))
    out_act = A[:, g["out"]].reshape(n, D.M.N_SUB, g["n_out"])
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    sc["confusion"] = confusion_matrix(y, pred, labels=labels).tolist()
    sc["pred"] = [int(p) for p in pred]
    feats = {
        "source": D.trial_mean(A[:, :g["ns"]].reshape(n, D.M.N_SUB, g["ns"]), ok),
        "small": D.trial_mean(A[:, g["small"].ravel()].reshape(n, D.M.N_SUB, g["small"].size), ok),
        "big": D.trial_mean(A[:, big].reshape(n, D.M.N_SUB, len(big)), ok),
        "outlet": D.trial_mean(out_act, ok),
    }
    return sc, feats


def probes(g, packed):
    _, tr = evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    _, te = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    return D.probes(tr, packed["ytrain"], te, packed["yval"])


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
            te, _ = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
            log(f"u={u + 1} acc={te['acc']:.6f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E21.certificate_now(g).get("certified")),
    }


def _check_init(g):
    cert = E21.certificate_now(g)
    sym = E21.symmetry_gap(g)
    rho = free_row_mass(g)
    if not cert.get("certified") or sym != 0.0 or rho > RHO_CAP + 1e-8:
        raise RuntimeError(f"init failed rho={rho} sym={sym} cert={cert.get('certified')}")
    return cert, sym, rho


def _epoch_session(sess, fs=250):
    X = np.asarray(sess.X, np.float64)
    trial = np.asarray(sess.trial, int).ravel()
    y = np.asarray(sess.y, int).ravel() - 1
    art = np.asarray(sess.artifacts, int).ravel()
    start = int(round(3.0 * fs))
    length = int(round(3.0 * fs))
    xs, ys, kept, dropped = [], [], 0, 0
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
    from scipy.io import loadmat
    from moabb.datasets.bnci.base import BNCI_URL, data_path
    out = {}
    for tag, split in (("T", "train"), ("E", "val")):
        url = f"{BNCI_URL}004-2014/B{int(subject):02d}{tag}.mat"
        filename = data_path(url, path="/workspace/mne_data")[0]
        if "001-2014" in str(filename) or Path(filename).name.startswith("A"):
            raise RuntimeError(f"refusing {filename}")
        mat = loadmat(filename, squeeze_me=True, struct_as_record=False)
        xs, ys, meta = [], [], []
        for i, sess in enumerate(np.atleast_1d(mat["data"])):
            x, y, kept, dropped = _epoch_session(sess)
            if len(y):
                xs.append(x)
                ys.append(y)
            meta.append({"session_in_file": int(i), "kept": int(kept), "dropped_artifact": int(dropped)})
        if not xs:
            raise RuntimeError(f"subject {subject} {tag} is empty")
        out[split] = {"seg": np.concatenate(xs, 0), "y": np.concatenate(ys, 0), "sessions": meta,
                      "file": Path(filename).name}
    return out


def _shrink_lda(xtr, ytr, xva, yva):
    return D.lda_probe(xtr, ytr, xva, yva)


def pack_004(subject):
    from mne.decoding import CSP
    from . import m20c as C20
    from .m37e import _train_standardize, phasic_of
    loaded = load_004(subject)
    seg_tr, ytr = loaded["train"]["seg"], loaded["train"]["y"]
    seg_va, yva = loaded["val"]["seg"], loaded["val"]["y"]
    filters = []
    for lo, hi in C20.BANDS8:
        csp = CSP(n_components=2, reg=0.05, log=None, transform_into="csp_space")
        csp.fit(D.bandpass(seg_tr, lo, hi), ytr)
        filters.append(np.asarray(csp.filters_, float)[:2].copy())
    filters = np.stack(filters, 0)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    rows = raw_tr.reshape(-1, raw_tr.shape[-1])
    std = rows.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    mu = rows.mean(0).copy()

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
        raise RuntimeError(f"width {train.shape[-1]}")

    def _logvar(seg):
        cols = []
        for b, (lo, hi) in enumerate(C20.BANDS8):
            x = D.bandpass(seg, lo, hi)
            for k in range(2):
                proj = np.einsum("nct,c->nt", x, filters[b, k])
                cols.append(np.log(np.mean(proj * proj, axis=-1) + 1e-12))
        return np.stack(cols, 1)

    tonic = train.shape[-1] // 2
    lda = _shrink_lda(train[..., :tonic].mean(1), ytr, val[..., :tonic].mean(1), yva)
    fbcsp = _shrink_lda(_logvar(seg_tr), ytr, _logvar(seg_va), yva)
    return {
        "train": train, "val": val, "ytrain": ytr, "yval": yva, "filters": filters,
        "files": {"train": loaded["train"]["file"], "val": loaded["val"]["file"]},
        "sessions": {"train": loaded["train"]["sessions"], "val": loaded["val"]["sessions"]},
        "phasic_mean": pmu, "phasic_std": pstd,
        "baselines": {"same_input_shrinkage_lda": lda, "fbcsp_logvar_lda": fbcsp},
    }


def _write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, default=_json_default))


def run_flat(subject, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_FLAT} B{s:02d} s{seed}] {m}", flush=True)
    packed = pack_004(subject)
    g = build_flat(31000 + 100 * int(subject) + int(seed), 32, 2)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 32 or g["n_out"] != 2 or g["small"].shape != (3, 4):
        raise RuntimeError("flat graph does not match the preregistration")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _check_init(g)
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])[0]
    layer = None if tr["crashed"] else probes(g, packed)
    rec = {
        "stage": "M22B", "arm": ARM_FLAT, "subject": int(subject), "seed": int(seed), "U": int(U),
        "protocol": "bnci2014_004_Tfile_sessions_1to3_train_Efile_sessions_4to5_val",
        "files": packed["files"], "sessions": packed["sessions"], "baselines": packed["baselines"],
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense,
        "train": tr, "test": te, "layer_lda": layer, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E21.symmetry_gap(g),
        "e_seal": seal, "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = OUT / "bnci2014_004" / f"{ARM_FLAT}_B{subject:02d}_s{seed}_U{U}.json"
    _write(path, rec)
    log(f"DONE acc={None if te is None else te['acc']} -> {path}")
    return rec


def run_wide(subject, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_WIDE} A{s:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    g = build_wide(21000 + 100 * int(subject) + int(seed))
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128 or g["small"].shape != (3, 8) or g["n_out"] != 4:
        raise RuntimeError("wide graph does not match the preregistration")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _check_init(g)
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])[0]
    layer = None if tr["crashed"] else probes(g, packed)
    rec = {
        "stage": "M22B", "arm": ARM_WIDE, "subject": int(subject), "seed": int(seed), "U": int(U),
        "protocol": "iv2a_T_runs_0_3_train_4_5_val",
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense,
        "train": tr, "test": te, "layer_lda": layer, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E21.symmetry_gap(g),
        "e_seal": seal, "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compare_to": {"m38e_arm1": M38_GRAND, "m37e_arm2": M37_GRAND},
    }
    path = OUT / "iv2a" / f"{ARM_WIDE}_A{subject:02d}_s{seed}_U{U}.json"
    _write(path, rec)
    log(f"DONE acc={None if te is None else te['acc']} -> {path}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure")
    f = sub.add_parser("flat004")
    f.add_argument("--subject", type=int, required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--U", type=int, default=U)
    w = sub.add_parser("wide")
    w.add_argument("--subject", type=int, required=True)
    w.add_argument("--seed", type=int, required=True)
    w.add_argument("--U", type=int, default=U)
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        print(json.dumps(measure(), indent=2))
        return
    if a.cmd == "flat004":
        path = OUT / "bnci2014_004" / f"{ARM_FLAT}_B{a.subject:02d}_s{a.seed}_U{a.U}.json"
        if path.is_file():
            print("exists", path.name, flush=True)
            return
        run_flat(a.subject, a.seed, a.U)
        return
    path = OUT / "iv2a" / f"{ARM_WIDE}_A{a.subject:02d}_s{a.seed}_U{a.U}.json"
    if path.is_file():
        print("exists", path.name, flush=True)
        return
    run_wide(a.subject, a.seed, a.U)


if __name__ == "__main__":
    main()
