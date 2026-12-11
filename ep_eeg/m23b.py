"""M23B: adjacent-band bridges on the M38E graph, and Cho2017.

IV-2a uses T runs 0-3 and 4-5 only. Cho2017 is a separate corpus.
This file does not request an IV-2a E session.
"""
from __future__ import annotations
import argparse, json, os, time
from dataclasses import replace
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E21
from . import m22e as F
from .m35e import NEIGHBORS, GAMMA, laplacian
from .m36e import (
    HIDDEN_BUDGET, READ_BUDGET, RHO_CAP, WTA_BUDGET, _relearner, _scale_mask,
    apply_wta, free_row_mass, paley_read_signs,
)
from .m37e import DECAY, pack as pack_phasic, split_sensory

U = 1500
ARM_BRIDGE = "m23b_adjacent_band_bridges_u1500"
ARM_CHO = "m23b_cho2017_flat_m38e"
CHO_SUBJECTS = tuple(range(1, 21))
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
# New pathways only. The M38E edges keep the budgets they already have.
BAND_BUDGET = {"band_local": 0.05, "adjacent": 0.05, "band_big": 0.10}
PATH_BAND = {"band_local": 9, "adjacent": 10, "band_big": 11}
CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4",
    "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
CHO_NAMES = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
    "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2",
    "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4",
    "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
)
OUT = D.ROOT / "receipts" / "M23B"


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _finish(g):
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["n_out"] = int(len(np.asarray(g["out"])))
    return g


def _push(parts, pre, post, weight, path):
    pre = np.asarray(pre, np.int64).ravel()
    post = np.asarray(post, np.int64).ravel()
    weight = np.asarray(weight, float).ravel()
    parts.append((pre, post, weight, np.full(pre.size, path, np.int64)))


def _pair(parts, a, b, weight, path):
    _push(parts, [a, b], [b, a], [weight, weight], path)


def build_bridged(init_seed):
    """Exact M38E Arm 1, plus eight band lakes linked only to their neighbors."""
    base = apply_wta(split_sensory(C21.build_sources(init_seed, 128)))
    if base["small"].shape != (3, 4) or base["big"].size != 12 or len(base["out"]) != 4:
        raise RuntimeError("the M38E graph is not the 3x4 / 12 / 4 layout")
    rng = np.random.default_rng(init_seed)
    band = np.arange(base["n"], base["n"] + 32).reshape(8, 4)
    n = int(band.ravel()[-1]) + 1
    parts = []
    for b in range(8):
        srcs = list(range(b * 8, (b + 1) * 8)) + list(range(64 + b * 8, 64 + (b + 1) * 8))
        for s in srcs:
            half = band[b, :2] if s % 2 == 0 else band[b, 2:]
            _push(parts, np.full(len(half), s), half, rng.uniform(0.5, 1.5, size=len(half)), D.PATHS["sense"])
        nodes = [int(i) for i in band[b]]
        for i, a in enumerate(nodes):
            for c in nodes[i + 1:]:
                _pair(parts, a, c, 1.0 if rng.random() < 0.5 else -1.0, PATH_BAND["band_local"])
    for b in range(7):
        for k in range(4):
            _pair(parts, int(band[b, k]), int(band[b + 1, k]), 1.0, PATH_BAND["adjacent"])
    for a in band.ravel():
        for bnode in np.asarray(base["big"]).ravel():
            _pair(parts, int(a), int(bnode), 1.0, PATH_BAND["band_big"])
    pre = np.concatenate([np.asarray(base["pre"])] + [p[0] for p in parts])
    post = np.concatenate([np.asarray(base["post"])] + [p[1] for p in parts])
    eff = np.concatenate([np.asarray(base["lr"].brain.efficacy, float)] + [p[2] for p in parts])
    path = np.concatenate([np.asarray(base["path"])] + [p[3] for p in parts])
    from cadence.learning import evenodd_neuron_model
    lip = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(128), dt=0.5).lipschitz_per_neuron(n)
    for name, budget in BAND_BUDGET.items():
        eff = _scale_mask(eff, pre, post, path == PATH_BAND[name], lip, n, budget)
    g = _relearner(
        128, pre, post, eff, path, base["small"], base["big"], np.asarray(base["out"], int),
        D.ETA, np.full(128, -1, int),
    )
    g["band"] = band
    g["kind"] = "adjacent_band"
    return _finish(g)


def restrict_outlets(g, n_out):
    out = np.asarray(g["out"], int)
    drop = set(int(i) for i in out[n_out:])
    keep = np.array([(int(a) not in drop and int(b) not in drop) for a, b in zip(g["pre"], g["post"])])
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return _relearner(
        g["ns"], g["pre"][keep], g["post"][keep], eff[keep], g["path"][keep],
        g["small"], g["big"], out[:n_out], g["eta"], g["owners"],
    )


def apply_wta_n(g, n_out, eta=D.ETA):
    pre = np.asarray(g["pre"]).copy()
    post = np.asarray(g["post"]).copy()
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    path = np.asarray(g["path"]).copy()
    lip, n = g["lip"], g["n"]
    local = path == D.PATHS["local_b"]
    eff[local] = np.abs(eff[local])
    eff = _scale_mask(eff, pre, post, local, lip, n, HIDDEN_BUDGET)
    read = path == D.PATHS["read"]
    signs = paley_read_signs()[:, :n_out]
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    if len(big) != 12 or len(out) != n_out:
        raise RuntimeError("Hadamard width does not match")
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
    pre = np.concatenate([pre, out[iu], out[ju]])
    post = np.concatenate([post, out[ju], out[iu]])
    eff = np.concatenate([eff, -np.ones(iu.size * 2)])
    path = np.concatenate([path, np.full(iu.size * 2, 6, np.int64)])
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


def build_flat(init_seed, n_src=32, n_out=2):
    g = split_sensory(C21.build_sources(init_seed, n_src))
    if int(n_out) != 4:
        g = restrict_outlets(g, n_out)
    g = apply_wta_n(g, int(n_out))
    g["kind"] = "flat_m38e"
    return _finish(g)


def _condition_band(g, sources):
    sources = np.asarray(sources, float)
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    pre, post, lip = g["pre"], g["post"], g["lip"]
    sense = g["path"] == D.PATHS["sense"]
    rms_out = []
    for neuron in np.asarray(g["band"]).ravel():
        m = sense & (post == int(neuron))
        if not np.any(m):
            raise RuntimeError(f"band neuron {neuron} has no sensory edge")
        drive = sources[:, pre[m]] @ eff[m]
        rms = float(np.sqrt(np.mean(drive ** 2)))
        if rms > 0:
            eff[m] *= D.V_RMS / rms
        mass = float(np.sum(np.abs(eff[m]) * lip[pre[m]]))
        if mass > D.SENSE_CAP:
            eff[m] *= D.SENSE_CAP / mass
        drive = sources[:, pre[m]] @ eff[m]
        rms_out.append(float(np.sqrt(np.mean(drive ** 2))))
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    return {"band_v_rms_median": float(np.median(rms_out))}


def measure():
    g = build_bridged(21000)
    cert = E21.certificate_now(g)
    return {
        "certified": bool(cert.get("certified")),
        "symmetry": E21.symmetry_gap(g),
        "row_mass": free_row_mass(g),
        "n": int(g["n"]), "n_small": int(g["small"].size), "n_band": int(g["band"].size),
        "n_big": int(g["big"].size), "n_out": int(g["n_out"]),
    }


def sign_flip(d):
    d = np.asarray(d, float)
    n = int(d.size)
    obs = abs(float(d.sum()))
    if n <= 12:
        from .m36e import sign_flip as exact
        return exact(d)
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = bits * 2.0 - 1.0
    sums = signs @ d
    count = int(np.sum(np.abs(sums) + 1e-12 >= obs))
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "sum": float(d.sum()), "p": count / float(1 << n),
            "win": win, "tie": n - win - loss, "loss": loss}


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
    feats = {
        "source": D.trial_mean(A[:, :g["ns"]].reshape(n, D.M.N_SUB, g["ns"]), ok),
        "small": D.trial_mean(A[:, g["small"].ravel()].reshape(n, D.M.N_SUB, g["small"].size), ok),
        "big": D.trial_mean(A[:, big].reshape(n, D.M.N_SUB, len(big)), ok),
        "outlet": D.trial_mean(out_act, ok),
    }
    if "band" in g:
        feats["band"] = D.trial_mean(A[:, g["band"].ravel()].reshape(n, D.M.N_SUB, g["band"].size), ok)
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


def _bad_indices(field, n_trials):
    if field is None:
        return set()
    arr = np.asarray(field).ravel()
    out = set()
    for v in arr:
        iv = int(v)
        if iv <= 0:
            continue
        if iv <= n_trials:
            out.add(iv - 1)
    return out


def epoch_cho(path):
    """Cue-locked [0, 3) s from each class block. Left is 0, right is 1."""
    from scipy.io import loadmat
    from scipy.signal import resample
    eeg = loadmat(path, squeeze_me=True, struct_as_record=False)["eeg"]
    if int(eeg.srate) != 512:
        raise RuntimeError(f"expected 512 Hz, got {eeg.srate}")
    names = list(CHO_NAMES)
    if any(c not in names for c in CHANNELS):
        missing = [c for c in CHANNELS if c not in names]
        raise RuntimeError(f"Cho2017 is missing {missing}")
    index = [names.index(c) for c in CHANNELS]
    bad = eeg.bad_trial_indices
    blocks = []
    for cls, array, mi, volt in (
        (0, eeg.imagery_left, bad.bad_trial_idx_mi[0], bad.bad_trial_idx_voltage[0]),
        (1, eeg.imagery_right, bad.bad_trial_idx_mi[1], bad.bad_trial_idx_voltage[1]),
    ):
        raw = np.asarray(array, np.float64)
        ev = np.asarray(eeg.imagery_event)
        on = np.flatnonzero(np.diff(ev.astype(int), prepend=0) > 0)
        if len(on) != int(eeg.n_imagery_trials):
            raise RuntimeError(f"onset count {len(on)} != {eeg.n_imagery_trials}")
        drop = _bad_indices(mi, len(on)) | _bad_indices(volt, len(on))
        xs, kept, dropped = [], 0, 0
        length = 3 * 512
        for i, onset in enumerate(on):
            if i in drop:
                dropped += 1
                continue
            a, b = int(onset), int(onset) + length
            if b > raw.shape[1]:
                dropped += 1
                continue
            clip = raw[index, a:b]
            xs.append(resample(clip, 750, axis=-1))
            kept += 1
        if not xs:
            raise RuntimeError(f"class {cls} has no trials")
        blocks.append((cls, np.stack(xs, 0), kept, dropped))
    return blocks


def split_cho(blocks):
    xs_tr, ys_tr, xs_va, ys_va = [], [], [], []
    meta = []
    for cls, x, kept, dropped in blocks:
        k = int(np.floor(len(x) * 0.6))
        if k < 8 or len(x) - k < 8:
            raise RuntimeError(f"class {cls} split {k}/{len(x) - k} is too small")
        xs_tr.append(x[:k])
        ys_tr.append(np.full(k, cls, np.int64))
        xs_va.append(x[k:])
        ys_va.append(np.full(len(x) - k, cls, np.int64))
        meta.append({"class": int(cls), "kept": int(kept), "dropped": int(dropped), "train": int(k), "val": int(len(x) - k)})
    return {
        "train": {"seg": np.concatenate(xs_tr, 0), "y": np.concatenate(ys_tr, 0)},
        "val": {"seg": np.concatenate(xs_va, 0), "y": np.concatenate(ys_va, 0)},
        "sessions": meta,
    }


def _cho_path(subject):
    from moabb.datasets import Cho2017
    path = Cho2017().data_path(int(subject))
    if "001-2014" in str(path) or Path(path).name.startswith("A"):
        raise RuntimeError(f"refusing {path}")
    return path


def pack_cho(subject):
    from mne.decoding import CSP
    from .m37e import _train_standardize, phasic_of
    loaded = split_cho(epoch_cho(_cho_path(subject)))
    seg_tr = laplacian(loaded["train"]["seg"])
    seg_va = laplacian(loaded["val"]["seg"])
    ytr, yva = loaded["train"]["y"], loaded["val"]["y"]
    if seg_tr.shape[1] != 22 or len(NEIGHBORS) != 22:
        raise RuntimeError("Laplacian width is not 22")
    filters = []
    for lo, hi in C20.BANDS8:
        csp = CSP(n_components=2, reg=GAMMA, log=None, transform_into="csp_space")
        csp.fit(D.bandpass(seg_tr, lo, hi), ytr)
        filters.append(np.asarray(csp.filters_, float)[:2].copy())
    filters = np.stack(filters, 0)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    rows = raw_tr.reshape(-1, raw_tr.shape[-1])
    std = np.where(rows.std(0) < 1e-12, 1.0, rows.std(0))
    mu = rows.mean(0).copy()

    def _walk(x, mu):
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = (x[i] - mu) / std
            mu = 0.95 * mu + 0.05 * x[i].mean(0)
        return out, mu

    ztr, mu = _walk(raw_tr, mu)
    zva, _ = _walk(raw_va, mu)
    ptr, pva, _, _ = _train_standardize(phasic_of(ztr), phasic_of(zva))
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

    tonic = 16
    lda = D.lda_probe(train[..., :tonic].mean(1), ytr, val[..., :tonic].mean(1), yva)
    fbcsp = D.lda_probe(_logvar(seg_tr), ytr, _logvar(seg_va), yva)
    return {
        "train": train, "val": val, "ytrain": ytr, "yval": yva, "filters": filters,
        "sessions": loaded["sessions"],
        "baselines": {"same_input_shrinkage_lda": lda, "fbcsp_logvar_lda": fbcsp},
    }


def _write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, default=_json_default))


def run_bridge(subject, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_BRIDGE} A{s:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    g = build_bridged(21000 + 100 * int(subject) + int(seed))
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128:
        raise RuntimeError("drive width is not 128")
    sense = D.condition_sensory(g, xtr)
    sense.update(_condition_band(g, xtr))
    cert0, sym0, rho0 = _check_init(g)
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])[0]
    layer = None if tr["crashed"] else probes(g, packed)
    rec = {
        "stage": "M23B", "arm": ARM_BRIDGE, "subject": int(subject), "seed": int(seed), "U": int(U),
        "protocol": "iv2a_T_runs_0_3_train_4_5_val",
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense,
        "train": tr, "test": te, "layer_lda": layer, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E21.symmetry_gap(g),
        "e_seal": seal, "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = OUT / "iv2a" / f"{ARM_BRIDGE}_A{subject:02d}_s{seed}_U{U}.json"
    _write(path, rec)
    log(f"DONE acc={None if te is None else te['acc']} -> {path}")
    return rec


def run_cho(subject, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_CHO} S{s:02d} s{seed}] {m}", flush=True)
    packed = pack_cho(subject)
    g = build_flat(41000 + 100 * int(subject) + int(seed), 32, 2)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 32 or g["small"].shape != (3, 4) or g["n_out"] != 2:
        raise RuntimeError("Cho2017 graph is not the flat two-outlet M38E graph")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _check_init(g)
    tr = train(g, packed, subject, seed, U, log)
    te = None if tr["crashed"] else evaluate(g, packed["val"], packed["yval"], packed["ytrain"])[0]
    layer = None if tr["crashed"] else probes(g, packed)
    rec = {
        "stage": "M23B", "arm": ARM_CHO, "subject": int(subject), "seed": int(seed), "U": int(U),
        "protocol": "cho2017_subjects_1_to_20_per_class_first_60_train_last_40_val",
        "sessions": packed["sessions"], "baselines": packed["baselines"],
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense,
        "train": tr, "test": te, "layer_lda": layer, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E21.symmetry_gap(g),
        "e_seal": seal, "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = OUT / "cho2017" / f"{ARM_CHO}_S{subject:02d}_s{seed}_U{U}.json"
    _write(path, rec)
    log(f"DONE acc={None if te is None else te['acc']} -> {path}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure")
    b = sub.add_parser("bridge")
    b.add_argument("--subject", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--U", type=int, default=U)
    c = sub.add_parser("cho")
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--U", type=int, default=U)
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        print(json.dumps(measure(), indent=2))
        return
    if a.cmd == "bridge":
        path = OUT / "iv2a" / f"{ARM_BRIDGE}_A{a.subject:02d}_s{a.seed}_U{a.U}.json"
        if path.is_file():
            print("exists", path.name, flush=True)
            return
        run_bridge(a.subject, a.seed, a.U)
        return
    if int(a.subject) not in CHO_SUBJECTS:
        raise SystemExit(f"subject {a.subject} is outside the locked 1..20 list")
    path = OUT / "cho2017" / f"{ARM_CHO}_S{a.subject:02d}_s{a.seed}_U{a.U}.json"
    if path.is_file():
        print("exists", path.name, flush=True)
        return
    run_cho(a.subject, a.seed, a.U)


if __name__ == "__main__":
    main()
