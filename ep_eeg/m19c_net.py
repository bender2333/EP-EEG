"""M19C: multi-band EP fronts and a log-power pool. T session only.

The promotion rule and the constants live in ``m19c_common``. Training reads
T runs 0–3 and scores T runs 4–5. It does not import the holdout loader.
"""
from __future__ import annotations

import os

os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")
for _k, _v in (("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"), ("OPENBLAS_NUM_THREADS", "4"),
               ("NUMBA_NUM_THREADS", "4"), ("M14_THREADS", "4")):
    os.environ.setdefault(_k, _v)

import argparse
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cadence.neuron import NeuronModel

from . import m14 as M
from .m15_align import tied_step
from .m19c_common import (
    ACC_GAIN, ARM_ORDER, FB8, FBCSP9, LDA_GAIN, LOG_EPS, LOG_SCALE, MUBETA, SCREEN, choose, passes,
)

ROOT = M.ROOT
OUT = ROOT / "receipts" / "M19C"
TARGET_REL = 3e-3
MOMENTUM = 0.9
HEAD_U = 800
CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")

ARMS = {
    "C": {"bands": None, "pool": "tanh", "step": "clean"},
    "log": {"bands": None, "pool": "log", "step": "clean"},
    "log_rms": {"bands": None, "pool": "log", "step": "rms"},
    "mubeta": {"bands": MUBETA, "pool": "tanh", "step": "clean"},
    "mubeta_log": {"bands": MUBETA, "pool": "log", "step": "clean"},
    "mubeta_rms": {"bands": MUBETA, "pool": "tanh", "step": "rms"},
    "fbank": {"bands": FB8, "pool": "tanh", "step": "clean"},
}


def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M19C run: {seal['matches'][:3]}")
    return seal


def softplus(v):
    v = np.asarray(v, float)
    return np.log1p(np.exp(-np.abs(v))) + np.maximum(v, 0.0)


def log_pool(v, eps=LOG_EPS, scale=LOG_SCALE):
    return scale * np.log(eps + softplus(v))


def log_pool_slope(v, eps=LOG_EPS, scale=LOG_SCALE):
    sig = 1.0 / (1.0 + np.exp(-np.asarray(v, float)))
    return scale * sig / (eps + softplus(v))


@dataclass(frozen=True, slots=True)
class LogPoolModel(NeuronModel):
    """Evenodd neurons, except the listed pools publish a scaled log-softplus.

    The scale is the preregistered 1/2, so the slope stays inside the pool
    Lipschitz already used to draw arm C.
    """

    pool_idx: tuple[int, ...] = ()
    log_eps: float = LOG_EPS
    log_scale: float = LOG_SCALE

    def __post_init__(self):
        NeuronModel.__post_init__(self)
        idx = tuple(int(i) for i in self.pool_idx)
        object.__setattr__(self, "pool_idx", idx)
        if len(set(idx)) != len(idx):
            raise ValueError("pool indices must be distinct")
        if any(i in set(self.linear) for i in idx):
            raise ValueError("a log pool cannot be a linear source")
        if not np.isfinite(self.log_eps) or self.log_eps <= 0:
            raise ValueError("log_eps must be positive")
        if not np.isfinite(self.log_scale) or self.log_scale <= 0:
            raise ValueError("log_scale must be positive")

    def _pools(self, n):
        if not self.pool_idx:
            return np.zeros(0, int)
        idx = np.asarray(self.pool_idx, int)
        if (idx < 0).any() or (idx >= n).any():
            raise ValueError("pool index out of range")
        return idx

    def activation(self, v):
        s = np.array(NeuronModel.activation(self, v), dtype=float, copy=True)
        idx = self._pools(s.shape[-1])
        if len(idx):
            s[..., idx] = log_pool(np.asarray(v, float)[..., idx], self.log_eps, self.log_scale)
        return s

    def slope_at(self, v):
        d = np.array(NeuronModel.slope_at(self, v), dtype=float, copy=True)
        idx = self._pools(d.shape[-1])
        if len(idx):
            d[..., idx] = log_pool_slope(np.asarray(v, float)[..., idx], self.log_eps, self.log_scale)
        return d

    def lipschitz_per_neuron(self, n):
        out = np.array(NeuronModel.lipschitz_per_neuron(self, n), dtype=float, copy=True)
        idx = self._pools(n)
        if len(idx):
            out[idx] = float(self.log_scale)
        return out


def with_log_pools(base, pools):
    return LogPoolModel(
        dt=base.dt, slope=base.slope, threshold=base.threshold, gain=base.gain,
        stimulus_amplitude=base.stimulus_amplitude, adaptation=base.adaptation, leak=base.leak,
        family=base.family, odd=base.odd, even=base.even, linear=base.linear,
        pool_idx=tuple(int(i) for i in pools), log_eps=LOG_EPS, log_scale=LOG_SCALE,
    )


def install_log(g):
    """Swap the pool activation. Weights stay where ``M.build`` left them."""
    model = with_log_pools(g["model"], g["pools"])
    g["model"] = model
    g["lr"].brain.neuron_model = model
    g["lip"] = model.lipschitz_per_neuron(g["n"])
    g["pool_mode"] = "log"
    return g


def _blank():
    return {"pre": [], "post": [], "eff": [], "ff": [], "grp": [], "pl": [], "path": []}


def build_graph(n_bands, init_seed, pool, eta=0.3):
    """Arm C's lake, with one tied 22×22 front and 22 pools per band."""
    import cadence as cd
    from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model, time_shared_entry, tie_rates
    if n_bands < 1:
        raise ValueError("n_bands")
    rng = np.random.default_rng(init_seed)
    ns = n_bands * M.P * M.NL
    E = _blank()
    for b in range(n_bands):
        p0, q0, tie, _entry = time_shared_entry(
            M.NL, M.P, M.NL, source_offset=b * M.P * M.NL,
            entry_offset=ns + b * M.NL * M.P, group_offset=b * M.NL * M.NL)
        local = tie - b * M.NL * M.NL
        w0 = (M.G_FRONT * (np.eye(M.NL) - 1.0 / M.NL)).ravel()[local]
        E["pre"].append(p0); E["post"].append(q0); E["eff"].append(w0)
        E["ff"].append(np.zeros(len(p0), bool))
        E["grp"].append(tie.astype(np.int64))
        E["pl"].append(np.ones(len(p0), bool))
        E["path"].append(np.zeros(len(p0), int))
    nxt = ns + n_bands * M.NL * M.P
    pools = np.arange(nxt, nxt + n_bands * M.NL)
    nxt += n_bands * M.NL
    for b in range(n_bands):
        for c in range(M.NL):
            entry = ns + b * M.NL * M.P + c * M.P + np.arange(M.P)
            M._recip(E, entry, pools[b * M.NL + c:b * M.NL + c + 1], np.full(M.P, 1.0 / M.P),
                     plastic=False, path="pool")
    k = M.K
    cols = np.arange(nxt, nxt + M.NL * k)
    nxt += M.NL * k
    for c in range(M.NL):
        src = pools[c::M.NL]
        M._recip(E, src, cols[c * k:(c + 1) * k], rng.normal(0, 1 / np.sqrt(n_bands), (n_bands, k)),
                 plastic=True, path="read")
    nc = M.NL * k
    iu, ju = np.triu_indices(nc, 1)
    w = rng.normal(0, 1 / np.sqrt(nc), len(iu))
    E["pre"] += [cols[iu], cols[ju]]; E["post"] += [cols[ju], cols[iu]]; E["eff"] += [w, w]
    E["ff"] += [np.ones(len(iu), bool)] * 2
    E["grp"] += [-np.ones(len(iu), np.int64)] * 2
    E["pl"] += [np.ones(len(iu), bool)] * 2
    E["path"] += [np.full(2 * len(iu), M.PATHS["lat"])]
    out = np.arange(nxt, nxt + 4)
    nxt += 4
    n = nxt
    M._recip(E, cols, out, rng.normal(0, 1 / np.sqrt(len(cols)), (len(cols), 4)), path="out")
    pre, post, eff, ff, grp, pl, path = (np.concatenate(E[key]) for key in ("pre", "post", "eff", "ff", "grp", "pl", "path"))
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, ff, grp, pl, path = eff[order], ff[order], grp[order], pl[order], path[order]
    odd = np.ones(n)
    even = np.zeros(n)
    ent = np.arange(ns, ns + n_bands * M.NL * M.P)
    odd[ent], even[ent] = M.SQ_ODD, 1.0
    even[cols] = 1.0
    model = evenodd_neuron_model(odd, even, linear=range(ns), dt=0.5)
    if pool == "log":
        model = with_log_pools(model, pools)
    elif pool != "tanh":
        raise ValueError(pool)
    lip = model.lipschitz_per_neuron(n)
    for name, budget in M.BUDGET_INIT.items():
        if name == "skip":
            continue
        m = path == M.PATHS[name]
        if m.any():
            row = np.bincount(conn.post, np.abs(eff) * lip[conn.pre] * m, minlength=n).max()
            eff = np.where(m, eff * budget / row, eff)
    free_inc = np.bincount(conn.post, np.abs(eff) * lip[conn.pre] * ff, minlength=n)
    if free_inc[ns:].max() > M.RHO0_MAX:
        eff = np.where(ff, eff * M.RHO0_MAX / free_inc[ns:].max(), eff)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=M.DENSE_LIMIT)
    lc = LearnerConfig(
        beta=M.BETA, eta=eta, eta_bias=eta / 10, centered=True, free_steps=M.BUDGET, nudged_steps=M.BUDGET,
        tolerance=M.TOL, nudge="cross_entropy", temperature=M.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False)
    pn = np.zeros(n, bool)
    pn[ns:] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True,
                     tie_groups=grp, synapse_rate=tie_rates(grp))
    return {"lr": lr, "conn": conn, "model": model, "ff": ff, "pl": pl, "grp": grp, "lip": lip, "ns": ns, "n": n,
            "out": out, "cols": cols, "pools": pools, "p": M.P, "eta": eta, "path": path, "arm": "C",
            "n_bands": int(n_bands), "pool_mode": pool}


def prepare(arm, subject, seed):
    spec = ARMS[arm]
    init = 14500 + 100 * subject + seed
    if spec["bands"] is None:
        g = M.build("C", init, eta=0.3)
        g["n_bands"] = 1
        g["pool_mode"] = "tanh"
        if spec["pool"] == "log":
            install_log(g)
    else:
        g = build_graph(len(spec["bands"]), init, spec["pool"], eta=0.3)
    g["arm_name"] = arm
    g["step_kind"] = spec["step"]
    g["bands"] = spec["bands"]
    if spec["step"] == "rms":
        g["velocity"] = np.zeros(g["lr"].brain.connectome.synapses)
    return g


def front_matrices(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    first = {}
    for i, gid in enumerate(g["grp"]):
        if gid >= 0 and int(gid) not in first:
            first[int(gid)] = i
    W = np.zeros((g["n_bands"], M.NL, M.NL))
    span = M.NL * M.NL
    for gid, i in first.items():
        b, rem = divmod(gid, span)
        k, c = divmod(rem, M.NL)
        W[b, k, c] = eff[i]
    return W


def rel_change(W, W0):
    return float(np.linalg.norm(W - W0) / (np.linalg.norm(W0) + 1e-12))


def cos_car(W):
    car = np.eye(M.NL) - 1.0 / M.NL
    num = float((W * car).sum())
    den = float(np.linalg.norm(W) * np.linalg.norm(car) + 1e-12)
    return num / den


def band_windows(seg, bands, std=None):
    from scipy.signal import butter, sosfiltfilt
    pieces = []
    for lo, hi in bands:
        sos = butter(4, [lo, min(hi, 124.0)], btype="band", fs=250.0, output="sos")
        filtered = sosfiltfilt(sos, np.asarray(seg, np.float64), axis=-1)
        pieces.append(M.windows(filtered))
    X = np.concatenate(pieces, axis=-1)
    n, nsub, _d = X.shape
    view = X.reshape(n, nsub, len(bands), M.P, M.NL)
    if std is None:
        std = np.maximum(view.std(axis=(0, 1, 3)), 1e-6)
    out = view / std.reshape(1, 1, len(bands), 1, M.NL)
    return np.ascontiguousarray(out.reshape(n, nsub, -1)), np.asarray(std, float)


def load_arm(subject, arm):
    data = M.load(subject, "val")
    bands = ARMS[arm]["bands"]
    if bands is None:
        data["band_std"] = None
        return data
    xtr, std = band_windows(data["seg_tr"], bands, None)
    xte, _ = band_windows(data["seg_te"], bands, std)
    data["Xtr"], data["Xte"], data["band_std"] = xtr, xte, std
    return data


def pathway_scale(rel_median, target=TARGET_REL, lo=1.0, hi=100.0):
    if rel_median is None or not np.isfinite(rel_median) or rel_median <= 0:
        return float(hi)
    return float(np.clip(target / float(rel_median), lo, hi))


def _phases(lr, drive, y):
    from cadence.learning import LearningPhaseError
    beta = float(lr.config.beta)
    target = lr.targets(np.asarray(y))
    free = lr._qualified_phase(drive, None, lr.config.free_steps)
    if not np.all(free.qualified):
        raise LearningPhaseError("free", {"free": free})

    def nudged(sign):
        phase = lr._qualified_phase(drive, free.state, lr.config.nudged_steps, lr.nudge_for(target, sign * beta))
        if not np.all(phase.qualified):
            name = "nudged" if sign > 0 else "opposite"
            raise LearningPhaseError(name, {name: phase})
        return phase

    return free, nudged(+1.0), nudged(-1.0)


def rms_step(g, X, y):
    lr = g["lr"]
    drive = M.drive(g, X)
    free, nudged, opposite = _phases(lr, drive, y)
    edges, neurons = lr.contrast(free.state, nudged.state, opposite.state)
    delta = tied_step(lr, edges)
    eta = float(lr.config.eta)
    eff = np.abs(np.asarray(lr.brain.efficacy, float))
    new = np.zeros_like(delta)
    for name, pid in M.PATHS.items():
        m = (g["path"] == pid) & g["pl"]
        if not np.any(m):
            continue
        rms = float(np.sqrt(np.mean(delta[m] ** 2)))
        unit = delta[m] / (rms + 1e-12)
        rel_unit = np.abs(eta * unit) / (eff[m] + 1e-8)
        new[m] = unit * pathway_scale(float(np.median(rel_unit)))
    step = eta * new
    vel = MOMENTUM * g["velocity"] + (1.0 - MOMENTUM) * step
    g["velocity"] = vel
    efficacy = np.array(lr.brain.efficacy, float)
    keep = np.asarray(lr.plastic_synapses)
    efficacy = np.where(keep, efficacy + vel, efficacy)
    bias = np.array(lr.brain.bias, float)
    pn = np.asarray(lr.plastic_neurons)
    bias = np.where(pn, bias + float(lr.config.eta_bias) * np.asarray(neurons, float), bias)
    lr.brain = lr.brain.with_parameters(efficacy=efficacy, bias=bias)
    M.project(g)


def clean_step(g, X, y):
    M.ep_step(g, X, y)
    M.project(g)


def subspace_energy(W, U):
    Uq, _ = np.linalg.qr(np.asarray(U, float))
    W = np.asarray(W, float)
    return float(np.sum((W @ Uq) ** 2) / (np.sum(W ** 2) + 1e-12))


def csp_energy(W, seg, y, bands):
    from mne.decoding import CSP
    from scipy.signal import butter, sosfiltfilt
    seg = np.asarray(seg, np.float64)
    y = np.asarray(y)
    out = []
    specs = [None] if bands is None else list(bands)
    for b, band in enumerate(specs):
        x = seg
        if band is not None:
            sos = butter(4, [band[0], min(band[1], 124.0)], btype="band", fs=250.0, output="sos")
            x = sosfiltfilt(sos, seg, axis=-1)
        n = min(4, x.shape[0] - 1)
        if n % 2:
            n -= 1
        filters = np.asarray(CSP(n_components=n, log=True).fit(x, y).filters_, float)
        out.append(subspace_energy(W[b], filters[:n].T))
    return out


def trial_mean(act, ok):
    w = np.asarray(ok, float)[..., None]
    return (act * w).sum(1) / np.maximum(w.sum(1), 1.0)


def decision(g, X, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    n = len(X)
    A, ok = M.settle(g, X.reshape(n * M.N_SUB, -1))
    ok = ok.reshape(n, M.N_SUB)
    outlets = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    pools = A[:, g["pools"]].reshape(n, M.N_SUB, g["pools"].size)
    pred, _rej = aggregate(outlets, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    mean_out = trial_mean(outlets, ok)
    true = mean_out[np.arange(n), y]
    rival = mean_out.copy()
    rival[np.arange(n), y] = -np.inf
    margin = true - rival.max(1)
    per_class = []
    for c, name in enumerate(CLASS_NAMES):
        m = y == c
        per_class.append({"class": c, "name": name, "support": int(m.sum()),
                          "recall": float((pred[m] == c).mean()) if m.any() else None,
                          "n_predicted": int((pred == c).sum())})
    return {"score": sc, "pred": np.asarray(pred, int), "y": np.asarray(y, int),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).astype(int),
            "per_class": per_class,
            "outlet_mean": mean_out.mean(0), "outlet_std": mean_out.std(0),
            "margin_mean": float(margin.mean()), "margin_median": float(np.median(margin)),
            "margin_positive": float((margin > 0).mean()),
            "pool": trial_mean(pools, ok), "settle_rate": sc["settle_rate"],
            "rejected_trials": int(sc["rejected_trials"])}


def pool_lda(train, ytr, test, yte):
    from ep_eeg.m14_probe import lda_scores
    return lda_scores(train, ytr, test, yte)


def clean_head(train, ytr, test, yte, subject, seed):
    from .m15_common import build_head, head_activity, train_head
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    ztr, zte = (train - mu) / sd, (test - mu) / sd
    h = build_head(ztr.shape[1], seed=21000 + subject + 10 * seed)
    info = train_head(h, ztr, ytr, U=HEAD_U, seed=seed, batch=32)
    pred, ok = head_activity(h, zte)
    pred_tr, ok_tr = head_activity(h, ztr)
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    yhat = pred.argmax(1)
    return {"acc": float(accuracy_score(yte, yhat)), "kappa": float(cohen_kappa_score(yte, yhat)),
            "train_acc": info["train_acc"], "updates": info["updates"],
            "settle_rate": float(np.mean(ok)), "train_settle_rate": float(np.mean(ok_tr)),
            "pred": np.asarray(yhat, int),
            "eff": np.asarray(h["lr"].brain.efficacy, float),
            "bias": np.asarray(h["lr"].brain.bias, float),
            "mu": mu, "sd": sd,
            "train_acc_check": float((pred_tr.argmax(1) == ytr).mean())}


def run_arm(arm, subject, seed, U):
    from cadence.learning import LearningPhaseError
    from ep_eeg.m13_common import now
    data = load_arm(subject, arm)
    g = prepare(arm, subject, seed)
    cert0 = M.certificate(g)
    W0 = front_matrices(g)
    if not cert0.get("certified"):
        return {"stage": "M19C", "arm": arm, "subject": subject, "seed": seed, "U": U,
                "crashed": True, "crash": "cert_init", "cert_init": _cert(cert0), "split": "val"}
    step = rms_step if g["step_kind"] == "rms" else clean_step
    batch = 128 if g["step_kind"] == "rms" else M.BATCH
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    # Clean steps use M14's batch seed (no subject term) so arm C can reproduce the grid.
    # rms_mom uses the M18 subject term.
    rng_seed = 14000 + seed + (100 * subject if g["step_kind"] == "rms" else 0)
    rng = np.random.default_rng(rng_seed)
    nb = max(1, len(X) // batch)
    refused = 0
    slow = []
    curve = []
    t0 = time.time()
    ran = 0
    crashed = False
    crash = None
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * batch:(u % nb + 1) * batch]
        ts = time.time()
        try:
            step(g, X[sl], y[sl])
        except LearningPhaseError:
            refused += 1
        dt = time.time() - ts
        slow.append(dt)
        ran = u + 1
        if ran == 20:
            med = float(np.median(slow))
            if med > 2.0 or refused > 10:
                crashed, crash = True, "slow" if med > 2.0 else "refused"
                print(f"[{arm} A{subject:02d}] crash-stop u=20 median={med:.3f}s refused={refused}", flush=True)
                break
        if ran % 250 == 0 or ran == U:
            ev = decision(g, data["Xte"], data["yte"], data["ytr"])
            curve.append({"u": ran, "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
                          "settle_rate": ev["settle_rate"], "rejected_trials": ev["rejected_trials"],
                          "refused": refused, "W_rel": rel_change(front_matrices(g), W0), "t": time.time() - t0})
            print(f"[{arm} A{subject:02d}] u={ran} acc={ev['score']['acc']:.4f} "
                  f"k={ev['score']['kappa']:.4f} W={curve[-1]['W_rel']:.4f} t={curve[-1]['t']:.0f}", flush=True)
    ev = decision(g, data["Xte"], data["yte"], data["ytr"])
    tr = decision(g, data["Xtr"], data["ytr"], data["ytr"])
    W = front_matrices(g)
    try:
        energy = csp_energy(W, data["seg_tr"], data["ytr"], g["bands"])
        energy0 = csp_energy(W0, data["seg_tr"], data["ytr"], g["bands"])
    except Exception as exc:
        energy, energy0 = None, None
        energy_error = str(exc)
    else:
        energy_error = None
    lda = pool_lda(tr["pool"], data["ytr"], ev["pool"], data["yte"])
    try:
        head = clean_head(tr["pool"], data["ytr"], ev["pool"], data["yte"], subject, seed)
    except Exception as exc:
        head = {"error": str(exc)}
    wpath = OUT / "weights" / f"{arm}_U{U}_A{subject:02d}_s{seed}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {"eff": np.asarray(g["lr"].brain.efficacy, float), "bias": np.asarray(g["lr"].brain.bias, float),
               "W": W, "W0": W0}
    if data.get("band_std") is not None:
        payload["band_std"] = data["band_std"]
    if "eff" in head:
        payload["head_eff"] = head["eff"]
        payload["head_bias"] = head["bias"]
        payload["head_mu"] = head["mu"]
        payload["head_sd"] = head["sd"]
    np.savez_compressed(wpath, **payload)
    head_public = {k: v for k, v in head.items() if k not in ("eff", "bias", "mu", "sd")}
    if "pred" in head_public:
        head_public["pred"] = head_public["pred"].tolist()
    rec = {"stage": "M19C", "arm": arm, "subject": subject, "seed": seed, "U": U, "updates": ran,
           "split": "val", "exploratory": False, "pool_mode": g["pool_mode"], "step": g["step_kind"],
           "n_bands": g["n_bands"], "bands": None if g["bands"] is None else [list(b) for b in g["bands"]],
           "crashed": crashed, "crash": crash, "refused": refused,
           "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
           "certified_init": bool(cert0.get("certified")), "certified_end": bool(M.certificate(g).get("certified")),
           "cert_init": _cert(cert0), "acc": ev["score"]["acc"], "kappa": ev["score"]["kappa"],
           "train_acc": tr["score"]["acc"], "train_kappa": tr["score"]["kappa"],
           "settle_rate": ev["settle_rate"], "rejected_trials": ev["rejected_trials"],
           "rejected_subwindows": ev["score"].get("rejected_subwindows"),
           "pred": ev["pred"].tolist(), "y": ev["y"].tolist(), "confusion": ev["confusion"].tolist(),
           "per_class": ev["per_class"],
           "outlet_mean": ev["outlet_mean"].tolist(), "outlet_std": ev["outlet_std"].tolist(),
           "margin_mean": ev["margin_mean"], "margin_median": ev["margin_median"],
           "margin_positive": ev["margin_positive"],
           "pool_lda": lda, "head": head_public,
           "W_rel": rel_change(W, W0),
           "W_rel_band": [rel_change(W[b], W0[b]) for b in range(g["n_bands"])],
           "cos_car": [cos_car(W[b]) for b in range(g["n_bands"])],
           "csp_energy": energy, "csp_energy_init": energy0, "csp_energy_error": energy_error,
           "curve": curve, "weights": str(wpath.relative_to(ROOT)),
           "finished": now(), "log_eps": LOG_EPS if g["pool_mode"] == "log" else None,
           "log_scale": LOG_SCALE if g["pool_mode"] == "log" else None}
    return rec


def _cert(cert):
    if hasattr(cert, "to_dict"):
        cert = cert.to_dict()
    keep = ("certified", "rate", "row_mass_free", "weighted_row_mass_free", "mass_limit", "adaptation")
    return {k: cert.get(k) for k in keep}


def receipt_path(arm, subject, seed, U):
    return OUT / "runs" / f"{arm}_U{U}_A{subject:02d}_s{seed}.json"


def write_run(rec, seed, U):
    from ep_eeg.m13_common import write_receipt
    path = receipt_path(rec["arm"], rec["subject"], seed, U)
    write_receipt(path, rec)
    return path


def _load_runs(U, seed):
    import json
    rows = []
    for path in sorted((OUT / "runs").glob(f"*_U{U}_A*_s{seed}.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def screen_table(U, seed, subjects=SCREEN):
    rows = [r for r in _load_runs(U, seed) if r["subject"] in subjects and not r.get("crashed")]
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    table = []
    for arm, rs in by_arm.items():
        if len(rs) < len(subjects):
            continue
        rs = sorted(rs, key=lambda r: r["subject"])
        def mean(key, src=rs):
            return float(np.mean([x[key] for x in src]))
        head = [r["head"]["acc"] for r in rs if "acc" in r.get("head", {})]
        table.append({"arm": arm, "subjects": [r["subject"] for r in rs],
                      "acc": mean("acc"), "kappa": mean("kappa"),
                      "lda": float(np.mean([r["pool_lda"]["acc_val"] for r in rs])),
                      "head": float(np.mean(head)) if len(head) == len(rs) else None,
                      "W_rel": mean("W_rel"),
                      "acc_each": [r["acc"] for r in rs],
                      "lda_each": [r["pool_lda"]["acc_val"] for r in rs]})
    return table


def gate(U=500, seed=0, subjects=SCREEN):
    table = screen_table(U, seed, subjects)
    control = next((r for r in table if r["arm"] == "C"), None)
    if control is None or control["head"] is None:
        return {"promote": None, "reason": "control missing", "table": table}
    passed = []
    for r in table:
        if r["arm"] == "C" or r["arm"] not in ARM_ORDER or r["head"] is None:
            continue
        ok = passes(r["acc"], r["lda"], r["head"], control["acc"], control["lda"])
        r = dict(r)
        r["pass"] = ok
        if ok:
            passed.append(r)
    winner = choose(passed)
    return {"stage": "M19C", "block": "gate", "U": U, "seed": seed, "subjects": list(subjects),
            "exploratory": False, "control": control, "table": table, "passed": [r["arm"] for r in passed],
            "promote": winner, "acc_gain": ACC_GAIN, "lda_gain": LDA_GAIN,
            "fbcsp9_reference": float(np.mean(FBCSP9))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--subjects", nargs="+", type=int, default=list(SCREEN))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args(argv)
    seal_or_stop()
    from ep_eeg.m13_common import write_receipt
    if a.gate:
        rec = gate(a.U, a.seed)
        path = write_receipt(OUT / "screen_gate.json", rec)
        print("promote", rec["promote"], "passed", rec["passed"], "->", path, flush=True)
        return
    if a.confirm:
        rec = gate(a.U, a.seed)
        write_receipt(OUT / "screen_gate.json", rec)
        if not rec["promote"]:
            print("no promotion", flush=True)
            return
        arms = ["C", rec["promote"]]
        for arm in arms:
            for subject in range(1, 10):
                path = receipt_path(arm, subject, a.seed, a.U)
                if path.exists():
                    print("exists", path.name, flush=True)
                    continue
                print(f"confirm {arm} A{subject:02d}", flush=True)
                one = run_arm(arm, subject, a.seed, a.U)
                write_run(one, a.seed, a.U)
        return
    if a.arm is None:
        ap.error("--arm is required")
    for subject in a.subjects:
        path = receipt_path(a.arm, subject, a.seed, a.U)
        if path.exists():
            print("exists", path.name, flush=True)
            continue
        rec = run_arm(a.arm, subject, a.seed, a.U)
        write_run(rec, a.seed, a.U)
        print(f"{a.arm} A{subject:02d} acc {rec.get('acc')} lda {rec.get('pool_lda', {}).get('acc_val')} "
              f"head {rec.get('head', {}).get('acc')} crash {rec.get('crash')}", flush=True)


if __name__ == "__main__":
    main()
