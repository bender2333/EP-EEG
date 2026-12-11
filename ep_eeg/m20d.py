"""M20D: big-lake / small-lake equilibrium propagation. T session only.

A monolithic lake (arm C) sends the outlet nudge back through three thin hops.
On trained C the product of those hops is about 2e-5, so the front-end perturbation
is about 50,000 times smaller than the outlet perturbation (reports/M18.md). The
same row-mass cap that keeps the free phase contractive is spent on a 32-sample
reciprocal mean and on 87 lateral edges per column, and the outlet then reads a
representation the nudge never reached (argmax near 0.43, pool LDA near 0.65).

This module replaces that chain with one energy on three populations:

    E(x, z, y) = sum_m E_m(x^m) + E_Z(z) + E_Y(y)
                 - sum_m x^m · U · z  -  z · R · y  [- x · Q · y if joint]

Small lakes recur inside a sensory aperture and do not synapse onto each other.
The big lake is the only place they meet. Readout is either hierarchical
(big ↔ outlets) or joint (that, plus small ↔ outlets). Clamped sources are a
one-way drive, not free variables: a linear source is forbidden any incoming
synapse, which is the certificate's cascade condition. Free-free weighted
row mass is projected to <= 0.90 after every accepted step, so the cascade
certificate stays a Lyapunov guarantee (rate = 1 - dt (1 - ρ̃) < 1, no adaptation).

Sensory map, fixed, not plastic, matched to arm C's open-loop front:
average reference, gain 2, s = 0.1 tanh(v/2) + tanh(v/2)^2, mean over the
32 samples of a sub-window. Bands are a further zero-phase split of the same
z-scored T segment. Nothing here reads session E.
"""
from __future__ import annotations
import argparse, json, os, time, warnings
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np  # noqa: E402

import cadence as cd  # noqa: E402
from cadence.learning import Learner, LearnerConfig, LearningPhaseError, evenodd_neuron_model  # noqa: E402

from . import m14 as M  # noqa: E402

ROOT = M.ROOT
OUT = ROOT / "receipts" / "M20D"
NL = M.NL
N_LAKES = 3
N_SMALL = 4
N_BIG_PER = 4
N_BIG = N_LAKES * N_BIG_PER
N_OUT = 4
BETA = M.BETA
ETA = 0.3
TEMP = M.TEMP
TOL = M.TOL
EVAL_TOL = M.EVAL_TOL
FREE_STEPS = 2000
EVAL_STEPS = 4000
BATCH = 64
FREE_CAP = 0.90
# One-way sensory mass is outside the cascade certificate. The cap only keeps
# the operating-point slope alive. 8 allows a training-set drive RMS of 1
# (see condition_sensory); the pre-revision cap of 0.60 could not.
SENSE_CAP = 8.0
V_RMS = 1.0
# Off-diagonal bridge edges are this fraction of the matched edge, so a
# non-negative lake state is not cancelled before it reaches the big lake.
BRIDGE_OFF = 0.02
# Max weighted incoming mass of each pathway after the uniform-magnitude scale.
# read and joint are spent on the outlet, the heavy side of a 12-to-4 cut.
BUDGET = {
    "sense": 0.50,
    "local_s": 0.30,
    "bridge": 0.40,
    "local_b": 0.12,
    "read": 0.63,
    "joint": 0.27,
}
PATHS = {"sense": 0, "local_s": 1, "bridge": 2, "local_b": 3, "read": 4, "joint": 5}
# Anatomical partition of the 22 IV-2a leads. Left / right sensorimotor, midline.
# Indices follow eval.t_only_bnci.CHANNEL_NAMES. No lead is in two lakes.
LAKES = (
    ("left", (1, 2, 6, 7, 8, 13, 14)),       # FC3 FC1 C5 C3 C1 CP3 CP1
    ("right", (4, 5, 10, 11, 12, 16, 17)),   # FC2 FC4 C2 C4 C6 CP2 CP4
    ("mid", (0, 3, 9, 15, 18, 19, 20, 21)),  # Fz FCz Cz CPz P1 Pz P2 POz
)
BANDS = ((8.0, 12.0), (12.0, 20.0), (20.0, 30.0))
ARMS = ("spatial_hier", "spatial_joint", "band_hier", "band_joint")
SCREEN = (1, 3, 8)
# Arm C, η=0.3, seed 0, the u=500 row of receipts/M14/grid/C_A##_s0_eta0.3_T0.01.json.
C_U500 = {
    1: 0.4479166666666667,
    2: 0.25,
    3: 0.3229166666666667,
    4: 0.25,
    5: 0.25,
    6: 0.2604166666666667,
    7: 0.25,
    8: 0.59375,
    9: 0.4375,
}
PROMOTE = 0.03
LAYER_NAMES = ("source", "small", "big", "outlet")


def c_mean(subjects):
    vals = [C_U500[int(s)] for s in subjects]
    return float(np.mean(vals))


def arm_spec(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return {"spatial": arm.startswith("spatial"), "joint": arm.endswith("joint"), "arm": arm}


def lake_of_channel():
    owner = np.full(NL, -1, int)
    for li, (_name, chs) in enumerate(LAKES):
        for c in chs:
            owner[c] = li
    return owner


# ---------------------------------------------------------------- sensory map
def _windows(seg):
    """(n, 22, 750) -> (n, 11, 32, 22), the M14 sub-window cut."""
    w = M.windows(seg)
    return w.reshape(len(seg), M.N_SUB, M.P, NL)


def square_pool(x):
    """Open-loop arm-C front: CAR, gain 2, square neuron, mean over the 32 samples.

    x is (n, 11, 32, 22). Returns (n, 11, 22). No reciprocal 1/32 hop: that hop is
    the structural 1/P attenuation and is not a synapse in E.
    """
    car = x - x.mean(axis=-1, keepdims=True)
    v = M.G_FRONT * car
    t = np.tanh(v / 2.0)
    s = M.SQ_ODD * t + t * t
    return s.mean(axis=2)


def bandpass(seg, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [lo, hi], btype="band", fs=250.0, output="sos")
    return sosfiltfilt(sos, np.asarray(seg, np.float64), axis=-1)


def sensory(seg, spatial):
    """(n, 11, n_sources) clamped drive. Spatial: 22 pools. Band: 3 × 22 pools."""
    if spatial:
        return np.ascontiguousarray(square_pool(_windows(seg)))
    parts = [square_pool(_windows(bandpass(seg, lo, hi))) for lo, hi in BANDS]
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def source_owners(spatial):
    """Lake index of each clamped source."""
    if spatial:
        return lake_of_channel()
    return np.concatenate([np.full(NL, i, int) for i in range(N_LAKES)])


# ---------------------------------------------------------------- graph
def _push(bucket, pre, post, weight, path):
    pre = np.asarray(pre, np.int64).ravel()
    post = np.asarray(post, np.int64).ravel()
    weight = np.asarray(weight, float).ravel()
    bucket["pre"].append(pre)
    bucket["post"].append(post)
    bucket["eff"].append(weight)
    bucket["path"].append(np.full(pre.size, PATHS[path], np.int64))


def _pair(bucket, a, b, sign, path):
    _push(bucket, [a, b], [b, a], [sign, sign], path)


def _bipartite(bucket, left, right, rng, path):
    for i in np.asarray(left, int):
        for j in np.asarray(right, int):
            _pair(bucket, int(i), int(j), 1.0 if rng.random() < 0.5 else -1.0, path)


def _bridge(bucket, small, big, rng):
    """Matched excitatory pairs, plus a 2% random-sign residual on the other pairs.

    small.ravel()[k] ↔ big.ravel()[k] carries the mass. Lake k's neurons therefore
    have private excitatory entries into the big lake; recurrence and the residual
    mix them. Every pair still exists.
    """
    left, right = np.asarray(small, int).ravel(), np.asarray(big, int).ravel()
    if len(left) != len(right):
        raise RuntimeError("bridge match needs equally wide lakes")
    n = len(left)
    for i in range(n):
        for j in range(n):
            if i == j:
                mag = 1.0
            else:
                mag = BRIDGE_OFF * (1.0 if rng.random() < 0.5 else -1.0)
            _pair(bucket, int(left[i]), int(right[j]), mag, "bridge")


def layout(n_sources):
    small0 = n_sources
    big0 = small0 + N_LAKES * N_SMALL
    out0 = big0 + N_BIG
    n = out0 + N_OUT
    small = np.arange(small0, big0).reshape(N_LAKES, N_SMALL)
    big = np.arange(big0, out0).reshape(N_LAKES, N_BIG_PER)
    out = np.arange(out0, n)
    return small, big, out, n


def _scale(eff, pre, post, mask, lip, n, budget):
    if not np.any(mask):
        return eff
    mass = np.bincount(post, np.abs(eff) * lip[pre] * mask, minlength=n)
    peak = float(mass.max())
    if peak <= 0:
        raise RuntimeError("pathway has no mass")
    return np.where(mask, eff * (budget / peak), eff)


def build(arm, init_seed, eta=ETA):
    spec = arm_spec(arm)
    rng = np.random.default_rng(init_seed)
    spatial = spec["spatial"]
    n_sources = NL if spatial else NL * N_LAKES
    owners = source_owners(spatial)
    small, big, out, n = layout(n_sources)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    # Direct sensory input: one-way, aperture-local, excitatory. Power is
    # non-negative; a random sign would cancel it. Magnitudes differ so the
    # four neurons of a lake are not copies. condition_sensory sets the scale.
    for s in range(n_sources):
        posts = small[int(owners[s])]
        mag = rng.uniform(0.5, 1.5, size=len(posts))
        _push(bucket, np.full(len(posts), s), posts, mag, "sense")
    for li in range(N_LAKES):
        nodes = small[li]
        for a in range(N_SMALL):
            for b in range(a + 1, N_SMALL):
                _pair(bucket, int(nodes[a]), int(nodes[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_s")
    _bridge(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(N_BIG):
        for b in range(a + 1, N_BIG):
            _pair(bucket, int(big_all[a]), int(big_all[b]), 1.0 if rng.random() < 0.5 else -1.0, "local_b")
    _bipartite(bucket, big_all, out, rng, "read")
    if spec["joint"]:
        _bipartite(bucket, small.ravel(), out, rng, "joint")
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
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(n_sources), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    for name, budget in BUDGET.items():
        if name == "joint" and not spec["joint"]:
            continue
        eff = _scale(eff, pre, post, path == PATHS[name], lip, n, budget)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=FREE_STEPS, nudged_steps=FREE_STEPS, tolerance=TOL,
        nudge="cross_entropy", temperature=TEMP, normalize=0.0, normalize_floor=1e-3,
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
        "out": out, "owners": owners, "arm": arm, "spec": spec, "eta": float(eta),
        "pl": pl,
    }


def incoming(g, mask):
    pre, post, lip, n = g["pre"], g["post"], g["lip"], g["n"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return np.bincount(post, np.abs(eff) * lip[pre] * mask, minlength=n)


def project(g, free_cap=FREE_CAP, sense_cap=SENSE_CAP):
    """Symmetric free-free projection, then a one-way sensory projection."""
    lr, pre, post, n, ns = g["lr"], g["pre"], g["post"], g["n"], g["ns"]
    eff = np.asarray(lr.brain.efficacy, float).copy()
    changed = False
    ff = g["ff"] & g["pl"]
    lip = g["lip"]
    for _ in range(80):
        inc = np.bincount(post, np.abs(eff) * lip[pre] * ff, minlength=n)
        inc[:ns] = 0.0
        over = inc > free_cap * (1 - 1e-9)
        if not over.any():
            break
        f = np.ones(n)
        f[over] = free_cap / inc[over] * (1 - 1e-6)
        eff = eff * np.where(ff, np.minimum(f[post], f[pre]), 1.0)
        changed = True
    sense = (g["path"] == PATHS["sense"]) & g["pl"]
    for _ in range(40):
        inc = np.bincount(post, np.abs(eff) * lip[pre] * sense, minlength=n)
        over = inc > sense_cap * (1 - 1e-9)
        if not over.any():
            break
        f = np.ones(n)
        f[over] = sense_cap / inc[over] * (1 - 1e-6)
        eff = eff * np.where(sense, f[post], 1.0)
        changed = True
    if changed:
        lr.brain = lr.brain.with_parameters(efficacy=eff, bias=np.asarray(lr.brain.bias, float))
    return changed


def certificate(g):
    return cd.certificate(g["lr"].brain, sources=range(g["ns"])).to_dict()


def condition_sensory(g, sources, v_rms=V_RMS, cap=SENSE_CAP):
    """Per small-lake neuron, rescale excitatory sensory weights on training drives.

    ``sources`` is (rows, n_sources) from the training sub-windows only. Labels
    and the validation split are not read. The target is a linear-drive RMS of
    ``v_rms``; a neuron that would cross ``cap`` is stopped at the cap.
    """
    sources = np.asarray(sources, float)
    if sources.ndim != 2 or sources.shape[1] != g["ns"]:
        raise ValueError("sensory conditioning needs one training row per drive")
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    pre, post, lip = g["pre"], g["post"], g["lip"]
    sense = g["path"] == PATHS["sense"]
    eff = np.where(sense, np.abs(eff), eff)
    rms_out = []
    for neuron in g["small"].ravel():
        m = sense & (post == int(neuron))
        drive = sources[:, pre[m]] @ eff[m]
        rms = float(np.sqrt(np.mean(drive ** 2)))
        if rms > 0:
            eff[m] *= v_rms / rms
        mass = float(np.sum(np.abs(eff[m]) * lip[pre[m]]))
        if mass > cap:
            eff[m] *= cap / mass
        drive = sources[:, pre[m]] @ eff[m]
        rms_out.append(float(np.sqrt(np.mean(drive ** 2))))
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    return {"v_rms_target": float(v_rms), "v_rms_median": float(np.median(rms_out)),
            "v_rms_min": float(np.min(rms_out)), "sense_cap": float(cap)}


def free_mass(g):
    inc = incoming(g, g["ff"])
    free = inc[g["ns"]:]
    return float(free.max()) if free.size else 0.0


def layer_index(g):
    lid = np.full(g["n"], -1, np.int8)
    lid[:g["ns"]] = 0
    lid[g["small"].ravel()] = 1
    lid[g["big"].ravel()] = 2
    lid[g["out"]] = 3
    return lid


def drive_of(g, sources):
    d = np.zeros((len(sources), g["n"]))
    d[:, :g["ns"]] = sources
    return d


# ---------------------------------------------------------------- diagnostics
def _med(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.median(values))


def hop_gain(pre, post, weights, slope, pre_id, post_id, want_pre, want_post):
    """Median over receivers of slope(post) * sum |W| from the sending layer."""
    m = (pre_id[pre] == want_pre) & (post_id[post] == want_post)
    if not np.any(m):
        return None
    acc = np.zeros(int(post_id.shape[0]))
    np.add.at(acc, post[m], np.abs(weights[m]) * slope[post[m]])
    receivers = np.flatnonzero(post_id == want_post)
    got = acc[receivers]
    got = got[got > 0]
    return _med(got)


def diagnose(g, sources, y):
    """One training batch. Three qualified-budget equilibria, no parameter update."""
    lr = g["lr"]
    lid = layer_index(g)
    drive = drive_of(g, sources)
    target = lr.targets(np.asarray(y))
    free = lr.brain.equilibrate(drive, budget=EVAL_STEPS, tolerance=TOL, damping=3)
    nudged = lr.brain.equilibrate(
        drive, state=free.state, budget=EVAL_STEPS, tolerance=TOL, damping=3,
        nudge=lr.nudge_for(target, BETA),
    )
    opposite = lr.brain.equilibrate(
        drive, state=free.state, budget=EVAL_STEPS, tolerance=TOL, damping=3,
        nudge=lr.nudge_for(target, -BETA),
    )
    hebb, _ = lr.contrast_rows(free.state, nudged.state, opposite.state)
    s_free = np.asarray(free.state.activation)
    ds = np.abs(np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation))
    slope = np.abs(g["model"].slope_at(np.asarray(free.state.v)))
    layers = {}
    for i, name in enumerate(LAYER_NAMES):
        m = lid == i
        layers[name] = {
            "n": int(m.sum()),
            "abs_s": _med(np.mean(np.abs(s_free[:, m]), 0)),
            "abs_delta": _med(np.mean(ds[:, m], 0)),
            "abs_slope": _med(np.mean(slope[:, m], 0)),
        }
    w = np.asarray(lr.brain.efficacy, float)
    slope_m = np.mean(slope, 0)
    gains = {}
    for a, b in ((0, 1), (1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1), (1, 1), (2, 2)):
        key = f"{LAYER_NAMES[a]}->{LAYER_NAMES[b]}"
        gains[key] = hop_gain(g["pre"], g["post"], w, slope_m, lid, lid, a, b)
    back = [gains.get("outlet->big"), gains.get("big->small")]
    product = None if any(v is None for v in back) else float(np.prod(back))
    small_d = layers["small"]["abs_delta"]
    big_d = layers["big"]["abs_delta"]
    out_d = layers["outlet"]["abs_delta"]
    def _ratio(num, den):
        if num is None or den is None or den == 0:
            return None
        return float(num / den)
    # relative step, pairs averaged, median over synapses of the pathway
    scaled = np.array(hebb, float)
    rev = np.asarray(lr.reverse)
    idx = np.arange(len(rev))
    pair = (rev >= 0) & (idx < rev)
    scaled[:, pair] = 0.5 * (scaled[:, pair] + scaled[:, rev[pair]])
    eff = np.abs(w)
    rel = {}
    for name, pid in PATHS.items():
        m = (g["path"] == pid) & g["pl"]
        if not np.any(m):
            continue
        step = np.abs(ETA * scaled[:, m].mean(0))
        rel[name] = _med(step / (eff[m] + 1e-8))
    mass = {}
    ff = incoming(g, g["ff"])
    sense = incoming(g, g["path"] == PATHS["sense"])
    for i, name in enumerate(LAYER_NAMES):
        m = lid == i
        if i == 0:
            continue
        mass[name] = {
            "free_max": float(ff[m].max()),
            "sense_max": float(sense[m].max()),
            "slack_free_to_0.90": float(FREE_CAP - ff[m].max()),
        }
    return {
        "phase_ok": {
            "free": float(np.mean(free.converged)),
            "nudged": float(np.mean(nudged.converged)),
            "opposite": float(np.mean(opposite.converged)),
        },
        "layers": layers,
        "hop_gain": gains,
        "backward_gain_product": product,
        "delta_small_over_outlet": _ratio(small_d, out_d),
        "delta_big_over_outlet": _ratio(big_d, out_d),
        "rel_median": rel,
        "row_mass": mass,
    }


def _batch(flat_x, flat_y, subject, n=32):
    rng = np.random.default_rng(17017 + int(subject))
    take = rng.choice(len(flat_x), size=min(n, len(flat_x)), replace=False)
    return flat_x[take], flat_y[take]


# ---------------------------------------------------------------- data and eval
def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M20D T-only run: {seal['matches'][:3]}")
    return seal


def load_t(subject):
    seal_or_stop()
    from ep_eeg.data import load_subject
    return load_subject(int(subject))


def pack(data, arm):
    spec = arm_spec(arm)
    out = {}
    for split, key in (("train", "train"), ("val", "val")):
        seg = np.asarray(data[key]["seg"], np.float64)
        out[split] = sensory(seg, spec["spatial"])
        out["y" + split] = np.asarray(data[key]["y"], int)
    return out


def settle_acts(g, sources):
    A, OK = [], []
    drive_chunks = []
    for i in range(0, len(sources), 256):
        drive = drive_of(g, sources[i:i + 256])
        eq = g["lr"].brain.equilibrate(drive, budget=EVAL_STEPS, tolerance=EVAL_TOL, damping=3)
        a = np.asarray(eq.state.activation)
        A.append(a)
        OK.append(np.asarray(eq.converged) & np.all(np.isfinite(a), 1))
        drive_chunks.append(drive)
    return np.concatenate(A), np.concatenate(OK)


def trial_mean(act, ok):
    w = np.asarray(ok, float)[..., None]
    return (act * w).sum(1) / np.maximum(w.sum(1), 1.0)


def _margin_stats(act):
    """act (n, 4) aggregated outlet activity."""
    ordered = np.sort(act, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return {
        "margin_mean": float(margin.mean()),
        "margin_std": float(margin.std()),
        "outlet_std_mean": float(act.std(axis=1).mean()),
        "outlet_abs_mean": float(np.abs(act).mean()),
    }


def evaluate_split(g, sources, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    n = len(y)
    A, ok = settle_acts(g, sources.reshape(n * M.N_SUB, -1))
    ok = ok.reshape(n, M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, M.N_SUB, N_OUT)
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    pooled = trial_mean(out_act, ok)
    sc.update(_margin_stats(pooled))
    sc["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()
    sc["pred"] = pred.tolist()
    n_small = int(np.asarray(g["small"]).size)
    n_big = int(np.asarray(g["big"]).size)
    feats = {
        "source": trial_mean(A[:, :g["ns"]].reshape(n, M.N_SUB, g["ns"]), ok),
        "small": trial_mean(A[:, g["small"].ravel()].reshape(n, M.N_SUB, n_small), ok),
        "big": trial_mean(A[:, g["big"].ravel()].reshape(n, M.N_SUB, n_big), ok),
    }
    feats["small_big"] = np.concatenate([feats["small"], feats["big"]], axis=1)
    return sc, feats, ok


def lda_probe(ftr, ytr, fte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(ftr, ytr)
        pred_te, pred_tr = clf.predict(fte), clf.predict(ftr)
    return {
        "n_features": int(ftr.shape[1]),
        "acc_val": float(accuracy_score(yte, pred_te)),
        "kappa_val": float(cohen_kappa_score(yte, pred_te)),
        "acc_train": float(accuracy_score(ytr, pred_tr)),
        "kappa_train": float(cohen_kappa_score(ytr, pred_tr)),
    }


def probes(tr_feats, ytr, te_feats, yte):
    return {name: lda_probe(tr_feats[name], ytr, te_feats[name], yte) for name in tr_feats}


# ---------------------------------------------------------------- training
def save_weights(g, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, eff=np.asarray(g["lr"].brain.efficacy, float), bias=np.asarray(g["lr"].brain.bias, float))
    tmp.replace(path)


def load_weights(g, path):
    z = np.load(path)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=z["eff"], bias=z["bias"])
    return g


def _flat(packed, split):
    x = packed[split]
    y = np.repeat(packed["y" + split], x.shape[1])
    return x.reshape(-1, x.shape[-1]), y


def train(g, packed, subject, seed, U, log=print):
    X, y = _flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // BATCH)
    refused = 0
    projected = 0
    slow = []
    curve = []
    t0 = time.time()
    xb, yb = _batch(X, y, subject)
    diag0 = diagnose(g, xb, yb)
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * BATCH:(u % nb + 1) * BATCH]
        ts = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive_of(g, X[sl]), y[sl])
        except LearningPhaseError:
            refused += 1
        if project(g):
            projected += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > 2.0 or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} proj={projected} med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
            curve.append({"u": u + 1, "refused": refused, "t": time.time() - t0})
    diag1 = diagnose(g, xb, yb) if slow else None
    return {
        "updates": 0 if not slow else int(len(slow)),
        "refused": refused,
        "projections": projected,
        "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "curve": curve,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0,
        "diag_final": diag1,
        "certified_end": bool(certificate(g).get("certified")),
        "free_mass_end": free_mass(g),
    }


def run_job(subject, arm, seed, U, log=print):
    import hashlib
    t0 = time.time()
    seal = seal_or_stop()
    data = load_t(subject)
    packed = pack(data, arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = build(arm, init, eta=ETA)
    xtr, _ytr = _flat(packed, "train")
    sense_cond = condition_sensory(g, xtr)
    cert0 = certificate(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    tr = train(g, packed, subject, seed, U, log=log)
    te, te_feats, _ = evaluate_split(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, _ = evaluate_split(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    save_weights(g, wpath)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M20D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": ETA, "init_seed": init, "updates": tr["updates"],
        "config": {
            "beta": BETA, "temp": TEMP, "tol": TOL, "eval_tol": EVAL_TOL,
            "free_steps": FREE_STEPS, "eval_steps": EVAL_STEPS, "batch": BATCH,
            "free_cap": FREE_CAP, "sense_cap": SENSE_CAP, "budget": dict(BUDGET),
            "n_small": N_SMALL, "n_big": N_BIG, "n_lakes": N_LAKES,
            "bands": list(BANDS), "lakes": [(n, list(c)) for n, c in LAKES],
            "neurons": g["n"], "sources": g["ns"], "synapses": int(g["conn"].synapses),
            "joint": bool(g["spec"]["joint"]), "spatial": bool(g["spec"]["spatial"]),
        },
        "cert_init": cert0, "sense_condition": sense_cond, "train": tr, "test": te, "train_score": {k: v for k, v in tr_sc.items() if k != "pred"},
        "probes": probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
        "pred": pred, "y": packed["yval"].tolist(),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # env_info reads cadence's git dir; the shallow clone may not bother the receipt.
    out = OUT / "screen" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if int(subject) not in SCREEN or int(seed) != 0:
        out = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(out, rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} settle={te['settle_rate']:.3f} "
        f"rej={te['rejected_trials']} product={tr['diag_final']['backward_gain_product'] if tr['diag_final'] else None}")
    return rec


def append_ledger(rec, commit):
    """One results.tsv row. The file is already tracked; this does not touch eval/."""
    path = ROOT / "results.tsv"
    acc = rec["test"]["acc"]
    kap = rec["test"]["kappa"]
    settle = rec["test"]["settle_rate"]
    status = "crash" if rec["train"]["crashed"] else "done"
    desc = (f"M20D {rec['arm']} A{rec['subject']:02d} s{rec['seed']} U={rec['U']} "
            f"eta={rec['eta']} refused={rec['train']['refused']}")
    row = (f"{commit}\tM20D\t{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}\t"
           f"{kap:.4f}\t{acc:.4f}\t{settle:.4f}\t1\t{rec['wall_s']:.0f}\t{status}\t{desc}\n")
    with path.open("a") as f:
        f.write(row)


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm"):
        p = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if p.is_file():
            return p
    return None


def screen_decision(U=500):
    """Mean validation accuracy of the three screen subjects. Promotion is mean >= C + 0.03."""
    rows = {}
    for arm in ARMS:
        acc = []
        missing = []
        for s in SCREEN:
            p = _existing(arm, s, 0, U)
            if p is None:
                missing.append(s)
                continue
            rec = json.loads(p.read_text())
            acc.append(rec["test"]["acc"])
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        base = c_mean(SCREEN)
        rows[arm] = {"acc": acc, "mean": mean, "baseline": base, "diff": mean - base,
                     "promote": bool(mean >= base + PROMOTE - 1e-12)}
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in ARMS:
            for subject in SCREEN:
                if _existing(arm, subject, 0, a.U):
                    print("exists", arm, subject, flush=True)
                    continue
                run_job(subject, arm, 0, a.U, log=lambda m, arm=arm, s=subject: print(f"[{arm} A{s:02d}] {m}", flush=True))
        print(json.dumps(screen_decision(a.U), indent=2), flush=True)
        return
    if a.confirm:
        decision = screen_decision(a.U)
        winners = [arm for arm, row in decision.items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            for seed in a.seeds:
                for subject in range(1, 10):
                    if _existing(arm, subject, seed, a.U):
                        print("exists", arm, subject, seed, flush=True)
                        continue
                    run_job(subject, arm, seed, a.U,
                            log=lambda m, arm=arm, s=subject, seed=seed: print(
                                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen or --confirm")
    run_job(a.subject, a.arm, a.seed, a.U, log=print)


if __name__ == "__main__":
    main()
