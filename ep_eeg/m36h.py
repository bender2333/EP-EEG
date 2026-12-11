"""M36H: all 54 OpenBMI subjects, then transfer the cortical weights to IV-2a.

OpenBMI numbers are not IV-2a scores. IV-2a stays on T-session runs 0-3
and 4-5. This file does not load an E session.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import cohen_kappa_score

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import GAMMA, NEIGHBORS
from .m36e import RHO_CAP, _jsonable, _outlet_lda, _train_wta, free_row_mass, sign_flip
from .m37e import phasic_of, _train_standardize, pack as pack_phasic
from .m38e import ARM_SPLIT, CHANNELS, DECAY, M37_MEAN, M37_SEEDS, N_SRC, prepare

ARM_SCALE = "m36h_openbmi_54_session2"
ARM_XFER = "m36h_openbmi_pretrain_iv2a"
U = 1500
U_PRE = 1500
N_FILTERS = 8
N_SUBJECTS = 54
OPENBMI_URL = (
    "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/"
    "10.5524/100001_101000/100542/"
)
OPENBMI_ROOT = Path("/workspace/mne_data/OpenBMI")
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334,
     0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334,
     0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666,
     0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334,
     0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666,
     0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
            0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
            0.8159722222222222]
OUT = D.ROOT / "receipts" / "M36H"
PRE_CACHE = OUT / "openbmi_session1_features.npz"
READ_PATH = D.PATHS["read"]
WTA_PATH = 6


def openbmi_names():
    return tuple(name for name in CHANNELS if name != "FCz")


def openbmi_neighbors():
    names = openbmi_names()
    index = {name: i for i, name in enumerate(names)}
    table = []
    for name in names:
        old = [CHANNELS[j] for j in NEIGHBORS[CHANNELS.index(name)]]
        nbrs = [n for n in old if n in index]
        if name == "Fz":
            nbrs = ["FC1", "FC2"]
        if not nbrs:
            raise RuntimeError(f"{name} has no Laplacian neighbors")
        table.append(tuple(index[n] for n in nbrs))
    return tuple(table)


def laplacian_names(seg, names, table):
    seg = np.asarray(seg, float)
    if seg.shape[1] != len(names) or len(table) != len(names):
        raise ValueError("Laplacian width does not match the lead list")
    out = np.empty_like(seg)
    for i, nbrs in enumerate(table):
        out[:, i] = seg[:, i] - seg[:, list(nbrs)].mean(axis=1)
    return out


def fit_binary_csp(seg, y, bands, n_components=N_FILTERS, reg=GAMMA):
    from mne.decoding import CSP
    seg = np.asarray(seg, float)
    y = np.asarray(y, int)
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)
        csp = CSP(n_components=n_components, reg=reg, component_order="alternate",
                  transform_into="csp_space", log=None)
        csp.fit(x, y)
        w = np.asarray(csp.filters_, float)
        if w.shape[0] < n_components:
            raise RuntimeError(f"binary CSP returned {w.shape[0]} rows")
        filters.append(w[:n_components].copy())
    return np.stack(filters, 0)


def _openbmi_path(subject, session):
    name = f"sess{int(session):02d}_subj{int(subject):02d}_EEG_MI.mat"
    dest = OPENBMI_ROOT / f"session{int(session)}" / f"s{int(subject)}" / name
    deadline = time.time() + 3 * 60 * 60
    while True:
        if dest.is_file() and dest.stat().st_size > 100_000_000:
            size = dest.stat().st_size
            time.sleep(2)
            if dest.is_file() and dest.stat().st_size == size:
                return dest
        if time.time() > deadline:
            break
        time.sleep(15)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{OPENBMI_URL}session{int(session)}/s{int(subject)}/{name}"
    subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-o", str(dest), url], check=True)
    return dest


def _epoch_block(block, names):
    from scipy.signal import resample_poly
    x = np.asarray(block.x, float)
    chans = [str(c) for c in np.asarray(block.chan).ravel()]
    missing = [c for c in names if c not in chans]
    if missing:
        raise RuntimeError(f"OpenBMI block missing {missing}")
    pick = [chans.index(c) for c in names]
    y_dec = np.asarray(block.y_dec).ravel().astype(int)
    if set(np.unique(y_dec)) - {1, 2}:
        raise RuntimeError(f"unexpected OpenBMI labels {np.unique(y_dec)}")
    y = np.where(y_dec == 2, 0, 1).astype(np.int64)
    epochs = []
    for t in np.asarray(block.t).ravel().astype(int):
        chunk = x[t:t + 3000, pick]
        if chunk.shape != (3000, len(names)):
            raise RuntimeError(f"short OpenBMI epoch {chunk.shape}")
        epochs.append(resample_poly(chunk, 1, 4, axis=0))
    seg = np.transpose(np.stack(epochs, 0), (0, 2, 1))
    if seg.shape[1:] != (len(names), 750):
        raise RuntimeError(f"resampled epoch shape {seg.shape}")
    return np.ascontiguousarray(seg), y


def load_openbmi_session(subject, session):
    import scipy.io as sio
    names = openbmi_names()
    mat = sio.loadmat(_openbmi_path(subject, session), squeeze_me=True, struct_as_record=False)
    parts, labels = [], []
    for key in ("EEG_MI_train", "EEG_MI_test"):
        seg, y = _epoch_block(mat[key], names)
        parts.append(seg)
        labels.append(y)
    seg = np.concatenate(parts, 0)
    y = np.concatenate(labels, 0)
    if len(y) != 200:
        raise RuntimeError(f"subject {subject} session {session} has {len(y)} trials, not 200")
    return seg, y


def _with_phasic(raw_tr, raw_va, ytr, yva, filters, kind):
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta.update({
        "phasic_mean": mu, "phasic_std": std, "kind": kind,
        "bands": [list(b) for b in C20.BANDS8], "reg": GAMMA, "n_sources": N_SRC,
    })
    train = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    val = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    if train.shape[-1] != N_SRC:
        raise RuntimeError(f"expected {N_SRC} sources, got {train.shape[-1]}")
    return {
        "train": train, "val": val, "ytrain": np.asarray(ytr, int), "yval": np.asarray(yva, int),
        "filters": filters, "standardize": meta,
    }


def pack_subject(subject):
    names, table = openbmi_names(), openbmi_neighbors()
    seg_tr, ytr = load_openbmi_session(subject, 1)
    seg_va, yva = load_openbmi_session(subject, 2)
    lap_tr = laplacian_names(seg_tr, names, table)
    lap_va = laplacian_names(seg_va, names, table)
    filters = fit_binary_csp(lap_tr, ytr, C20.BANDS8)
    raw_tr = C20.csp_logpower(lap_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(lap_va, filters, C20.BANDS8)
    packed = _with_phasic(raw_tr, raw_va, ytr, yva, filters, "openbmi_binary_csp_phasic")
    packed["logvar_train"] = raw_tr.mean(axis=1)
    packed["logvar_val"] = raw_va.mean(axis=1)
    return packed


def _metrics(y, pred):
    y = np.asarray(y, int)
    pred = np.asarray(pred, int)
    n_correct = int((y == pred).sum())
    return {
        "acc": n_correct / len(y), "kappa": float(cohen_kappa_score(y, pred)),
        "n_correct": n_correct, "n": int(len(y)), "pred": pred.tolist(),
    }


def _lda(train, ytr, val, yva):
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(train, ytr)
    return _metrics(yva, clf.predict(val))


def baselines(packed):
    ytr, yva = packed["ytrain"], packed["yval"]
    return {
        "same_input_lda": _lda(packed["train"].mean(axis=1), ytr, packed["val"].mean(axis=1), yva),
        "fbcsp_logvar_lda": _lda(packed["logvar_train"], ytr, packed["logvar_val"], yva),
    }


def binary_from_outlets(means, y):
    pred = np.argmax(np.asarray(means)[:, :2], axis=1)
    return _metrics(y, pred)


def _binary_scores(g, packed):
    _, _, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    _, _, Ava, okva = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    return {
        "train": binary_from_outlets(D.trial_mean(Atr[:, :, g["out"]], oktr), packed["ytrain"]),
        "test": binary_from_outlets(D.trial_mean(Ava[:, :, g["out"]], okva), packed["yval"]),
    }


def sign_flip_counts(counts):
    """Exact two-sided sign-flip on integer paired differences."""
    counts = [int(v) for v in counts]
    n = len(counts)
    dist = {0: 1}
    for v in counts:
        nxt = {}
        for s, c in dist.items():
            if v == 0:
                nxt[s] = nxt.get(s, 0) + (c << 1)
            else:
                nxt[s + v] = nxt.get(s + v, 0) + c
                nxt[s - v] = nxt.get(s - v, 0) + c
        dist = nxt
    obs = abs(sum(counts))
    extreme = sum(c for s, c in dist.items() if abs(s) >= obs)
    win = sum(v > 0 for v in counts)
    loss = sum(v < 0 for v in counts)
    return {"p": extreme / (1 << n), "win": int(win), "loss": int(loss), "tie": int(n - win - loss),
            "count_sum": int(sum(counts))}


def accuracy_sign_flip(ep_correct, base_correct, n_trials):
    diff = [int(a) - int(b) for a, b in zip(ep_correct, base_correct)]
    stats = sign_flip_counts(diff)
    acc = np.asarray(diff, float) / float(n_trials)
    stats["mean"] = float(acc.mean())
    stats["sum"] = float(acc.sum())
    return stats


def snapshot_outlets(g):
    path = np.asarray(g["path"])
    mask = (path == READ_PATH) | (path == WTA_PATH)
    if int(mask.sum()) == 0:
        raise RuntimeError("no readout or outlet edges to reset")
    return {
        "eff": np.asarray(g["lr"].brain.efficacy, float).copy(),
        "bias": np.asarray(g["lr"].brain.bias, float).copy(),
        "mask": mask,
        "out": np.asarray(g["out"], int).copy(),
    }


def restore_outlets(g, snap):
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    eff[snap["mask"]] = snap["eff"][snap["mask"]]
    bias[snap["out"]] = snap["bias"][snap["out"]]
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=bias)


def _train_pre(g, packed, subject, seed, U, log):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow = []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    perm = None
    for u in range(U):
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"pre u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def build_pretrain(log=print):
    names, table = openbmi_names(), openbmi_neighbors()
    blocks = []
    for subject in range(1, N_SUBJECTS + 1):
        seg, y = load_openbmi_session(subject, 1)
        blocks.append((subject, laplacian_names(seg, names, table), y))
        log(f"session1 S{subject:02d} trials={len(y)}")
    lap = np.concatenate([b[1] for b in blocks], 0)
    y_all = np.concatenate([b[2] for b in blocks], 0)
    if len(y_all) != N_SUBJECTS * 200:
        raise RuntimeError(f"pretrain trials {len(y_all)}")
    filters = fit_binary_csp(lap, y_all, C20.BANDS8)
    parts, labels, owners = [], [], []
    for subject, seg, y in blocks:
        raw = C20.csp_logpower(seg, filters, C20.BANDS8)
        packed = _with_phasic(raw, raw[:1], y, y[:1], filters, "openbmi_pool_phasic")
        parts.append(packed["train"])
        labels.append(y)
        owners.append(np.full(len(y), subject, np.int64))
    x = np.concatenate(parts, 0)
    y = np.concatenate(labels, 0)
    owners = np.concatenate(owners, 0)
    PRE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRE_CACHE, x=x, y=y, owners=owners, filters=np.asarray(filters, float))
    log(f"pretrain cache trials={len(y)} width={x.shape[-1]}")
    return x, y


def pretrain_packed():
    if not PRE_CACHE.is_file():
        PRE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        lock = (OUT / "pretrain.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not PRE_CACHE.is_file():
                build_pretrain()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    z = np.load(PRE_CACHE)
    x = np.asarray(z["x"], np.float64)
    y = np.asarray(z["y"], np.int64)
    if x.shape[0] != N_SUBJECTS * 200 or x.shape[-1] != N_SRC:
        raise RuntimeError(f"pretrain cache shape {x.shape}")
    return {
        "train": x, "val": x[:8], "ytrain": y, "yval": y[:8],
        "filters": np.asarray(z["filters"], float),
        "standardize": {"kind": "openbmi_session1_pool", "n_sources": N_SRC, "n_trials": int(len(y))},
    }


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    acc = test.get("acc", float("nan"))
    if rec.get("arm") == ARM_SCALE and rec.get("binary"):
        acc = rec["binary"]["test"]["acc"]
    status = "crash" if rec.get("crashed") else "run"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM36H\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{float(acc):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec.get('U', U)} {rec['corpus']}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(row)
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _path(arm, subject, seed):
    return OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"


def _load(arm, subject, seed):
    path = _path(arm, subject, seed)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _check_init(g):
    cert = E.certificate_now(g)
    sym = E.symmetry_gap(g)
    rho = free_row_mass(g)
    if not cert.get("certified") or sym != 0.0 or rho > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho} sym={sym}")
    return cert, sym, rho


def _write(rec):
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = _path(rec["arm"], rec["subject"], rec["seed"])
    write_receipt(path, rec)
    _ledger(rec)
    return path


def run_scale(subject, seed):
    if _load(ARM_SCALE, subject, seed) is not None:
        print("exists", ARM_SCALE, subject, seed, flush=True)
        return
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_SCALE} S{s:02d} s{seed}] {m}", flush=True)
    from ep_eeg.m13_common import env_info
    t0 = time.time()
    seal = D.seal_or_stop()
    packed = pack_subject(subject)
    g = prepare(subject, seed, ARM_SPLIT)
    xtr, _ = D._flat(packed, "train")
    if g["ns"] != N_SRC or xtr.shape[1] != N_SRC or float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("graph does not match M38E arm 1")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _check_init(g)
    tr = _train_wta(g, packed, subject, seed, U, log)
    wpath = OUT / "weights" / f"{ARM_SCALE}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float))
    rec = {
        "stage": "M36H", "kind": "confirm", "arm": ARM_SCALE, "subject": int(subject),
        "seed": int(seed), "U": U, "corpus": "lee2019_mi", "alpha": float(g["alpha"]),
        "n_sources": int(g["ns"]), "decay": float(g["lr"].config.decay),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal, "wall_s": time.time() - t0,
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        te.pop("pred", None)
        rec["test"] = te
        rec["binary"] = _binary_scores(g, packed)
        rec["baselines"] = baselines(packed)
        rec["y"] = packed["yval"].tolist()
    path = _write(rec)
    shown = rec.get("binary", {}).get("test", {}).get("acc")
    log(f"DONE acc={shown} sym={rec['symmetry_gap']} -> {path}")


def run_transfer(subject, seed):
    if _load(ARM_XFER, subject, seed) is not None:
        print("exists", ARM_XFER, subject, seed, flush=True)
        return
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_XFER} A{s:02d} s{seed}] {m}", flush=True)
    t0 = time.time()
    seal = D.seal_or_stop()
    ext = pretrain_packed()
    g = prepare(subject, seed, ARM_SPLIT)
    if g["ns"] != N_SRC or float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("graph does not match M38E arm 1")
    xext, _ = D._flat(ext, "train")
    sense_ext = D.condition_sensory(g, xext)
    snap = snapshot_outlets(g)
    cert0, sym0, rho0 = _check_init(g)
    pre = _train_pre(g, ext, subject, seed, U_PRE, log)
    restore_outlets(g, snap)
    data = D.load_t(subject)
    packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    xft, _ = D._flat(packed, "train")
    if xft.shape[1] != N_SRC:
        raise RuntimeError(f"IV-2a width {xft.shape[1]}")
    sense_ft = D.condition_sensory(g, xft)
    cert_mid = E.certificate_now(g)
    sym_mid = E.symmetry_gap(g)
    if not cert_mid.get("certified") or sym_mid != 0.0:
        raise RuntimeError(f"graph lost its certificate after the outlet reset sym={sym_mid}")
    tr = _train_wta(g, packed, subject, seed, U, log) if not pre["crashed"] else {
        "crashed": True, "refused": 0, "updates": 0, "certified_end": False,
    }
    wpath = OUT / "weights" / f"{ARM_XFER}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float))
    rec = {
        "stage": "M36H", "kind": "confirm", "arm": ARM_XFER, "subject": int(subject),
        "seed": int(seed), "U": U, "U_pre": U_PRE, "corpus": "iv2a_T",
        "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "cert_init": cert0, "symmetry_init": sym0,
        "row_mass_init": rho0, "sense_external": sense_ext, "sense_finetune": sense_ft,
        "cert_finetune": cert_mid, "symmetry_finetune": sym_mid, "pretrain": pre, "train": tr,
        "crashed": bool(pre["crashed"] or tr["crashed"]),
        "certified_end": bool(tr.get("certified_end")), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal, "wall_s": time.time() - t0,
        "external_trials": int(len(ext["ytrain"])),
    }
    if not rec["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        te.pop("pred", None)
        rec["test"] = te
        rec["probes"] = _outlet_lda(g, packed)
        rec["y"] = packed["yval"].tolist()
    path = _write(rec)
    log(f"DONE acc={rec.get('test', {}).get('acc')} sym={rec['symmetry_gap']} -> {path}")


def _scale_rows(seed):
    rows = []
    for subject in range(1, N_SUBJECTS + 1):
        rec = _load(ARM_SCALE, subject, seed)
        if rec is None or rec.get("crashed") or rec.get("symmetry_gap") != 0.0:
            return None
        if not rec.get("certified_end") or not rec.get("cert_init", {}).get("certified"):
            return None
        rows.append(rec)
    return rows


def paired_scale():
    out = {"seeds": {}, "subject_mean": {"ready": False}}
    by_seed = []
    for seed in (0, 1, 2):
        rows = _scale_rows(seed)
        if rows is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        ep = [r["binary"]["test"]["n_correct"] for r in rows]
        lda = [r["baselines"]["same_input_lda"]["n_correct"] for r in rows]
        fbc = [r["baselines"]["fbcsp_logvar_lda"]["n_correct"] for r in rows]
        acc = [r["binary"]["test"]["acc"] for r in rows]
        by_seed.append((ep, lda, fbc, acc))
        out["seeds"][str(seed)] = {
            "ready": True, "acc": acc, "mean": float(np.mean(acc)),
            "versus_same_input_lda": accuracy_sign_flip(ep, lda, 200),
            "versus_fbcsp_logvar_lda": accuracy_sign_flip(ep, fbc, 200),
        }
    if len(by_seed) == 3:
        ep = [sum(by_seed[s][0][i] for s in range(3)) for i in range(N_SUBJECTS)]
        lda = [sum(by_seed[s][1][i] for s in range(3)) for i in range(N_SUBJECTS)]
        fbc = [sum(by_seed[s][2][i] for s in range(3)) for i in range(N_SUBJECTS)]
        acc = [sum(by_seed[s][3][i] for s in range(3)) / 3 for i in range(N_SUBJECTS)]
        out["subject_mean"] = {
            "ready": True, "acc": acc, "mean": float(np.mean(acc)),
            "versus_same_input_lda": accuracy_sign_flip(ep, lda, 600),
            "versus_fbcsp_logvar_lda": accuracy_sign_flip(ep, fbc, 600),
        }
    return out


def _nine(seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(ARM_XFER, subject, seed)
        if rec is None or rec.get("crashed") or rec.get("symmetry_gap") != 0.0:
            return None
        if not rec.get("certified_end") or not rec.get("cert_finetune", {}).get("certified"):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired_iv2a():
    out = {"seeds": {}, "subject_mean": {"ready": False}}
    rows = []
    for seed in (0, 1, 2):
        got = _nine(seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        rows.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m38e": sign_flip(got - np.asarray(M38_SEEDS[seed], float)),
            "versus_m37e": sign_flip(got - np.asarray(M37_SEEDS[seed], float)),
        }
    if len(rows) == 3:
        got_m = np.mean(np.stack(rows, 0), axis=0)
        out["subject_mean"] = {
            "ready": True, "acc": got_m.tolist(), "mean": float(got_m.mean()),
            "versus_m38e": sign_flip(got_m - np.asarray(M38_MEAN, float)),
            "versus_m37e": sign_flip(got_m - np.asarray(M37_MEAN, float)),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scale")
    a.add_argument("--subject", type=int, required=True)
    a.add_argument("--seed", type=int, required=True)
    b = sub.add_parser("transfer")
    b.add_argument("--subject", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    sub.add_parser("build-pretrain")
    sub.add_parser("paired-scale")
    sub.add_parser("paired-iv2a")
    args = ap.parse_args(argv)
    if args.cmd == "scale":
        if not 1 <= int(args.subject) <= N_SUBJECTS:
            raise SystemExit("subjects are 1..54")
        run_scale(args.subject, args.seed)
    elif args.cmd == "transfer":
        run_transfer(args.subject, args.seed)
    elif args.cmd == "build-pretrain":
        pretrain_packed()
    elif args.cmd == "paired-scale":
        print(json.dumps(paired_scale(), indent=2))
    else:
        print(json.dumps(paired_iv2a(), indent=2))


if __name__ == "__main__":
    main()
