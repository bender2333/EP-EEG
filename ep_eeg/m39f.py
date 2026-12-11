"""M39F: intra-lake inhibition, and PhysionetMI pretraining without alignment.

This file does not load a BCI IV-2a E session. IV-2a stays on T runs 0-3 / 4-5.
PhysionetMI subjects 1-9 are scored only on runs 12 and 14.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _outlet_lda, _train_wta, apply_wta, free_row_mass, sign_flip
from .m37e import phasic_of, split_sensory, _train_standardize, pack as pack_iv2a
from .m38e import _edf_path, _epoch_run

U = 1500
U_PRE = 1500
U_FT = 500
W_INH = -0.05
GAMMA_TARGET = 0.10
LAM = 0.05
N_SRC = 128
N_LOCAL = 36
PROTOCOL = 39
EXPECTED_TRIALS = 5818
ARM1 = "m39f_intralake_wta_m38e"
ARM2 = "m39f_physionet_noea_pretrain_u500"
IV2A_PACK = "m37e_m36e_wta_phasic_tonic_decay"
TRAIN_RUNS = (4, 6, 8, 10)
VAL_RUNS = (12, 14)
PRE_SUBJECTS = tuple(s for s in range(10, 110) if s not in (88, 92, 100))
TARGETS = tuple(range(1, 10))
LINE_M38 = 0.7141203703703703
LINE_EP = 0.4197530864197531
LINE_LDA = 0.4740740740740741
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334, 0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557, 0.7013888888888888,
            0.4861111111111111, 0.8819444444444443, 0.798611111111111, 0.8159722222222222]
M37_SEEDS = [
    [0.7395833333333334, 0.5104166666666666, 0.8541666666666666, 0.59375, 0.6979166666666666, 0.5208333333333334, 0.8645833333333334, 0.78125, 0.8333333333333334],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.5833333333333334, 0.6979166666666666, 0.5, 0.8541666666666666, 0.7916666666666666, 0.84375],
    [0.7604166666666666, 0.53125, 0.84375, 0.5729166666666666, 0.6875, 0.4895833333333333, 0.8958333333333334, 0.7916666666666666, 0.8020833333333334],
]
M37_MEAN = [0.7534722222222222, 0.517361111111111, 0.8541666666666666, 0.5833333333333334, 0.6944444444444443,
            0.5034722222222222, 0.8715277777777778, 0.7881944444444443, 0.826388888888889]
M37F_EP_SEEDS = [
    [0.3333333333333333, 0.4, 0.26666666666666666, 0.5, 0.36666666666666664, 0.16666666666666666, 0.7666666666666667, 0.5333333333333333, 0.43333333333333335],
    [0.36666666666666664, 0.3333333333333333, 0.26666666666666666, 0.5, 0.3333333333333333, 0.16666666666666666, 0.8, 0.5333333333333333, 0.4666666666666667],
    [0.36666666666666664, 0.36666666666666664, 0.3, 0.5, 0.36666666666666664, 0.16666666666666666, 0.7666666666666667, 0.5, 0.4666666666666667],
]
M37F_EP_MEAN = [0.35555555555555557, 0.3666666666666667, 0.27777777777777773, 0.5, 0.35555555555555557,
                0.16666666666666666, 0.7777777777777778, 0.5222222222222223, 0.45555555555555555]
M37F_LDA_MEAN = [0.4000000000000001, 0.6333333333333333, 0.26666666666666666, 0.5333333333333333, 0.3,
                 0.36666666666666664, 0.8666666666666667, 0.43333333333333335, 0.4666666666666666]
OUT = D.ROOT / "receipts" / "M39F"
CACHE = D.ROOT / "cache" / "M39F_physionet.npz"
READ = D.PATHS["read"]
WTA_PATH = 6


def prepare(init, inhibit=False):
    g = apply_wta(split_sensory(C21.build_sources(int(init), N_SRC)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=1e-4)
    if inhibit:
        g = set_intralake(g, W_INH)
    return g


def set_intralake(g, weight=W_INH):
    """Write one inhibitory value onto the existing within-lake pairs."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    local = g["path"] == D.PATHS["local_s"]
    if int(local.sum()) != N_LOCAL:
        raise RuntimeError(f"expected {N_LOCAL} intra-lake edges, got {int(local.sum())}")
    small = set(int(i) for i in g["small"].ravel())
    for i in np.flatnonzero(local):
        a, b = int(g["pre"][i]), int(g["post"][i])
        if a not in small or b not in small:
            raise RuntimeError("local_s edge leaves the small lakes")
        if int(np.where(g["small"] == a)[0][0]) != int(np.where(g["small"] == b)[0][0]):
            raise RuntimeError("local_s edge crosses lakes")
    eff[local] = float(weight)
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float).copy(),
    )
    return g


def fresh_outlet(g, init):
    """Restore readout and outlet-outlet edges to this init. Lakes stay."""
    fresh = prepare(init, inhibit=False)
    if not (np.array_equal(g["pre"], fresh["pre"]) and np.array_equal(g["post"], fresh["post"])
            and np.array_equal(g["path"], fresh["path"])):
        raise RuntimeError("fresh outlet topology does not match the pretrained graph")
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    mask = (g["path"] == READ) | (g["path"] == WTA_PATH)
    if int(mask.sum()) == 0:
        raise RuntimeError("the outlet has no edges")
    eff[mask] = np.asarray(fresh["lr"].brain.efficacy, float)[mask]
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float).copy(),
    )
    return g


def _require_init(g):
    cert = E.certificate_now(g)
    sym = E.symmetry_gap(g)
    rho = free_row_mass(g)
    if not cert.get("certified") or sym != 0.0 or rho > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho} sym={sym} cert={cert.get('certified')}")
    if float(g["lr"].config.decay) != 1e-4 or int(g["ns"]) != N_SRC:
        raise RuntimeError("graph does not match the preregistration")
    return cert, sym, rho


def epoch_run(subject, run):
    import mne
    if int(subject) in (88, 92, 100):
        raise RuntimeError(f"subject {subject} is excluded")
    path = _edf_path(subject, run)
    info = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    if abs(float(info.info["sfreq"]) - 160.0) > 1e-3:
        raise RuntimeError(f"subject {subject} run {run} sfreq {info.info['sfreq']}")
    x, y = _epoch_run(subject, run)
    if len(y) and x.shape[1:] != (22, 750):
        raise RuntimeError(f"subject {subject} run {run} shape {x.shape}")
    return x, y


def load_runs(subject, runs):
    xs, ys = [], []
    for run in runs:
        x, y = epoch_run(subject, run)
        if len(y):
            xs.append(x)
            ys.append(y)
    if not xs:
        raise RuntimeError(f"subject {subject} has no trials in {runs}")
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def _features(lap_tr, ytr, lap_va, bands, filters):
    raw_tr = C20.csp_logpower(lap_tr, filters, bands)
    raw_va = C20.csp_logpower(lap_va, filters, bands)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    ptr, pva, mu, std = _train_standardize(phasic_of(ztr), phasic_of(zva))
    meta = dict(meta)
    meta.update({
        "bands": [list(b) for b in bands], "lambda": LAM,
        "kind": "causal_ema_plus_phasic", "phasic_mean": mu, "phasic_std": std,
        "n_sources": N_SRC, "alignment": "none",
    })
    train = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    val = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    if train.shape[-1] != N_SRC:
        raise RuntimeError(f"expected {N_SRC} sources, got {train.shape[-1]}")
    return train, val, meta


def pack_segments(seg_tr, ytr, seg_va, yva, reg):
    ytr = np.asarray(ytr, np.int64)
    yva = np.asarray(yva, np.int64)
    if len(np.unique(ytr)) < 4:
        raise RuntimeError("CSP training split is missing a class")
    lap_tr = laplacian(np.asarray(seg_tr, np.float64))
    lap_va = laplacian(np.asarray(seg_va, np.float64))
    filters = fit_extremal(lap_tr, ytr, C20.BANDS8, reg=reg)
    train, val, meta = _features(lap_tr, ytr, lap_va, C20.BANDS8, filters)
    meta["reg"] = float(reg)
    return {
        "train": train, "val": val, "ytrain": ytr, "yval": yva,
        "filters": filters, "standardize": meta,
    }


def build_physionet(log=print):
    import mne
    mne.set_log_level("ERROR")
    blocks = []
    for subject in PRE_SUBJECTS:
        seg, y = load_runs(subject, TRAIN_RUNS)
        y = np.asarray(y, np.int64)
        if len(y) < 8 or len(np.unique(y)) < 4 or seg.shape[1:] != (22, 750):
            raise RuntimeError(f"S{subject:03d} is not usable: trials={len(y)}")
        blocks.append((int(subject), np.asarray(seg, np.float64), y))
        log(f"pre S{subject:03d} trials={len(y)}")
    if len(blocks) != 97:
        raise RuntimeError(f"expected 97 pretrain subjects, got {len(blocks)}")
    seg = np.concatenate([b[1] for b in blocks], 0)
    y = np.concatenate([b[2] for b in blocks], 0)
    if len(y) != EXPECTED_TRIALS:
        raise RuntimeError(f"expected {EXPECTED_TRIALS} pretrain trials, got {len(y)}")
    lap = laplacian(seg)
    del seg
    filters = fit_extremal(lap, y, C20.BANDS8, reg=GAMMA)
    parts, labels, owners = [], [], []
    offset = 0
    for subject, _, raw_y in blocks:
        n = len(raw_y)
        piece = lap[offset:offset + n]
        feat, _, _ = _features(piece, raw_y, piece[:1], C20.BANDS8, filters)
        parts.append(feat)
        labels.append(raw_y)
        owners.append(np.full(n, subject, np.int64))
        offset += n
    pre_x = np.concatenate(parts, 0)
    targets = {}
    for subject in TARGETS:
        seg_tr, ytr = load_runs(subject, TRAIN_RUNS)
        seg_va, yva = load_runs(subject, VAL_RUNS)
        packed = pack_segments(seg_tr, ytr, seg_va, yva, GAMMA_TARGET)
        targets[int(subject)] = packed
        log(f"target S{subject:03d} train={len(ytr)} val={len(yva)}")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": np.int64(PROTOCOL),
        "pre_x": pre_x, "pre_y": y, "pre_owner": np.concatenate(owners),
        "kept": np.asarray([b[0] for b in blocks], np.int64),
    }
    for subject, packed in targets.items():
        payload[f"tr_{subject:02d}"] = packed["train"]
        payload[f"va_{subject:02d}"] = packed["val"]
        payload[f"ytr_{subject:02d}"] = packed["ytrain"]
        payload[f"yva_{subject:02d}"] = packed["yval"]
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    log(f"pretrain trials={len(y)} subjects=97")
    return load_physionet()


def load_physionet():
    if not CACHE.is_file():
        import fcntl
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        lock = (CACHE.parent / "M39F_physionet.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not CACHE.is_file():
                return build_physionet()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    z = np.load(CACHE)
    if int(z["protocol"]) != PROTOCOL:
        raise RuntimeError("Physionet cache was built by a different protocol")
    if int(len(z["pre_y"])) != EXPECTED_TRIALS:
        raise RuntimeError("cached pretrain trial count is not 5818")
    probe = 64
    pool = {
        "train": np.asarray(z["pre_x"], np.float64),
        "val": np.asarray(z["pre_x"][:probe], np.float64),
        "ytrain": np.asarray(z["pre_y"], np.int64),
        "yval": np.asarray(z["pre_y"][:probe], np.int64),
        "kept": [int(v) for v in z["kept"]],
    }
    targets = {}
    for subject in TARGETS:
        targets[subject] = {
            "train": np.asarray(z[f"tr_{subject:02d}"], np.float64),
            "val": np.asarray(z[f"va_{subject:02d}"], np.float64),
            "ytrain": np.asarray(z[f"ytr_{subject:02d}"], np.int64),
            "yval": np.asarray(z[f"yva_{subject:02d}"], np.int64),
        }
    return {"pool": pool, "targets": targets}


def trial_mean_lda(packed):
    return D.lda_probe(packed["train"].mean(1), packed["ytrain"], packed["val"].mean(1), packed["yval"])


def _path(kind, arm, subject, seed, updates):
    return OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{updates}.json"


def _write(rec, g, packed, tr, t0, seal, log):
    from ep_eeg.m13_common import env_info, write_receipt
    wpath = OUT / "weights" / f"{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}_U{rec['U']}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
    )
    rec.update({
        "train": tr, "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    })
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        probes = _outlet_lda(g, packed)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(rec["U"]), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"],
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": probes,
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = _path(rec["kind"], rec["arm"], rec["subject"], rec["seed"], rec["U"])
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    return rec


def run_iv2a(subject, seed):
    path = _path("iv2a", ARM1, subject, seed, U)
    if path.is_file():
        print("exists", path, flush=True)
        return json.loads(path.read_text())
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m: print(f"[{ARM1} A{subject:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed = pack_iv2a(data, IV2A_PACK)
    g = prepare(21000 + 100 * int(subject) + int(seed), inhibit=True)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _require_init(g)
    local = g["path"] == D.PATHS["local_s"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    if not np.allclose(eff[local], W_INH):
        raise RuntimeError("intra-lake weights were overwritten before training")
    tr = _train_wta(g, packed, subject, seed, U, log)
    rec = {
        "stage": "M39F", "kind": "iv2a", "arm": ARM1, "subject": int(subject), "seed": int(seed),
        "U": U, "alpha": float(g["alpha"]), "n_sources": N_SRC, "decay": 1e-4,
        "w_inh": W_INH, "standardize": packed["standardize"], "cert_init": cert0,
        "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense, "corpus": "iv2a",
    }
    return _write(rec, g, packed, tr, t0, seal, log)


def _pretrain_meta_path(seed):
    return OUT / f"pretrain_s{seed}.json"


def ensure_pretrain(seed, pool, log):
    meta_path = _pretrain_meta_path(seed)
    weight = OUT / "weights" / f"pretrain_s{seed}.npz"
    if meta_path.is_file() and weight.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("protocol") == PROTOCOL and int(meta.get("seed", -1)) == int(seed):
            log("pretrain cache hit")
            return meta
    t0 = time.time()
    init = 39000 + int(seed)
    g = prepare(init, inhibit=False)
    xtr, _ = D._flat(pool, "train")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _require_init(g)
    tr = _train_wta(g, pool, 0, seed, U_PRE, lambda m: log(f"pre {m}"))
    cert1 = E.certificate_now(g)
    sym1 = E.symmetry_gap(g)
    if tr["crashed"] or not cert1.get("certified") or sym1 != 0.0:
        raise RuntimeError("pretrain lost its certificate or crashed")
    weight.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        weight, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
    )
    from ep_eeg.m13_common import write_receipt
    meta = {
        "protocol": PROTOCOL, "seed": int(seed), "U": U_PRE, "init": init,
        "shuffle_subject": 0, "kept": pool["kept"], "trials": int(len(pool["ytrain"])),
        "probe_trials": int(len(pool["yval"])), "probe": "first pretrain training trials",
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense": sense, "train": tr, "certified_end": True, "symmetry_end": sym1,
        "reg": GAMMA, "alignment": "none", "bands": [list(b) for b in C20.BANDS8],
        "wall_s": time.time() - t0,
    }
    write_receipt(meta_path, meta)
    log(f"pretrain done trials={meta['trials']} wall={meta['wall_s']:.1f}")
    return json.loads(meta_path.read_text())


def run_physionet_seed(seed):
    import mne
    mne.set_log_level("ERROR")
    data = load_physionet()
    log = lambda m: print(f"[{ARM2} s{seed}] {m}", flush=True)
    meta = ensure_pretrain(seed, data["pool"], log)
    weight = OUT / "weights" / f"pretrain_s{seed}.npz"
    init = 39000 + int(seed)
    for subject in TARGETS:
        path = _path("physionet", ARM2, subject, seed, U_FT)
        if path.is_file():
            log(f"exists A{subject:02d}")
            continue
        t0 = time.time()
        seal = D.seal_or_stop()
        packed = data["targets"][subject]
        g = prepare(init, inhibit=False)
        D.load_weights(g, weight)
        fresh_outlet(g, init)
        xtr, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xtr)
        cert0, sym0, rho0 = _require_init(g)
        slog = lambda m, s=subject: log(f"A{s:02d} {m}")
        tr = _train_wta(g, packed, subject, seed, U_FT, slog)
        rec = {
            "stage": "M39F", "kind": "physionet", "arm": ARM2, "subject": int(subject),
            "seed": int(seed), "U": U_FT, "U_pre": U_PRE, "alpha": float(g["alpha"]),
            "n_sources": N_SRC, "decay": 1e-4, "corpus": "physionet", "outlet": "fresh",
            "standardize": {"reg": GAMMA_TARGET, "bands": [list(b) for b in C20.BANDS8],
                            "alignment": "none", "runs_train": list(TRAIN_RUNS), "runs_val": list(VAL_RUNS)},
            "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
            "sense_condition": sense, "pretrain": meta, "same_input_lda": trial_mean_lda(packed),
            "class_note": "hands is class 3, not tongue",
        }
        _write(rec, g, packed, tr, t0, seal, slog)


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0 or rec.get("symmetry_init") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    phase = rec.get("train") or {}
    updates = max(int(phase.get("updates", 1)), 1)
    if phase.get("refused", 0) / updates > 0.02 or phase.get("crashed"):
        return False
    if rec.get("arm") == ARM2:
        pre = rec.get("pretrain") or {}
        ptr = pre.get("train") or {}
        pupdates = max(int(ptr.get("updates", 1)), 1)
        if not pre.get("certified_end") or pre.get("symmetry_end") != 0.0:
            return False
        if ptr.get("crashed") or ptr.get("refused", 0) / pupdates > 0.02:
            return False
    return True


def _load(kind, arm, subject, seed, updates):
    path = _path(kind, arm, subject, seed, updates)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _nine(kind, arm, seed, updates):
    accs = []
    for subject in TARGETS:
        rec = _load(kind, arm, subject, seed, updates)
        if rec is None or not valid_score(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _means(kind, arm, updates):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(kind, arm, seed, updates)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired_iv2a():
    out = {"arm": ARM1, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine("iv2a", ARM1, seed, U)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(np.mean(got)),
            "versus_m38": sign_flip(np.asarray(got) - np.asarray(M38_SEEDS[seed])),
            "versus_m37": sign_flip(np.asarray(got) - np.asarray(M37_SEEDS[seed])),
        }
    means = _means("iv2a", ARM1, U)
    if means is None:
        return out
    versus = sign_flip(means - np.asarray(M38_MEAN))
    versus37 = sign_flip(means - np.asarray(M37_MEAN))
    grand = float(means.mean())
    certs = all(valid_score(_load("iv2a", ARM1, s, seed, U)) for s in TARGETS for seed in (0, 1, 2))
    out.update({
        "subject_means": means.tolist(), "three_seed_mean": grand,
        "versus_m38": versus, "versus_m37": versus37, "certificates": certs,
        "crown": bool(certs and grand > LINE_M38 and versus["p"] < 0.05),
    })
    return out


def paired_physionet():
    out = {"arm": ARM2, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine("physionet", ARM2, seed, U_FT)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        recs = [_load("physionet", ARM2, s, seed, U_FT) for s in TARGETS]
        lda = [r["same_input_lda"]["acc_val"] for r in recs]
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(np.mean(got)), "lda": lda,
            "versus_m37f_ep": sign_flip(np.asarray(got) - np.asarray(M37F_EP_SEEDS[seed])),
            "versus_m37f_lda": sign_flip(np.asarray(got) - np.asarray(M37F_LDA_MEAN)),
        }
    means = _means("physionet", ARM2, U_FT)
    if means is None:
        return out
    versus_ep = sign_flip(means - np.asarray(M37F_EP_MEAN))
    versus_lda = sign_flip(means - np.asarray(M37F_LDA_MEAN))
    grand = float(means.mean())
    certs = all(valid_score(_load("physionet", ARM2, s, seed, U_FT)) for s in TARGETS for seed in (0, 1, 2))
    out.update({
        "subject_means": means.tolist(), "three_seed_mean": grand,
        "versus_m37f_ep": versus_ep, "versus_m37f_lda": versus_lda, "certificates": certs,
        "crown": bool(
            certs and grand > LINE_EP and grand > LINE_LDA
            and versus_ep["p"] < 0.05 and versus_lda["p"] < 0.05
        ),
    })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("iv2a")
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("physionet")
    p.add_argument("--seed", type=int, required=True)
    sub.add_parser("paired-iv2a")
    sub.add_parser("paired-physionet")
    a = ap.parse_args(argv)
    if a.cmd == "iv2a":
        run_iv2a(a.subject, a.seed)
    elif a.cmd == "physionet":
        run_physionet_seed(a.seed)
    elif a.cmd == "paired-iv2a":
        print(json.dumps(paired_iv2a()))
    else:
        print(json.dumps(paired_physionet()))


if __name__ == "__main__":
    main()
