"""M35H: four-class JAD on the M38E graph, and an OpenBMI benchmark.

IV-2a stays on T-session runs 0-3 and 4-5. OpenBMI numbers are a
separate corpus: session 1 trains, session 2 is the unseen day.
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from . import m38e as M38
from .m35e import GAMMA, NEIGHBORS, laplacian
from .m36e import RHO_CAP, _jsonable, _outlet_lda, _train_wta, free_row_mass, sign_flip
from .m37e import phasic_of, _train_standardize
from .m38e import (
    ARM_SPLIT, CHANNELS, DECAY, M37_MEAN, M37_SEEDS, N_SRC, prepare,
)

ARM_JAD = "m35h_jad_4class_on_m38e_split"
ARM_BMI = "m35h_openbmi_lee2019_m38e_flat"
U = 1500
N_FILTERS = 8
OPENBMI_SUBJECTS = tuple(range(1, 11))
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
OUT = D.ROOT / "receipts" / "M35H"


def pham_jad(covs, n_iter=30, eps=1e-8):
    """Pham joint diagonalization. Returns V with rows as spatial filters."""
    covs = 0.5 * (np.asarray(covs, float) + np.transpose(covs, (0, 2, 1)))
    k, n, _ = covs.shape
    V = np.eye(n)
    weight = np.full(k, 1.0 / k)
    limit = n * (n - 1) * eps
    for _it in range(n_iter):
        crit = 0.0
        for i in range(1, n):
            for j in range(i):
                c1 = covs[:, i, i]
                c2 = covs[:, j, j]
                cij = covs[:, i, j]
                g12 = float(np.sum(weight * (cij / c1)))
                g21 = float(np.sum(weight * (cij / c2)))
                omega21 = float(np.sum(weight * (c1 / c2)))
                omega12 = float(np.sum(weight * (c2 / c1)))
                omega = float(np.sqrt(max(omega12 * omega21, 0.0)))
                tmp = float(np.sqrt(omega21 / max(omega12, 1e-30)))
                tmp1 = (tmp * g12 + g21) / (omega + 1.0)
                tmp2 = (tmp * g12 - g21) / max(omega - 1.0, 1e-9)
                h12 = tmp1 + tmp2
                h21 = (tmp1 - tmp2) / tmp
                crit += k * (g12 * h12 + g21 * h21) / 2.0
                scale = 1.0 + np.sqrt(max(1.0 - h12 * h21, 0.0))
                tau = np.eye(2)
                tau[0, 1] = -h12 / scale
                tau[1, 0] = -h21 / scale
                pair = [i, j]
                covs[:, pair, :] = np.einsum("ab,kbc->kac", tau, covs[:, pair, :])
                covs[:, :, pair] = np.einsum("kab,bc->kac", covs[:, :, pair], tau.T)
                V[pair, :] = tau @ V[pair, :]
        if crit < limit:
            break
    return V


def _regularize(cov, gamma):
    p = cov.shape[0]
    return (1.0 - gamma) * cov + gamma * (np.trace(cov) / p) * np.eye(p)


def class_covariances(x, y, n_classes, gamma):
    """x is (trials, channels, time). Training trials only."""
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    p = x.shape[1]
    out = []
    for c in range(n_classes):
        xc = x[y == c]
        if len(xc) == 0:
            raise RuntimeError(f"class {c} is missing")
        flat = np.transpose(xc, (1, 0, 2)).reshape(p, -1)
        flat = flat - flat.mean(axis=1, keepdims=True)
        cov = (flat @ flat.T) / flat.shape[1]
        out.append(_regularize(cov, gamma))
    return np.stack(out, 0)


def mutual_info(filters, covs):
    lam = np.einsum("ij,cjk,ik->ci", filters, covs, filters)
    lam = np.maximum(lam, 1e-18)
    mix = lam.mean(axis=0)
    return 0.5 * np.log(mix) - 0.5 * np.log(lam).mean(axis=0)


def fit_jad(seg, y, bands, gamma=GAMMA, n_keep=N_FILTERS):
    seg = np.asarray(seg, float)
    y = np.asarray(y, int)
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)
        covs = class_covariances(x, y, 4, gamma)
        V = pham_jad(covs)
        score = mutual_info(V, covs)
        order = np.argsort(-score, kind="stable")[:n_keep]
        rows = V[order]
        rows = rows / np.linalg.norm(rows, axis=1)[:, None]
        filters.append(rows)
    out = np.stack(filters, 0)
    if out.shape[1] != n_keep:
        raise RuntimeError(f"expected {n_keep} JAD rows, got {out.shape}")
    return out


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


def pack_jad(data):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = laplacian(np.asarray(data["train"]["seg"], float))
    seg_va = laplacian(np.asarray(data["val"]["seg"], float))
    filters = fit_jad(seg_tr, ytr, C20.BANDS8, GAMMA)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    return _with_phasic(raw_tr, raw_va, ytr, data["val"]["y"], filters, "jad_phasic")


def openbmi_names():
    return tuple(name for name in CHANNELS if name != "FCz")


def openbmi_neighbors():
    names = openbmi_names()
    index = {name: i for i, name in enumerate(names)}
    old = {name: list(NEIGHBORS[i]) for i, name in enumerate(CHANNELS)}
    table = []
    for name in names:
        nbrs = [CHANNELS[j] for j in old[name] if CHANNELS[j] in index]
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
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        return dest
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
    times = np.asarray(block.t).ravel().astype(int)
    epochs = []
    for t in times:
        chunk = x[t:t + 3000, pick]
        if chunk.shape != (3000, len(names)):
            raise RuntimeError(f"short OpenBMI epoch {chunk.shape}")
        epochs.append(resample_poly(chunk, 1, 4, axis=0))
    seg = np.transpose(np.stack(epochs, 0), (0, 2, 1))
    if seg.shape[1:] != (len(names), 750):
        raise RuntimeError(f"resampled epoch shape {seg.shape}")
    return seg, y


def load_openbmi(subject):
    import scipy.io as sio
    names = openbmi_names()
    out = {}
    for session in (1, 2):
        mat = sio.loadmat(_openbmi_path(subject, session), squeeze_me=True, struct_as_record=False)
        parts, labels = [], []
        for key in ("EEG_MI_train", "EEG_MI_test"):
            seg, y = _epoch_block(mat[key], names)
            parts.append(seg)
            labels.append(y)
        out[session] = (np.concatenate(parts, 0), np.concatenate(labels, 0))
    return out


def pack_openbmi(subject):
    names, table = openbmi_names(), openbmi_neighbors()
    loaded = load_openbmi(subject)
    seg_tr, ytr = loaded[1]
    seg_va, yva = loaded[2]
    lap_tr = laplacian_names(seg_tr, names, table)
    lap_va = laplacian_names(seg_va, names, table)
    filters = fit_binary_csp(lap_tr, ytr, C20.BANDS8)
    raw_tr = C20.csp_logpower(lap_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(lap_va, filters, C20.BANDS8)
    packed = _with_phasic(raw_tr, raw_va, ytr, yva, filters, "openbmi_binary_csp_phasic")
    packed["logvar_train"] = raw_tr.mean(axis=1)
    packed["logvar_val"] = raw_va.mean(axis=1)
    return packed


def _lda(train, ytr, val, yva):
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(train, ytr)
    pred = clf.predict(val)
    return {"acc": float(accuracy_score(yva, pred)), "kappa": float(cohen_kappa_score(yva, pred))}


def baselines(packed):
    ytr, yva = packed["ytrain"], packed["yval"]
    same = _lda(packed["train"].mean(axis=1), ytr, packed["val"].mean(axis=1), yva)
    fbcsp = _lda(packed["logvar_train"], ytr, packed["logvar_val"], yva)
    return {"same_input_lda": same, "fbcsp_logvar_lda": fbcsp}


def binary_from_outlets(means, y):
    pred = np.argmax(np.asarray(means)[:, :2], axis=1)
    y = np.asarray(y, int)
    return {"acc": float(accuracy_score(y, pred)), "kappa": float(cohen_kappa_score(y, pred)),
            "pred": pred.tolist()}


def _binary_scores(g, packed):
    _, _, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    _, _, Ava, okva = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    return {
        "train": binary_from_outlets(D.trial_mean(Atr[:, :, g["out"]], oktr), packed["ytrain"]),
        "test": binary_from_outlets(D.trial_mean(Ava[:, :, g["out"]], okva), packed["yval"]),
    }


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    acc = test.get("acc", float("nan"))
    if rec.get("arm") == ARM_BMI and rec.get("binary"):
        acc = rec["binary"]["test"]["acc"]
    status = "crash" if rec.get("crashed") else "run"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM35H\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{float(acc):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec.get('U', U)} {rec['corpus']}\n")
    with path.open("a") as f:
        f.write(row)


def _path(arm, subject, seed):
    return OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"


def _load(arm, subject, seed):
    path = _path(arm, subject, seed)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _run_graph(arm, subject, seed, packed, log, corpus):
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    g = prepare(subject, seed, ARM_SPLIT)
    if g["ns"] != N_SRC or float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("graph does not match M38E arm 1")
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != N_SRC:
        raise RuntimeError(f"drive width {xtr.shape[1]}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    tr = _train_wta(g, packed, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M35H", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": U, "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
        "env": env_info(), "wall_s": time.time() - t0, "corpus": corpus,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": _outlet_lda(g, packed),
        })
        if arm == ARM_BMI:
            rec["binary"] = _binary_scores(g, packed)
            rec["baselines"] = baselines(packed)
    path = _path(arm, subject, seed)
    write_receipt(path, rec)
    _ledger(rec)
    shown = rec.get("binary", {}).get("test", {}).get("acc", rec.get("test", {}).get("acc"))
    log(f"DONE acc={shown} sym={rec['symmetry_gap']} -> {path}")
    return rec


def run_jad(subject, seed):
    if _load(ARM_JAD, subject, seed) is not None:
        print("exists", ARM_JAD, subject, seed, flush=True)
        return
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_JAD} A{s:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed = pack_jad(data)
    return _run_graph(ARM_JAD, subject, seed, packed, log, "iv2a_T")


def run_openbmi(subject, seed):
    if _load(ARM_BMI, subject, seed) is not None:
        print("exists", ARM_BMI, subject, seed, flush=True)
        return
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_BMI} S{s:02d} s{seed}] {m}", flush=True)
    packed = pack_openbmi(subject)
    return _run_graph(ARM_BMI, subject, seed, packed, log, "lee2019_mi")


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or rec.get("crashed") or not rec.get("certified_end"):
            return None
        if rec.get("symmetry_gap") != 0.0 or not rec.get("cert_init", {}).get("certified"):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired_iv2a():
    out = {"seeds": {}, "subject_mean": {"ready": False}}
    rows = []
    for seed in (0, 1, 2):
        got = _nine(ARM_JAD, seed)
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


def _ten(seed):
    accs, lda, fbcsp = [], [], []
    for subject in OPENBMI_SUBJECTS:
        rec = _load(ARM_BMI, subject, seed)
        if rec is None or "binary" not in rec:
            return None
        accs.append(rec["binary"]["test"]["acc"])
        lda.append(rec["baselines"]["same_input_lda"]["acc"])
        fbcsp.append(rec["baselines"]["fbcsp_logvar_lda"]["acc"])
    return np.asarray(accs, float), np.asarray(lda, float), np.asarray(fbcsp, float)


def paired_openbmi():
    out = {"seeds": {}, "subject_mean": {"ready": False}}
    rows, ldas, fbcs = [], [], []
    for seed in (0, 1, 2):
        got = _ten(seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        acc, lda, fbcsp = got
        rows.append(acc)
        ldas.append(lda)
        fbcs.append(fbcsp)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": acc.tolist(), "mean": float(acc.mean()),
            "versus_same_input_lda": sign_flip(acc - lda),
            "versus_fbcsp_logvar_lda": sign_flip(acc - fbcsp),
        }
    if len(rows) == 3:
        got_m = np.mean(np.stack(rows, 0), axis=0)
        lda_m = np.mean(np.stack(ldas, 0), axis=0)
        fbc_m = np.mean(np.stack(fbcs, 0), axis=0)
        out["subject_mean"] = {
            "ready": True, "acc": got_m.tolist(), "mean": float(got_m.mean()),
            "same_input_lda": lda_m.tolist(), "fbcsp_logvar_lda": fbc_m.tolist(),
            "versus_same_input_lda": sign_flip(got_m - lda_m),
            "versus_fbcsp_logvar_lda": sign_flip(got_m - fbc_m),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jad")
    j.add_argument("--subject", type=int, required=True)
    j.add_argument("--seed", type=int, required=True)
    b = sub.add_parser("openbmi")
    b.add_argument("--subject", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    sub.add_parser("paired-iv2a")
    sub.add_parser("paired-openbmi")
    a = ap.parse_args(argv)
    if a.cmd == "jad":
        run_jad(a.subject, a.seed)
    elif a.cmd == "openbmi":
        if int(a.subject) not in OPENBMI_SUBJECTS:
            raise SystemExit("OpenBMI subjects are 1..10")
        run_openbmi(a.subject, a.seed)
    elif a.cmd == "paired-iv2a":
        print(json.dumps(paired_iv2a(), indent=2))
    else:
        print(json.dumps(paired_openbmi(), indent=2))


if __name__ == "__main__":
    main()
