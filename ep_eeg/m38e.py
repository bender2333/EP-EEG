"""M38E: split the phasic lakes, and pretrain on PhysioNet imagery.

This file does not load a BCI IV-2a E session. The external corpus is
PhysioNet EEGMMIDB imagined runs, subjects 1 through 20.
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from dataclasses import replace
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import GAMMA, NEIGHBORS, fit_extremal, laplacian
from .m36e import (
    RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass, sign_flip,
)
from .m37e import DECAY, phasic_of, split_sensory, _train_standardize, pack as pack_phasic

U = 1500
U_PRE = 1500
CHECKS = (500, 1000, 1500)
CROWN_P = 0.05
LINE = 0.7102623456790123
ARM_SPLIT = "m38e_split_lakes_phasic_wta_u1500"
ARM_PRE = "m38e_physionet_pretrain_iv2a_u1500"
ARMS = (ARM_SPLIT, ARM_PRE)
N_SRC = 128
OUT = D.ROOT / "receipts" / "M38E"
CACHE = OUT / "physionet_features.npz"
CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4",
    "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
SUBJECTS = tuple(range(1, 21))
RUNS = (4, 8, 12, 6, 10, 14)
HAND_RUNS = (4, 8, 12)
# T1, T2 -> class index. Hands is 3, feet is 2. Hands is not tongue.
RUN_LABEL = {
    4: {"T1": 0, "T2": 1}, 8: {"T1": 0, "T2": 1}, 12: {"T1": 0, "T2": 1},
    6: {"T1": 3, "T2": 2}, 10: {"T1": 3, "T2": 2}, 14: {"T1": 3, "T2": 2},
}
CLASS_NAMES = ("left_hand", "right_hand", "feet", "hands")
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0/"
EDF_ROOT = Path("/workspace/mne_data/MNE-eegbci-data/files/eegmmidb/1.0.0")
RENAMES = {
    "AFZ": "AFz", "PZ": "Pz", "FPZ": "Fpz", "FCZ": "FCz", "FP1": "Fp1", "CZ": "Cz",
    "OZ": "Oz", "POZ": "POz", "IZ": "Iz", "CPZ": "CPz", "FP2": "Fp2", "FZ": "Fz",
}
M37_SEEDS = [
    [0.7395833333333334, 0.5104166666666666, 0.8541666666666666, 0.59375, 0.6979166666666666, 0.5208333333333334, 0.8645833333333334, 0.78125, 0.8333333333333334],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.5833333333333334, 0.6979166666666666, 0.5, 0.8541666666666666, 0.7916666666666666, 0.84375],
    [0.7604166666666666, 0.53125, 0.84375, 0.5729166666666666, 0.6875, 0.4895833333333333, 0.8958333333333334, 0.7916666666666666, 0.8020833333333334],
]
M37_MEAN = [0.7534722222222222, 0.517361111111111, 0.8541666666666666, 0.5833333333333334, 0.6944444444444443,
            0.5034722222222222, 0.8715277777777778, 0.7881944444444443, 0.826388888888889]


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, N_SRC)
    if arm == ARM_SPLIT:
        g = split_sensory(g)
    elif arm != ARM_PRE:
        raise ValueError(arm)
    g = apply_wta(g)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["arm_m38"] = arm
    return g


def _edf_path(subject, run):
    dest = EDF_ROOT / f"S{int(subject):03d}" / f"S{int(subject):03d}R{int(run):02d}.edf"
    if dest.is_file() and dest.stat().st_size > 100000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}S{int(subject):03d}/S{int(subject):03d}R{int(run):02d}.edf"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(dest), url],
        check=True,
    )
    if not dest.is_file() or dest.stat().st_size < 100000:
        raise RuntimeError(f"short download {dest}")
    return dest


def _epoch_run(subject, run):
    import mne
    raw = mne.io.read_raw_edf(_edf_path(subject, run), preload=True, verbose="ERROR")
    raw.rename_channels(lambda x: x.strip(".").upper())
    raw.rename_channels(RENAMES)
    missing = [c for c in CHANNELS if c not in raw.ch_names]
    if missing:
        raise RuntimeError(f"subject {subject} run {run} missing {missing}")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    wanted = {k: event_id[k] for k in RUN_LABEL[run] if k in event_id}
    if not wanted:
        return np.zeros((0, 22, 750)), np.zeros((0,), np.int64)
    epochs = mne.Epochs(
        raw, events, event_id=wanted, tmin=0.0, tmax=3.0 - 1.0 / 160.0,
        baseline=None, picks=list(CHANNELS), preload=True, verbose="ERROR",
    )
    epochs.resample(250.0, verbose="ERROR")
    x = np.asarray(epochs.get_data(), np.float64)
    if x.size and x.shape[1:] != (22, 750):
        raise RuntimeError(f"epoch shape {x.shape} is not (n, 22, 750)")
    code_to_name = {v: k for k, v in wanted.items()}
    y = np.asarray([RUN_LABEL[run][code_to_name[int(e[2])]] for e in epochs.events], np.int64)
    return x, y


def load_subject_epochs(subject):
    xs, ys = [], []
    for run in RUNS:
        x, y = _epoch_run(subject, run)
        if len(y):
            xs.append(x)
            ys.append(y)
    if not xs:
        return np.zeros((0, 22, 750)), np.zeros((0,), np.int64)
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def _one_subject_features(seg, y, filters):
    raw = C20.csp_logpower(seg, filters, C20.BANDS8)
    dummy = raw[:1]
    z, _, _ = C21.causal_adapt(raw, dummy, 0.05)
    phase = phasic_of(z)
    phase, _, _, _ = _train_standardize(phase, phase[:1])
    return np.ascontiguousarray(np.concatenate([z, phase], axis=-1)), np.asarray(y, np.int64)


def build_external(log=print):
    kept, dropped = [], []
    blocks = []
    for subject in SUBJECTS:
        try:
            seg, y = load_subject_epochs(subject)
        except Exception as exc:
            dropped.append({"subject": int(subject), "error": str(exc)})
            log(f"drop S{subject:03d}: {exc}")
            continue
        if len(y) < 8 or len(np.unique(y)) < 1:
            dropped.append({"subject": int(subject), "error": f"trials={len(y)}"})
            continue
        blocks.append((int(subject), seg, y))
        kept.append(int(subject))
        log(f"S{subject:03d} trials={len(y)} classes={sorted(set(y.tolist()))}")
    if len(kept) < 10:
        raise RuntimeError(f"only {len(kept)} PhysioNet subjects loaded")
    seg = np.concatenate([b[1] for b in blocks], 0)
    y = np.concatenate([b[2] for b in blocks], 0)
    if len(NEIGHBORS) != 22 or seg.shape[1] != 22:
        raise RuntimeError("channel count is not 22")
    lap = laplacian(seg)
    filters = fit_extremal(lap, y, C20.BANDS8, reg=GAMMA)
    parts, labels, owners = [], [], []
    offset = 0
    for subject, raw_seg, raw_y in blocks:
        n = len(raw_y)
        feat, yy = _one_subject_features(lap[offset:offset + n], raw_y, filters)
        if feat.shape[-1] != N_SRC:
            raise RuntimeError(f"external width {feat.shape[-1]}")
        parts.append(feat)
        labels.append(yy)
        owners.append(np.full(n, subject, np.int64))
        offset += n
    x = np.concatenate(parts, 0)
    y = np.concatenate(labels, 0)
    owners = np.concatenate(owners, 0)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE, x=x, y=y, owners=owners, filters=np.asarray(filters, float),
        kept=np.asarray(kept, np.int64),
    )
    (OUT / "physionet_dropped.json").write_text(json.dumps(dropped, indent=2))
    log(f"external trials={len(y)} subjects={kept}")
    return {"x": x, "y": y, "owners": owners, "filters": filters, "kept": kept, "dropped": dropped}


def external_packed():
    if not CACHE.is_file():
        import fcntl
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        lock = (OUT / "physionet.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not CACHE.is_file():
                build_external()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    z = np.load(CACHE)
    x = np.asarray(z["x"], np.float64)
    y = np.asarray(z["y"], np.int64)
    n_val = min(8, len(y))
    return {
        "train": x, "val": x[:n_val], "ytrain": y, "yval": y[:n_val],
        "filters": np.asarray(z["filters"], float),
        "kept": [int(v) for v in z["kept"]],
        "owners": np.asarray(z["owners"], np.int64),
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("arm") == ARM_PRE and not rec.get("cert_finetune", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    for key in ("train", "pretrain"):
        phase = rec.get(key)
        if phase is None:
            continue
        updates = max(int(phase.get("updates", 1)), 1)
        if phase.get("refused", 0) / updates > 0.02:
            return False
        if phase.get("crashed"):
            return False
    return True


def _finish(rec, g, packed, tr, t0, seal, log):
    from ep_eeg.m13_common import env_info, write_receipt
    wpath = OUT / "weights" / f"{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec.update({
        "train": tr, "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    })
    if not tr["crashed"]:
        import hashlib
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        probes = _outlet_lda(g, packed)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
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
    path = OUT / "confirm" / f"{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def run_job(subject, arm, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    g = prepare(subject, seed, arm)
    if float(g["lr"].config.decay) != DECAY or g["ns"] != N_SRC:
        raise RuntimeError("graph does not match the preregistration")
    pretrain = None
    rec_extra = {}
    if arm == ARM_SPLIT:
        data = D.load_t(subject)
        packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
        xtr, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xtr)
        train_log = log
    elif arm == ARM_PRE:
        ext = external_packed()
        xtr, _ = D._flat(ext, "train")
        sense_ext = D.condition_sensory(g, xtr)
        data = D.load_t(subject)
        packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
        train_log = lambda m: log(f"ft {m}")
        rec_extra["sense_external"] = sense_ext
        rec_extra["external_subjects"] = ext["kept"]
        rec_extra["external_trials"] = int(len(ext["ytrain"]))
        rec_extra["class_names"] = list(CLASS_NAMES)
    else:
        raise ValueError(arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != N_SRC:
        raise RuntimeError(f"drive width {xtr.shape[1]}")
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    if arm == ARM_PRE:
        pretrain = _train_wta(g, ext, subject, seed, U_PRE, lambda m: log(f"pre {m}"))
        xft, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xft)
        rec_extra["pretrain"] = pretrain
        rec_extra["sense_finetune"] = sense
        rec_extra["cert_finetune"] = E.certificate_now(g)
        if not rec_extra["cert_finetune"].get("certified") or E.symmetry_gap(g) != 0.0:
            raise RuntimeError("graph lost its certificate between the two corpora")
        tr = pretrain if pretrain["crashed"] else _train_wta(g, packed, subject, seed, U, train_log)
    else:
        sense = sense
        tr = _train_wta(g, packed, subject, seed, U, train_log)
    rec = {
        "stage": "M38E", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "U_pre": int(U_PRE) if arm == ARM_PRE else 0,
        "alpha": float(g["alpha"]), "n_sources": int(g["ns"]), "decay": float(g["lr"].config.decay),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "primary_u": 1500,
    }
    rec.update(rec_extra)
    return _finish(rec, g, packed, tr, t0, seal, log)


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") or not valid_score(rec) else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM38E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _at(rec, u):
    marks = [c for c in rec.get("train", {}).get("checkpoints", []) if int(c["u"]) == int(u)]
    if not marks:
        return None
    return float(marks[-1]["acc"])


def _nine(arm, seed, u=1500):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec):
            return None
        acc = _at(rec, u)
        if acc is None:
            return None
        accs.append(acc)
    return accs


def _subject_means(arm, u=1500):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed, u)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired(arm):
    out = {"arm": arm, "seeds": {}, "checkpoints": {}, "crown": False, "primary_u": 1500}
    for seed in (0, 1, 2):
        got = _nine(arm, seed, 1500)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float) - np.asarray(M37_SEEDS[seed], float)
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(np.mean(got)), "versus_m37": sign_flip(diff),
        }
    means = _subject_means(arm, 1500)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = sign_flip(means - np.asarray(M37_MEAN, float))
    grand = float(means.mean())
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": grand, "versus_m37": versus}
    out["crown"] = bool(grand > LINE and versus["p"] < CROWN_P)
    for u in CHECKS:
        mu = _subject_means(arm, u)
        if mu is None:
            out["checkpoints"][str(u)] = {"ready": False}
            continue
        out["checkpoints"][str(u)] = {
            "ready": True, "per_subject": mu.tolist(), "mean": float(mu.mean()),
            "versus_m37": sign_flip(mu - np.asarray(M37_MEAN, float)),
            "crowns": False,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    sub.add_parser("cache")
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if a.cmd == "cache":
        if CACHE.is_file():
            print("exists", CACHE)
            return
        build_external()
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed)


if __name__ == "__main__":
    main()
