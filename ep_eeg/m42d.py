"""M42D: twelve rhythm bands on IV-2a, and the M38E graph on Weibo2014.

IV-2a T-val is runs 0-3 train and runs 4-5 validation. Weibo numbers are a
separate corpus. The IV-2a E session is loaded only by a transfer job, after
the IV-2a arm has beaten M38E.
"""
from __future__ import annotations
import argparse, hashlib, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import mne
import numpy as np
from dataclasses import replace

mne.set_log_level("ERROR")
from scipy.io import loadmat
from scipy.signal import resample_poly, sosfiltfilt

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m26e import EPS
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass
from .m37e import DECAY, phasic_of, split_sensory, _train_standardize, pack as pack_phasic
from eval.preprocess import _SOS
from eval.t_only_bnci import CHANNEL_NAMES

U = 1500
LINE = 0.7141203703703703
ARM_RHYTHM = "m42d_multiscale_12band_on_m38e"
ARM_WEIBO = "m42d_weibo2014_m38e_4class"
ARMS = (ARM_RHYTHM, ARM_WEIBO)
BROAD = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (8.0, 30.0))
BANDS12 = tuple(C20.BANDS8) + BROAD
# Weibo trial is 8 s at 200 Hz. Imagery cue is at 3.0 s. The kept window is
# cue+0.5 s through cue+3.5 s, then the same 4-35 Hz filter as IV-2a.
WEIBO_FS = 200
WEIBO_NAMES = (
    "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6",
    "F8", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5",
    "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2",
    "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7",
    "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "CB1", "O1", "Oz", "O2", "CB2",
)
WEIBO_KEEP = {1: 0, 2: 1, 4: 2, 7: 3}  # left, right, feet, rest
WEIBO_CLASS = ("left_hand", "right_hand", "feet", "rest")
OUT = D.ROOT / "receipts" / "M42D"


def _phasic_block(raw_tr, raw_va, filters, kind, n_sources):
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta.update(phasic_mean=mu, phasic_std=std, reg=float(GAMMA), n_sources=int(n_sources),
                n_sub=11, kind=kind, bands=[list(b) for b in (BANDS12 if n_sources == 192 else C20.BANDS8)])
    train = np.concatenate([ztr, ptr], axis=-1)
    val = np.concatenate([zva, pva], axis=-1)
    return {
        "train": np.ascontiguousarray(train), "val": np.ascontiguousarray(val),
        "filters": filters, "standardize": meta,
    }


def pack_rhythm(data):
    """12-band tonic then phasic. The first 8 bands match the M38E pack columnwise."""
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = fit_extremal(seg_tr, ytr, BANDS12, reg=GAMMA)
    raw_tr = C20.csp_logpower(seg_tr, filters, BANDS12)
    raw_va = C20.csp_logpower(seg_va, filters, BANDS12)
    if raw_tr.shape[-1] != 96:
        raise RuntimeError(f"expected 96 tonic sources, got {raw_tr.shape[-1]}")
    packed = _phasic_block(raw_tr, raw_va, filters, ARM_RHYTHM, 192)
    packed["ytrain"] = ytr
    packed["yval"] = np.asarray(data["val"]["y"], int)
    return packed


def pack_m38e(data):
    packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    meta = dict(packed["standardize"])
    meta["kind"] = ARM_WEIBO
    packed = dict(packed)
    packed["standardize"] = meta
    return packed


def prepare(subject, seed, n_src):
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(split_sensory(C21.build_sources(init, int(n_src))))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def _weibo_mat(subject):
    from moabb.datasets import Weibo2014
    path = Weibo2014().data_path(int(subject))
    mat = loadmat(path, squeeze_me=True, struct_as_record=False, verify_compressed_data_integrity=False)
    cube = np.asarray(mat["data"], np.float64)
    labels = np.asarray(mat["label"]).ravel().astype(int)
    if cube.ndim != 3 or cube.shape[0] < 62 or cube.shape[1] != 1600 or len(labels) != cube.shape[2]:
        raise RuntimeError(f"unexpected Weibo subject {subject} shape {cube.shape} labels {labels.shape}")
    return cube, labels


def _weibo_window(trial):
    """(62, time) at 200 Hz -> (22, 750) at 250 Hz, imagery cue+0.5 to cue+3.5."""
    if trial.shape[1] < 1600:
        raise RuntimeError(f"Weibo trial is shorter than 8 s: {trial.shape[1]}")
    picks = [WEIBO_NAMES.index(name) for name in CHANNEL_NAMES[:22]]
    x = np.asarray(trial[:62][picks], np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    up = resample_poly(x, 5, 4, axis=1)
    if up.shape[1] < 1625:
        raise RuntimeError(f"resampled Weibo trial is {up.shape[1]} samples")
    filt = sosfiltfilt(_SOS, up, axis=1)
    return filt[:, 875:1625]


def _chronological_half(labels):
    """Earlier floor(n/2) trials of each kept class are train. File order is time order."""
    train, val = [], []
    y = np.asarray(labels, int)
    for code, new in WEIBO_KEEP.items():
        idx = np.flatnonzero(y == code)
        if len(idx) < 4:
            raise RuntimeError(f"class {code} has {len(idx)} trials")
        cut = len(idx) // 2
        train.append(idx[:cut])
        val.append(idx[cut:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


def load_weibo(subject):
    cube, labels = _weibo_mat(subject)
    tr_i, va_i = _chronological_half(labels)
    def take(idx):
        xs = np.stack([_weibo_window(cube[:, :, i]) for i in idx], axis=0)
        y = np.array([WEIBO_KEEP[int(labels[i])] for i in idx], int)
        return xs, y
    seg_tr, ytr = take(tr_i)
    seg_va, yva = take(va_i)
    mu = seg_tr.mean(axis=(0, 2), keepdims=True)
    sd = seg_tr.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return {
        "train": {"seg": (seg_tr - mu) / sd, "y": ytr},
        "val": {"seg": (seg_va - mu) / sd, "y": yva},
        "counts": {"train": int(len(ytr)), "val": int(len(yva))},
    }


def trial_logvar(seg, filters):
    """One log-variance per CSP filter on the full 750-sample trial."""
    seg = laplacian(np.asarray(seg, np.float64))
    parts = []
    for b, (lo, hi) in enumerate(C20.BANDS8):
        bp = D.bandpass(seg, lo, hi)
        for k in range(filters.shape[1]):
            proj = np.einsum("nct,c->nt", bp, filters[b, k])
            parts.append(np.log(EPS + np.var(proj, axis=-1)))
    return np.stack(parts, axis=-1)


def _baselines(data, packed):
    ytr = np.asarray(packed["ytrain"], int)
    yva = np.asarray(packed["yval"], int)
    same = D.lda_probe(packed["train"].mean(1), ytr, packed["val"].mean(1), yva)
    ftr = trial_logvar(data["train"]["seg"], packed["filters"])
    fva = trial_logvar(data["val"]["seg"], packed["filters"])
    fbcsp = D.lda_probe(ftr, ytr, fva, yva)
    return {"same_input_lda": same, "fbcsp_logvar_lda": fbcsp}


def run_job(subject, arm, seed, kind="confirm", data=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = load_weibo(subject) if arm == ARM_WEIBO else D.load_t(subject)
    if kind == "transfer":
        packed = pack_rhythm(data)
        n_src = 192
    elif arm == ARM_RHYTHM:
        packed = pack_rhythm(data)
        n_src = 192
    elif arm == ARM_WEIBO:
        packed = pack_m38e(data)
        n_src = 128
    else:
        raise ValueError(arm)
    g = prepare(subject, seed, n_src)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"] or packed["train"].shape[-1] != n_src:
        raise RuntimeError(f"drive {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    trained = _train_wta(g, packed, subject, seed, U, log)
    from ep_eeg.m13_common import env_info, write_receipt
    corpus = "Weibo2014" if arm == ARM_WEIBO else ("T_to_E" if kind == "transfer" else "IV2a_Tval")
    rec = {
        "stage": "M42D", "protocol": corpus, "subject": int(subject), "arm": arm,
        "seed": int(seed), "U": U, "n_sources": int(g["ns"]), "n_big": int(len(g["big"].ravel())),
        "decay": float(g["lr"].config.decay), "free_cap": float(RHO_CAP),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": _jsonable(cert0), "row_mass_init": rho0, "symmetry_init": sym0,
        "sense_condition": sense, "train": trained, "counts": data.get("counts"),
        "classes": list(WEIBO_CLASS) if arm == ARM_WEIBO else ["left_hand", "right_hand", "feet", "tongue"],
        "symmetry_gap": E.symmetry_gap(g), "crashed": bool(trained["crashed"]),
        "certified_end": bool(trained["certified_end"]), "e_seal": seal, "env": env_info(),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not trained["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        extra = {}
        if arm == ARM_WEIBO:
            extra["baselines"] = _baselines(data, packed)
        rec.update({
            "test": te, "train_score": tr_sc, "probes": _outlet_lda(g, packed),
            "pred": pred, "y": np.asarray(packed["yval"]).tolist(),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
            **extra,
        })
        log(f"DONE {corpus} acc={te['acc']:.4f}")
    folder = "weibo" if arm == ARM_WEIBO else ("transfer" if kind == "transfer" else "confirm")
    tag = "S" if arm == ARM_WEIBO else "A"
    write_receipt(OUT / folder / f"{arm}_{tag}{int(subject):02d}_s{int(seed)}_U{U}.json", rec)
    return rec


def _existing(folder, arm, subject, seed):
    tag = "S" if arm == ARM_WEIBO else "A"
    path = OUT / folder / f"{arm}_{tag}{int(subject):02d}_s{int(seed)}_U{U}.json"
    return path if path.is_file() else None


def _transfer_data(subject):
    from eval.holdout import load_e_session
    from eval import preprocess as P
    from ep_eeg.data import _runs_T
    os.environ["EPEEG_GATE"] = "1"
    runs_t = _runs_T(subject)
    runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
    pp = P.fit_preproc(runs_t)
    seg_t, y_t = P.epochs(runs_t, pp)
    seg_e, y_e = P.epochs(runs_e, pp)
    return {"train": {"seg": seg_t, "y": y_t}, "val": {"seg": seg_e, "y": y_e}}


def _run_missing(arm, kind="confirm"):
    subjects = range(1, 11) if arm == ARM_WEIBO else range(1, 10)
    folder = "weibo" if arm == ARM_WEIBO else ("transfer" if kind == "transfer" else "confirm")
    for seed in (0, 1, 2):
        for subject in subjects:
            if _existing(folder, arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            data = _transfer_data(subject) if kind == "transfer" else None
            run_job(subject, arm, seed, kind=kind, data=data, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} S{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    a = ap.parse_args(argv)
    if a.transfer:
        _run_missing(ARM_RHYTHM, kind="transfer")
        return
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm or --all or --transfer")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
