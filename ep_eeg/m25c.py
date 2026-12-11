"""M25C: Euclidean alignment before a pooled CSP, or a causal cumulative window.

No BCI IV-2a E session is loaded. Validation trials do not enter R_s or CSP.fit.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from . import m26e as L
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _jsonable, _train_wta, apply_wta, free_row_mass, sign_flip
from .m37e import DECAY, phasic_of, split_sensory, _train_standardize
from .m38e import M37_MEAN, M37_SEEDS

U = 1500
N_SRC = 128
ARM_EA = "m25c_ea_pooled_csp_cross_subject"
ARM_CUM = "m25c_causal_cumulative_plus_phasic"
ARMS = (ARM_EA, ARM_CUM)
OUT = D.ROOT / "receipts" / "M25C"
M38_LINE = 0.7141203703703703
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5,
     0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334,
     0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666,
     0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_SUB = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
           0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
           0.8159722222222222]


def other_subjects(target):
    target = int(target)
    if target not in range(1, 10):
        raise ValueError("subject must be 1..9")
    return [s for s in range(1, 10) if s != target]


def reference_whiten(seg):
    """R^{-1/2} from training trials. seg is (trials, 22, time)."""
    seg = np.asarray(seg, np.float64)
    if seg.ndim != 3 or seg.shape[1] != 22:
        raise ValueError("EA needs (trials, 22, time)")
    cov = np.einsum("nit,njt->nij", seg, seg) / float(seg.shape[-1])
    R = cov.mean(axis=0)
    R = 0.5 * (R + R.T)
    eps = 1e-6 * float(np.trace(R)) / R.shape[0]
    R = R + eps * np.eye(R.shape[0])
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, 1e-12)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def apply_ea(seg, W):
    return np.einsum("ij,njt->nit", np.asarray(W, np.float64), np.asarray(seg, np.float64))


def subwindow_power(seg, filters, bands=C20.BANDS8):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for b, (lo, hi) in enumerate(bands):
        sw = subwindows(D.bandpass(seg, lo, hi))
        for k in range(filters.shape[1]):
            proj = np.einsum("nict,c->nit", sw, filters[b, k])
            parts.append(np.mean(proj * proj, axis=-1))
    return np.ascontiguousarray(np.stack(parts, axis=-1))


def cumulative_log(power):
    """log of the mean power from subwindow 0 through t. Later windows are unused."""
    power = np.asarray(power, np.float64)
    csum = np.cumsum(power, axis=1)
    count = np.arange(1, power.shape[1] + 1, dtype=np.float64)[None, :, None]
    return np.log(L.EPS + csum / count)


def _with_phasic(tonic_tr, tonic_va, filters, meta):
    ptr, pva = phasic_of(tonic_tr), phasic_of(tonic_va)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["n_sources"] = N_SRC
    return {
        "train": np.ascontiguousarray(np.concatenate([tonic_tr, ptr], axis=-1)),
        "val": np.ascontiguousarray(np.concatenate([tonic_va, pva], axis=-1)),
        "filters": filters, "standardize": meta,
    }


def pack_cumulative(data):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = fit_extremal(seg_tr, ytr, C20.BANDS8, reg=GAMMA)
    pow_tr = subwindow_power(seg_tr, filters)
    pow_va = subwindow_power(seg_va, filters)
    c_tr, c_va, mu, std = _train_standardize(cumulative_log(pow_tr), cumulative_log(pow_va))
    x_tr, x_va = np.log(L.EPS + pow_tr), np.log(L.EPS + pow_va)
    packed = _with_phasic(c_tr, c_va, filters, {
        "kind": "causal_cumulative_plus_phasic", "cumulative_mean": mu, "cumulative_std": std,
        "reg": float(GAMMA), "laplacian": True, "ea": False,
        "csp_fit_on": "target_T_runs_0_3",
    })
    # Phasic is defined on the raw log-power, not on the cumulative channel.
    ptr, pva = phasic_of(x_tr), phasic_of(x_va)
    ptr, pva, pmu, pstd = _train_standardize(ptr, pva)
    packed["train"] = np.ascontiguousarray(np.concatenate([c_tr, ptr], axis=-1))
    packed["val"] = np.ascontiguousarray(np.concatenate([c_va, pva], axis=-1))
    packed["standardize"]["phasic_mean"] = pmu
    packed["standardize"]["phasic_std"] = pstd
    packed["ytrain"] = ytr
    packed["yval"] = np.asarray(data["val"]["y"], int)
    if packed["train"].shape[-1] != N_SRC:
        raise RuntimeError(f"cumulative drive width {packed['train'].shape[-1]}")
    return packed


def _filters_path():
    return OUT / "ea_pooled_filters.npz"


def fit_ea_pooled():
    whites, segs, ys = [], [], []
    for subject in range(1, 10):
        data = D.load_t(subject)
        seg_tr = np.asarray(data["train"]["seg"], np.float64)
        W = reference_whiten(seg_tr)
        aligned = laplacian(apply_ea(seg_tr, W))
        y = np.asarray(data["train"]["y"], int)
        if aligned.shape[0] != len(y):
            raise RuntimeError("train labels do not match aligned trials")
        whites.append(W)
        segs.append(aligned)
        ys.append(y)
    if any(s.shape[1:] != segs[0].shape[1:] for s in segs):
        raise RuntimeError("aligned training segments do not share a shape")
    filters = fit_extremal(np.concatenate(segs, 0), np.concatenate(ys, 0), C20.BANDS8, reg=GAMMA)
    path = _filters_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, filters=filters, whiten=np.stack(whites, 0))
    return filters, np.stack(whites, 0)


def load_ea():
    path = _filters_path()
    if not path.is_file():
        return fit_ea_pooled()
    z = np.load(path)
    return z["filters"], z["whiten"]


def project_ea(data, subject, filters, whiten):
    W = whiten[int(subject) - 1]
    seg_tr = laplacian(apply_ea(data["train"]["seg"], W))
    seg_va = laplacian(apply_ea(data["val"]["seg"], W))
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, C21.LAMBDA)
    meta = dict(meta)
    meta.update({
        "kind": "ea_pooled_csp_phasic", "reg": float(GAMMA), "laplacian": True, "ea": True,
        "csp_fit_on": "all_subjects_EA_T_runs_0_3", "ema_scope": "within_subject",
    })
    packed = _with_phasic(ztr, zva, filters, meta)
    packed["ytrain"] = np.asarray(data["train"]["y"], int)
    packed["yval"] = np.asarray(data["val"]["y"], int)
    if packed["train"].shape[-1] != N_SRC:
        raise RuntimeError(f"EA drive width {packed['train'].shape[-1]}")
    return packed


def prepare(subject, seed):
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(split_sensory(C21.build_sources(init, N_SRC)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def _score(g, packed):
    te, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    te.pop("pred", None)
    tr_sc.pop("pred", None)
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(
        D.trial_mean(Atr[:, :, g["out"]], oktr), packed["ytrain"],
        D.trial_mean(A[:, :, g["out"]], ok), packed["yval"],
    )
    return te, tr_sc, probes


def run_job(subject, arm, seed, U=U):
    if arm not in ARMS:
        raise ValueError(arm)
    t0 = time.time()
    seal = D.seal_or_stop()
    if arm == ARM_EA:
        filters, whiten = load_ea()
        if filters.shape != (8, 8, 22) or whiten.shape != (9, 22, 22):
            raise RuntimeError(f"EA cache shapes {filters.shape} {whiten.shape}")
        target = project_ea(D.load_t(subject), subject, filters, whiten)
        blocks = [project_ea(D.load_t(s), s, filters, whiten) for s in other_subjects(subject)]
        pre_x = np.concatenate([b["train"] for b in blocks], 0)
        pre_y = np.concatenate([b["ytrain"] for b in blocks], 0)
        cond = pre_x.reshape(-1, pre_x.shape[-1])
        pre_packed = {"train": pre_x, "val": target["val"], "ytrain": pre_y, "yval": target["yval"]}
    else:
        target = pack_cumulative(D.load_t(subject))
        filters = target["filters"]
        pre_packed = None
        cond, _ = D._flat(target, "train")
    g = prepare(subject, seed)
    if g["ns"] != N_SRC or float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("graph does not match the M38E arm-1 readout")
    sense = D.condition_sensory(g, cond)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init failed cert={cert0.get('certified')} sym={sym0} mass={rho0}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    pre_info = None
    if pre_packed is not None:
        log("pretrain")
        pre_tr = _train_wta(g, pre_packed, subject, seed, U, log)
        pre_info = {"train": pre_tr, "crashed": bool(pre_tr["crashed"])}
        if pre_tr["crashed"]:
            tr = pre_tr
        else:
            pre_te, _, _ = _score(g, target)
            pre_info["val_acc"] = pre_te["acc"]
            pre_info["val_kappa"] = pre_te["kappa"]
            log(f"pretrain val acc={pre_te['acc']}")
            log("finetune")
            tr = _train_wta(g, target, subject, seed, U, log)
    else:
        tr = _train_wta(g, target, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float), csp_filters=np.asarray(filters, float),
    )
    rec = {
        "stage": "M25C", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]), "decay": DECAY,
        "standardize": _jsonable(target["standardize"]),
        "cert_init": cert0, "symmetry_gap_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "pretrain": _jsonable(pre_info) if pre_info else None,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, tr_sc, probes = _score(g, target)
        rec["train"]["checkpoints"] = list(tr.get("checkpoints") or []) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te.get("confusion"), "rejected_trials": te.get("rejected_trials"),
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "y": target["yval"].tolist(), "probes": probes,
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(target["train"]).tobytes() + np.ascontiguousarray(target["val"]).tobytes()
            ).hexdigest(),
        })
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} sym={rec['symmetry_gap']} mass={rho0:.4f} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM25C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} confirm\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def _valid(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    pre = rec.get("pretrain")
    if rec["arm"] == ARM_EA:
        if not pre or pre.get("crashed"):
            return False
        ptr = pre.get("train") or {}
        pu = max(int(ptr.get("updates", 1)), 1)
        if ptr.get("refused", 0) / pu > 0.02:
            return False
    return True


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not _valid(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _bases(seed=None):
    if seed is None:
        return {"m38e": M38_SUB, "m37e": M37_MEAN}
    return {"m38e": M38_SEEDS[seed], "m37e": M37_SEEDS[seed]}


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            rows.append(None)
            continue
        got = np.asarray(got, float)
        rows.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus": {name: sign_flip(got - np.asarray(vec, float)) for name, vec in _bases(seed).items()},
        }
    ready = [v for v in rows if v is not None]
    out["three_seed_mean"] = None if len(ready) < 3 else float(np.mean([float(v.mean()) for v in ready]))
    if len(ready) == 3:
        sub = np.mean(np.stack(rows, 0), axis=0)
        versus = {name: sign_flip(sub - np.asarray(vec, float)) for name, vec in _bases().items()}
        out["subject_mean"] = {"acc": sub.tolist(), "mean": float(sub.mean()), "versus": versus}
        out["crown"] = bool(out["three_seed_mean"] > M38_LINE and versus["m38e"]["p"] < 0.05)
    else:
        out["crown"] = False
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit")
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        filters, whiten = load_ea() if _filters_path().is_file() else fit_ea_pooled()
        print("filters", tuple(filters.shape), "whiten", tuple(whiten.shape), flush=True)
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, U)


if __name__ == "__main__":
    main()
