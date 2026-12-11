"""M31E: a fixed Hjorth Laplacian on the seven-band carry, alone or beside CAR.

The neighbor table is the orthogonal 10-20 grid among the 22 IV-2a leads.
It is not estimated from data.
"""
from __future__ import annotations
import argparse, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as P
from .m29e import BANDS7

U = 1500
LINE = 0.7350
CROWN_DIFF = 0.025
# Index, name, orthogonal neighbors. Frozen in reports/M31E_prereg.md.
NEIGHBORS = (
    (3,), (2, 7), (1, 3, 8), (0, 2, 4, 9), (3, 5, 10), (4, 11), (7,),
    (6, 1, 8, 13), (7, 2, 9, 14), (8, 3, 10, 15), (9, 4, 11, 16), (10, 5, 12, 17),
    (11,), (7, 14), (13, 8, 15, 18), (14, 9, 16, 19), (15, 10, 17, 20), (16, 11),
    (14, 19), (18, 15, 20, 21), (19, 16), (19,),
)
M28_MEAN = [0.6423611111111112, 0.4305555555555556, 0.7083333333333334, 0.4513888888888889,
            0.3819444444444445, 0.3888888888888889, 0.763888888888889, 0.7569444444444443, 0.71875]
M29_MEAN = [0.7083333333333334, 0.47222222222222227, 0.6805555555555555, 0.4444444444444445,
            0.4791666666666667, 0.4479166666666667, 0.7534722222222222, 0.7847222222222222, 0.7256944444444443]
C_MEAN = [0.3819444444444445, 0.25, 0.3333333333333333, 0.25, 0.25, 0.28125, 0.28125,
          0.4895833333333333, 0.4270833333333333]
ARM_LAP = "m31e_laplacian_7band_u1500"
ARM_DUAL = "m31e_car_laplacian_dual_7band_u1500"
ARMS = (ARM_LAP, ARM_DUAL)
OUT = D.ROOT / "receipts" / "M31E"


def laplacian(seg):
    """(n, 22, time) -> same shape. Each lead minus the mean of its frozen neighbors."""
    seg = np.asarray(seg, np.float64)
    if seg.shape[1] != 22 or len(NEIGHBORS) != 22:
        raise ValueError("the Laplacian is defined on the 22 EEG leads")
    out = np.empty_like(seg)
    for i, nbrs in enumerate(NEIGHBORS):
        out[:, i] = seg[:, i] - seg[:, list(nbrs)].mean(axis=1)
    return out


def logpower_laplacian(seg, bands):
    """Band power after the Laplacian. No common-average step."""
    from eval.preprocess import subwindows
    seg = laplacian(seg)
    parts = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))
        power = np.mean(sw * sw, axis=-1)
        parts.append(np.log(L.EPS + power))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def features_of(seg, arm):
    if arm == ARM_LAP:
        return logpower_laplacian(seg, BANDS7)
    if arm == ARM_DUAL:
        car = P.logpower_raw(seg, BANDS7)
        lap = logpower_laplacian(seg, BANDS7)
        return np.ascontiguousarray(np.concatenate([car, lap], axis=-1))
    raise ValueError(arm)


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    n_bands = 7 if arm == ARM_LAP else 14
    g = P.build_bands(init, n_bands)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m31"] = arm
    return g


def pack_for(data, arm):
    raw_tr = features_of(data["train"]["seg"], arm)
    raw_va = features_of(data["val"]["seg"], arm)
    width = raw_tr.shape[-1]
    mean, std = P.fit_standardize(raw_tr.reshape(-1, width), width)
    return {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {"mean": mean, "std": std, "eps": L.EPS, "bands": [list(b) for b in BANDS7]},
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def run_job(subject, arm, seed, U=U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M31E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]),
        "standardize": standardize, "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            **({"confusion": te["confusion"]} if int(subject) == 1 else {}),
        }]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM31E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    report = {"line": LINE, "promote": [], "confirm": [], "arms": {}}
    passed = []
    for arm in ARMS:
        accs, certs, sym, details = [], [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            sym.append(rec["symmetry_gap"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "source_lda": rec["probes"]["source"]["acc_val"],
                            "big_lda": rec["probes"]["big"]["acc_val"]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        ok = bool(mean >= LINE and all(certs) and all(s == 0.0 for s in sym))
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "promote": ok, "details": details}
        if ok:
            passed.append((mean, arm))
            report["promote"].append(arm)
    if passed:
        top = max(mean for mean, _arm in passed)
        report["confirm"] = [arm for mean, arm in passed if mean == top]
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _subject_means(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired(arm):
    from scipy.stats import wilcoxon
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        out["seeds"][str(seed)] = None if got is None else {"acc": got, "mean": float(np.mean(got))}
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out

    def _pack(d):
        d = np.asarray(d, float)
        if np.allclose(d, 0):
            return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
        w = int((d > 1e-12).sum())
        loss = int((d < -1e-12).sum())
        return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
                "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

    versus = {
        "m28": _pack(means - np.asarray(M28_MEAN)),
        "m29": _pack(means - np.asarray(M29_MEAN)),
        "c": _pack(means - np.asarray(C_MEAN)),
    }
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": float(means.mean()), "versus": versus}
    m28 = versus["m28"]
    out["crown"] = bool(m28["mean"] >= CROWN_DIFF and m28["p"] < 0.05)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    sub.add_parser("decide")
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    kind = "screen" if a.cmd == "screen" else "confirm"
    seed = 0 if a.cmd == "screen" else a.seed
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
