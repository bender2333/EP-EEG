"""M24C: one CSP on every subject's training runs, then optional pretraining.

Validation stays that subject's T runs 4-5. No E session is loaded.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m23c as C23
from . import m35e as E35

U = 1500
ARM_POOL = "m24c_pooled_train_csp_split_lakes"
ARM_PRE = "m24c_pooled_csp_cross_subject_pretrain"
ARMS = (ARM_POOL, ARM_PRE)
OUT = D.ROOT / "receipts" / "M24C"
M23_LINE = 0.6971450617283951
M23_SEEDS = [
    [0.71875, 0.4895833333333333, 0.8541666666666666, 0.5625, 0.7291666666666666,
     0.4270833333333333, 0.875, 0.7916666666666666, 0.78125],
    [0.75, 0.5208333333333334, 0.84375, 0.5729166666666666, 0.7291666666666666,
     0.4375, 0.8541666666666666, 0.78125, 0.7604166666666666],
    [0.75, 0.53125, 0.8229166666666666, 0.59375, 0.7083333333333334,
     0.4791666666666667, 0.8854166666666666, 0.8020833333333334, 0.7708333333333334],
]
M23_SUB = [0.7395833333333334, 0.513888888888889, 0.8402777777777777, 0.5763888888888888,
           0.7222222222222222, 0.4479166666666667, 0.8715277777777777, 0.7916666666666666,
           0.7708333333333334]


def other_subjects(target):
    target = int(target)
    if target not in range(1, 10):
        raise ValueError("subject must be 1..9")
    return [s for s in range(1, 10) if s != target]


def _train_block(data):
    seg = E35.laplacian(np.asarray(data["train"]["seg"], np.float64))
    y = np.asarray(data["train"]["y"], int)
    if seg.shape[0] != len(y):
        raise RuntimeError("train labels do not match train trials")
    return seg, y


def fit_pooled(subjects):
    """CSP on T runs 0-3 of every subject. Validation arrays are not read."""
    segs, ys = [], []
    for data in subjects:
        seg, y = _train_block(data)
        segs.append(seg)
        ys.append(y)
    shape = segs[0].shape[1:]
    if any(s.shape[1:] != shape for s in segs):
        raise RuntimeError("training segments do not share a shape")
    return E35.fit_extremal(np.concatenate(segs, 0), np.concatenate(ys, 0), C23.BANDS8, reg=E35.GAMMA)


def project_subject(data, filters):
    seg_tr = E35.laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = E35.laplacian(np.asarray(data["val"]["seg"], np.float64))
    raw_tr = C20.csp_logpower(seg_tr, filters, C23.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C23.BANDS8)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, C21.LAMBDA)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in C23.BANDS8]
    meta["reg"] = float(E35.GAMMA)
    meta["laplacian"] = True
    meta["csp_fit_on"] = "all_subjects_T_runs_0_3"
    meta["ema_scope"] = "within_subject"
    return {
        "train": ztr, "val": zva,
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": meta, "filters": filters,
    }


def _filters_path():
    return OUT / "pooled_filters.npz"


def load_or_fit_filters():
    path = _filters_path()
    if path.is_file():
        return np.load(path)["filters"]
    subjects = [D.load_t(s) for s in range(1, 10)]
    filters = fit_pooled(subjects)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, filters=filters)
    return filters


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "filters"}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _score_val(g, packed):
    te, te_feats = C23.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats = C23.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    return te, te_feats, tr_sc, tr_feats, pred


def run_job(subject, arm, seed, U=U):
    if arm not in ARMS:
        raise ValueError(arm)
    t0 = time.time()
    seal = D.seal_or_stop()
    filters = load_or_fit_filters()
    if filters.shape != (8, 8, 22):
        raise RuntimeError(f"pooled filters have shape {filters.shape}")
    target_raw = D.load_t(subject)
    target = project_subject(target_raw, filters)
    g = C23.prepare(subject, seed)
    if arm == ARM_PRE:
        blocks = []
        for other in other_subjects(subject):
            blocks.append(project_subject(D.load_t(other), filters))
        pre_x = np.concatenate([b["train"] for b in blocks], 0)
        pre_y = np.concatenate([b["ytrain"] for b in blocks], 0)
        cond_rows = pre_x.reshape(-1, pre_x.shape[-1])
        pre_packed = {
            "train": pre_x, "val": target["val"], "ytrain": pre_y, "yval": target["yval"],
        }
    else:
        cond_rows, _ = D._flat(target, "train")
        pre_packed = None
    sense = D.condition_sensory(g, cond_rows)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    if E.symmetry_gap(g) != 0.0:
        raise RuntimeError("init symmetry gap is not 0")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    pre_info = None
    if pre_packed is not None:
        log("pretrain")
        pre_tr = C20.train_job(g, pre_packed, subject, seed, U, log=log)
        pre_info = {"train": pre_tr, "crashed": bool(pre_tr["crashed"])}
        if not pre_tr["crashed"]:
            pre_te, _, _, _, _ = _score_val(g, target)
            pre_info["val_acc"] = pre_te["acc"]
            pre_info["val_kappa"] = pre_te["kappa"]
            log(f"pretrain val acc={pre_te['acc']}")
        if pre_tr["crashed"]:
            tr = pre_tr
        else:
            log("finetune")
            tr = C20.train_job(g, target, subject, seed, U, log=log)
    else:
        tr = C20.train_job(g, target, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath,
        eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=filters,
    )
    rec = {
        "stage": "M24C", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(target["standardize"]),
        "csp_fit_on": "all_subjects_T_runs_0_3", "pretrain_subjects": other_subjects(subject) if arm == ARM_PRE else [],
        "cert_init": cert0, "sense_condition": sense, "train": tr, "pretrain": _jsonable(pre_info) if pre_info else None,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats, tr_sc, tr_feats, pred = _score_val(g, target)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "rejected_trials": te["rejected_trials"],
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": target["yval"].tolist(),
            "probes": D.probes(tr_feats, target["ytrain"], te_feats, target["yval"]),
            "data_sha256": hashlib.sha256(np.ascontiguousarray(target["train"]).tobytes()
                                           + np.ascontiguousarray(target["val"]).tobytes()).hexdigest(),
        })
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} sym={rec['symmetry_gap']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM24C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} confirm\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _valid(rec):
    if not C20.valid_score(rec):
        return False
    pre = rec.get("pretrain")
    if rec["arm"] != ARM_PRE:
        return True
    if not pre or pre.get("crashed"):
        return False
    tr = pre.get("train") or {}
    updates = max(int(tr.get("updates", 1)), 1)
    return tr.get("refused", 0) / updates <= 0.02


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
        return {"m23c": M23_SUB, "m35e": C23.M35_SUB, "m21c": C23.M21_SUB}
    return {"m23c": M23_SEEDS[seed], "m35e": C23.M35_SEEDS[seed], "m21c": C23.M21_SEEDS[seed]}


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
            "versus": {name: C23.sign_flip(got - np.asarray(vec, float)) for name, vec in _bases(seed).items()},
        }
    ready = [v for v in rows if v is not None]
    out["three_seed_mean"] = None if len(ready) < 3 else float(np.mean([float(v.mean()) for v in ready]))
    if len(ready) == 3:
        sub = np.mean(np.stack(rows, 0), axis=0)
        versus = {name: C23.sign_flip(sub - np.asarray(vec, float)) for name, vec in _bases().items()}
        out["subject_mean"] = {"acc": sub.tolist(), "mean": float(sub.mean()), "versus": versus}
        out["crown"] = bool(out["three_seed_mean"] > M23_LINE and versus["m23c"]["p"] < 0.05)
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
        filters = load_or_fit_filters()
        print("filters", tuple(filters.shape), _filters_path(), flush=True)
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
