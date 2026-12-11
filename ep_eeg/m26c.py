"""M26C: three cortical columns in one graph, and a few-shot calibration table.

No E session is loaded. Few-shot filters never see runs 4-5, or the runs
that are outside the calibration budget.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np
from dataclasses import replace

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _jsonable, _relearner, _train_wta, apply_wta, free_row_mass, sign_flip
from .m37e import DECAY, phasic_of, split_sensory, _train_standardize
from .m38e import M37_MEAN, M37_SEEDS

U = 1500
K = 3
READ_SCALE = 1.0 / 3.0
N_FULL = 192
ARM_K3 = "m26c_k3_supergraph"
ARM_S48 = "m26c_fewshot_scratch_48"
ARM_S96 = "m26c_fewshot_scratch_96"
ARM_P48 = "m26c_fewshot_pretrain_48"
ARM_P96 = "m26c_fewshot_pretrain_96"
ARMS = (ARM_K3, ARM_S48, ARM_S96, ARM_P48, ARM_P96)
FEW = {ARM_S48: 48, ARM_S96: 96, ARM_P48: 48, ARM_P96: 96}
PRE = {ARM_P48, ARM_P96}
OUT = D.ROOT / "receipts" / "M26C"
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
CORTICAL = (D.PATHS["local_s"], D.PATHS["bridge"], D.PATHS["local_b"])
FRESH = (D.PATHS["sense"], D.PATHS["read"], 6)


def other_subjects(target):
    target = int(target)
    if target not in range(1, 10):
        raise ValueError("subject must be 1..9")
    return [s for s in range(1, 10) if s != target]


def pretrain_counts():
    """1500 steps across eight subjects: the first four get 188, the last four 187."""
    return [188, 188, 188, 188, 187, 187, 187, 187]


def column_graph(seed):
    g = apply_wta(split_sensory(C21.build_sources(int(seed), 128)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def build_super(subject, seed):
    """Three independently initialized columns, one shared outlet, read scale 1/3."""
    base = 21000 + 100 * int(subject) + int(seed)
    cols = [column_graph(base + 1000 * k) for k in range(K)]
    g0 = cols[0]
    ns = 128
    small0 = np.asarray(g0["small"], int).ravel()
    big0 = np.asarray(g0["big"], int).ravel()
    out0 = np.asarray(g0["out"], int)
    if len(small0) != 12 or len(big0) != 12 or len(out0) != 4:
        raise RuntimeError("a column is not the M38E lake")
    small_set, big_set = set(small0.tolist()), set(big0.tolist())
    out_set = set(out0.tolist())

    def locate(idx, k):
        idx = int(idx)
        if idx < ns:
            return idx
        if idx in out_set:
            return 200 + int(np.where(out0 == idx)[0][0])
        if idx in small_set:
            return 128 + k * 24 + int(np.where(small0 == idx)[0][0])
        if idx in big_set:
            return 128 + k * 24 + 12 + int(np.where(big0 == idx)[0][0])
        raise RuntimeError(f"neuron {idx} is not in a column")

    pres, posts, effs, paths = [], [], [], []
    for k, g in enumerate(cols):
        eff = np.asarray(g["lr"].brain.efficacy, float)
        outs = set(int(i) for i in g["out"])
        for i, (a, b, p) in enumerate(zip(g["pre"], g["post"], g["path"])):
            a, b, p = int(a), int(b), int(p)
            if a in outs and b in outs:
                if k != 0:
                    continue
                pres.append(locate(a, k))
                posts.append(locate(b, k))
                effs.append(float(eff[i]))
                paths.append(p)
                continue
            weight = float(eff[i]) * READ_SCALE if p == D.PATHS["read"] else float(eff[i])
            pres.append(locate(a, k))
            posts.append(locate(b, k))
            effs.append(weight)
            paths.append(p)
    small = np.stack([np.arange(128 + k * 24, 128 + k * 24 + 12) for k in range(K)])
    big = np.stack([np.arange(128 + k * 24 + 12, 128 + k * 24 + 24) for k in range(K)])
    out = np.arange(200, 204)
    g = _relearner(
        ns, np.asarray(pres, np.int64), np.asarray(posts, np.int64), np.asarray(effs, float),
        np.asarray(paths, np.int64), small, big, out, D.ETA, np.full(ns, -1, int),
    )
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["columns"] = K
    return g


def pack_n(data, n_train):
    y_all = np.asarray(data["train"]["y"], int)
    seg_all = np.asarray(data["train"]["seg"], np.float64)
    if len(y_all) != N_FULL or seg_all.shape[0] != N_FULL:
        raise RuntimeError(f"expected {N_FULL} training trials, got {len(y_all)}")
    n_train = int(n_train)
    if n_train not in (48, 96, 192):
        raise ValueError(n_train)
    ytr = y_all[:n_train]
    seg_tr = laplacian(seg_all[:n_train])
    seg_va = laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = fit_extremal(seg_tr, ytr, C20.BANDS8, reg=GAMMA)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, C21.LAMBDA)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta.update({
        "phasic_mean": mu, "phasic_std": std, "n_train_trials": n_train,
        "reg": float(GAMMA), "laplacian": True, "csp_fit_on": f"first_{n_train}_train_trials",
    })
    return {
        "train": np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1)),
        "val": np.ascontiguousarray(np.concatenate([zva, pva], axis=-1)),
        "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def _feat_path(subject, n_train):
    return OUT / "features" / f"A{int(subject):02d}_n{int(n_train)}.npz"


def cached_pack(subject, n_train):
    path = _feat_path(subject, n_train)
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        return {
            "train": z["train"], "val": z["val"], "ytrain": z["ytrain"], "yval": z["yval"],
            "filters": z["filters"], "standardize": json.loads(str(z["meta"])),
        }
    packed = pack_n(D.load_t(subject), n_train)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, train=packed["train"], val=packed["val"], ytrain=packed["ytrain"], yval=packed["yval"],
        filters=packed["filters"], meta=json.dumps(_jsonable(packed["standardize"])),
    )
    return packed


def _by_edge(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return {(int(a), int(b)): float(w) for a, b, w in zip(g["pre"], g["post"], eff)}


def copy_paths(dst, src, path_ids):
    src_w = _by_edge(src)
    want = set(int(p) for p in path_ids)
    eff = np.asarray(dst["lr"].brain.efficacy, float).copy()
    for i, (a, b, p) in enumerate(zip(dst["pre"], dst["post"], dst["path"])):
        if int(p) in want:
            eff[i] = src_w[(int(a), int(b))]
    dst["lr"].brain = dst["lr"].brain.with_parameters(
        efficacy=eff, bias=np.zeros(dst["n"], float)
    )
    return dst


def score_pack(g, packed):
    te, _, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    tr, _, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    te.pop("pred", None)
    tr.pop("pred", None)

    def means(AA, ook, idx):
        return D.trial_mean(AA[:, :, np.asarray(idx, int)], ook)

    probes = {}
    for name, idx in (
        ("source", np.arange(g["ns"])),
        ("small", np.asarray(g["small"]).ravel()),
        ("big", np.asarray(g["big"]).ravel()),
        ("outlet", np.asarray(g["out"], int)),
    ):
        probes[name] = D.lda_probe(means(Atr, oktr, idx), packed["ytrain"], means(A, ok, idx), packed["yval"])
    return te, tr, probes


def _prepare_target(subject, seed, carried=None):
    fresh = column_graph(21000 + 100 * int(subject) + int(seed))
    if carried is None:
        return fresh
    copy_paths(carried, fresh, FRESH)
    return carried


def run_job(subject, arm, seed, U=U):
    if arm not in ARMS:
        raise ValueError(arm)
    t0 = time.time()
    seal = D.seal_or_stop()
    n_train = FEW.get(arm, N_FULL)
    target = cached_pack(subject, n_train)
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    pre_info = None
    if arm == ARM_K3:
        g = build_super(subject, seed)
    elif arm in PRE:
        others = other_subjects(subject)
        counts = pretrain_counts()
        g = None
        segments = []
        for other, steps in zip(others, counts):
            fresh = column_graph(31000 + 100 * int(other) + int(seed))
            g = fresh if g is None else copy_paths(g, fresh, FRESH)
            block = cached_pack(other, N_FULL)
            D.condition_sensory(g, D._flat(block, "train")[0])
            if E.symmetry_gap(g) != 0.0:
                raise RuntimeError("pretrain symmetry gap is not 0")
            log(f"pretrain A{other:02d} steps={steps}")
            part = _train_wta(g, block, subject, seed, steps, log)
            segments.append({"subject": int(other), "steps": int(steps), "crashed": bool(part["crashed"]),
                             "refused": int(part["refused"]), "updates": int(part["updates"])})
            if part["crashed"]:
                pre_info = {"segments": segments, "crashed": True}
                break
        else:
            g = _prepare_target(subject, seed, g)
            pre_info = {"segments": segments, "crashed": False}
    else:
        g = column_graph(21000 + 100 * int(subject) + int(seed))
    if pre_info and pre_info.get("crashed"):
        tr = {"crashed": True, "refused": 0, "updates": 0, "checkpoints": [], "certified_end": False}
        cert0, rho0 = {}, None
    else:
        sense = D.condition_sensory(g, D._flat(target, "train")[0])
        cert0 = E.certificate_now(g)
        rho0 = free_row_mass(g)
        sym0 = E.symmetry_gap(g)
        if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"init failed cert={cert0.get('certified')} sym={sym0} mass={rho0}")
        log("target")
        tr = _train_wta(g, target, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    if not (pre_info and pre_info.get("crashed")):
        np.savez_compressed(
            wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
            bias=np.asarray(g["lr"].brain.bias, float),
        )
    rec = {
        "stage": "M26C", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "n_train_trials": int(n_train), "n_sources": int(g["ns"]) if g is not None else None,
        "decay": DECAY, "read_scale": READ_SCALE if arm == ARM_K3 else 1.0,
        "columns": int(g.get("columns", 1)) if g is not None else None,
        "standardize": _jsonable(target["standardize"]),
        "cert_init": cert0 if not (pre_info and pre_info.get("crashed")) else {},
        "row_mass_init": rho0 if not (pre_info and pre_info.get("crashed")) else None,
        "train": tr, "pretrain": pre_info, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr.get("certified_end")),
        "symmetry_gap": None if tr["crashed"] else E.symmetry_gap(g),
        "weights": None if tr["crashed"] else str(wpath.relative_to(D.ROOT)),
        "e_seal": seal,
    }
    if not tr["crashed"]:
        te, tr_sc, probes = score_pack(g, target)
        rec["train"]["checkpoints"] = list(tr.get("checkpoints") or []) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te.get("confusion"), "rejected_trials": te.get("rejected_trials"),
        }]
        rec.update({"test": te, "train_score": tr_sc, "y": target["yval"].tolist(), "probes": probes})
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM26C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tn{rec['n_train_trials']} A{rec['subject']:02d}\n")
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
    if float(rec.get("row_mass_init") or 9) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    for seg in (rec.get("pretrain") or {}).get("segments") or []:
        updates = max(int(seg.get("updates", 1)), 1)
        if seg.get("crashed") or seg.get("refused", 0) / updates > 0.02:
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


def paired_k3():
    out = {"arm": ARM_K3, "seeds": {}}
    rows = []
    for seed in (0, 1, 2):
        got = _nine(ARM_K3, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            rows.append(None)
            continue
        got = np.asarray(got, float)
        rows.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m38e": sign_flip(got - np.asarray(M38_SEEDS[seed], float)),
            "versus_m37e": sign_flip(got - np.asarray(M37_SEEDS[seed], float)),
        }
    ready = [v for v in rows if v is not None]
    out["three_seed_mean"] = None if len(ready) < 3 else float(np.mean([float(v.mean()) for v in ready]))
    if len(ready) == 3:
        sub = np.mean(np.stack(rows, 0), axis=0)
        out["seed_std"] = float(np.std([float(v.mean()) for v in rows], ddof=0))
        out["subject_mean"] = {
            "acc": sub.tolist(), "mean": float(sub.mean()),
            "versus_m38e": sign_flip(sub - np.asarray(M38_SUB, float)),
            "versus_m37e": sign_flip(sub - np.asarray(M37_MEAN, float)),
        }
    return out


def paired_few(n_train):
    scratch = ARM_S48 if n_train == 48 else ARM_S96
    pre = ARM_P48 if n_train == 48 else ARM_P96
    out = {"n_train": n_train, "seeds": {}}
    rows_s, rows_p = [], []
    for seed in (0, 1, 2):
        a, b = _nine(scratch, seed), _nine(pre, seed)
        if a is None or b is None:
            out["seeds"][str(seed)] = {"ready": False}
            rows_s.append(None)
            rows_p.append(None)
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        rows_s.append(a)
        rows_p.append(b)
        out["seeds"][str(seed)] = {
            "ready": True, "scratch": a.tolist(), "pretrain": b.tolist(),
            "scratch_mean": float(a.mean()), "pretrain_mean": float(b.mean()),
            "pretrain_minus_scratch": sign_flip(b - a),
        }
    if all(v is not None for v in rows_s):
        sa = np.mean(np.stack(rows_s, 0), axis=0)
        sb = np.mean(np.stack(rows_p, 0), axis=0)
        out["subject_mean"] = {
            "scratch": sa.tolist(), "pretrain": sb.tolist(),
            "scratch_mean": float(sa.mean()), "pretrain_mean": float(sb.mean()),
            "pretrain_minus_scratch": sign_flip(sb - sa),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    sub.add_parser("paired")
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps({"k3": paired_k3(), "few48": paired_few(48), "few96": paired_few(96)}, indent=2))
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, U)


if __name__ == "__main__":
    main()
