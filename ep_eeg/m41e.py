"""M41E: six-pair one-versus-one CSP, 192 sources, no tail average.

This file does not load a BCI IV-2a E session. A later holdout check is
allowed only by the preregistered 0.720 rule, and it lives in another file.
"""
from __future__ import annotations
import argparse, json, os, time, warnings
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
from .m35e import GAMMA, NEIGHBORS, laplacian
from .m36e import RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass, sign_flip
from .m37e import DECAY, _train_standardize, phasic_of, split_sensory
from .m38e import M37_MEAN, M37_SEEDS, RUNS, _epoch_run

U_RUN = 2000
U_PRE = 1500
PRIMARY_U = 1500
CHECKS = (1000, 1500, 2000)
CROWN_P = 0.05
LINE = 0.7102623456790123
SECONDARY = 0.720
READ_DECAY = 1e-3
READ_EXTRA = (1.0 - READ_DECAY) / (1.0 - DECAY)
ARM_OVO = "m41e_ovo6_evenodd_readoutdecay_u1500"
ARM_PRE = "m41e_ovo6_physionet60_evenodd_readoutdecay_u1500"
ARMS = (ARM_OVO, ARM_PRE)
N_TONIC = 96
N_SRC = 192
MIN_KEPT = 40
WTA_PATH = 6
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
OUT = D.ROOT / "receipts" / "M41E"
CACHE = OUT / "physionet60_ovo_features.npz"
SUBJECTS = tuple(range(1, 61))
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334, 0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557, 0.7013888888888888,
            0.4861111111111111, 0.8819444444444443, 0.798611111111111, 0.8159722222222222]


def prepare(subject, seed):
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(split_sensory(C21.build_sources(init, N_SRC)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def _parameters(g):
    return (np.asarray(g["lr"].brain.efficacy, float).copy(),
            np.asarray(g["lr"].brain.bias, float).copy())


def _write_parameters(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def decay_readout(g):
    eff, bias = _parameters(g)
    read = np.asarray(g["path"]) == D.PATHS["read"]
    if not np.any(read):
        raise RuntimeError("readout edges are missing")
    eff[read] *= READ_EXTRA
    _write_parameters(g, eff, bias)


def restore_outlet_and_sensory(g, eff0, bias0):
    eff, bias = _parameters(g)
    path = np.asarray(g["path"])
    restore = (path == D.PATHS["read"]) | (path == D.PATHS["sense"]) | (path == WTA_PATH)
    eff[restore] = np.asarray(eff0, float)[restore]
    out = np.asarray(g["out"], int)
    bias[out] = np.asarray(bias0, float)[out]
    _write_parameters(g, eff, bias)


def fit_ovo(seg, y, bands, reg=GAMMA):
    """Twelve rows per band: six pairs, largest eigenvalue then smallest."""
    from mne.decoding import CSP
    seg = np.asarray(seg, np.float64)
    y = np.asarray(y, int)
    if len(seg) != len(y):
        raise ValueError("CSP fit needs one label per training trial")
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)
        rows = []
        for a, b in PAIRS:
            m = (y == a) | (y == b)
            if len(np.unique(y[m])) < 2:
                raise RuntimeError(f"pair {(a, b)} is missing a class")
            yb = np.where(y[m] == a, 0, 1).astype(np.int64)
            csp = CSP(n_components=2, reg=reg, component_order="alternate", transform_into="csp_space", log=None)
            csp.fit(x[m], yb)
            w = np.asarray(csp.filters_, float)
            if w.shape[0] < 2:
                raise RuntimeError("alternate CSP returned fewer than two rows")
            rows.append(w[0].copy())
            rows.append(w[1].copy())
        filters.append(np.stack(rows, 0))
    out = np.stack(filters, 0)
    if out.shape[1] != 12:
        raise RuntimeError(f"expected 12 filters per band, got {out.shape[1]}")
    return out


def _join(tonic_tr, tonic_va, info):
    ptr, pva = phasic_of(tonic_tr), phasic_of(tonic_va)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(info)
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["pairs"] = [list(p) for p in PAIRS]
    meta["n_sources"] = N_SRC
    meta["kind"] = "ovo6_causal_phasic"
    train = np.ascontiguousarray(np.concatenate([tonic_tr, ptr], axis=-1))
    val = np.ascontiguousarray(np.concatenate([tonic_va, pva], axis=-1))
    if train.shape[-1] != N_SRC:
        raise RuntimeError(f"expected {N_SRC} sources, got {train.shape[-1]}")
    return train, val, meta


def pack_iv2a(data):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = laplacian(np.asarray(data["val"]["seg"], np.float64))
    if seg_tr.shape[1] != 22 or len(NEIGHBORS) != 22:
        raise RuntimeError("channel count is not 22")
    filters = fit_ovo(seg_tr, ytr, C20.BANDS8, GAMMA)
    raw_tr = C20.csp_logpower(seg_tr, filters, C20.BANDS8)
    raw_va = C20.csp_logpower(seg_va, filters, C20.BANDS8)
    ztr, zva, info = C21.causal_adapt(raw_tr, raw_va, 0.05)
    train, val, meta = _join(ztr, zva, info)
    return {
        "train": train, "val": val, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def _subject_block(seg, y, filters):
    raw = C20.csp_logpower(seg, filters, C20.BANDS8)
    z, _, info = C21.causal_adapt(raw, raw[:1], 0.05)
    train, _, meta = _join(z, z[:1], info)
    return train, np.asarray(y, np.int64), meta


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


def build_external(log=print):
    kept, dropped, blocks = [], [], []
    for subject in SUBJECTS:
        try:
            seg, y = load_subject_epochs(subject)
        except Exception as exc:
            dropped.append({"subject": int(subject), "error": str(exc)})
            log(f"drop S{subject:03d}: {exc}")
            continue
        if len(y) < 8 or len(np.unique(y)) < 4:
            dropped.append({"subject": int(subject), "error": f"trials={len(y)}"})
            continue
        blocks.append((int(subject), seg, y))
        kept.append(int(subject))
        log(f"S{subject:03d} trials={len(y)}")
    if len(kept) < MIN_KEPT:
        raise RuntimeError(f"only {len(kept)} PhysioNet subjects loaded")
    seg = np.concatenate([b[1] for b in blocks], 0)
    y = np.concatenate([b[2] for b in blocks], 0)
    lap = laplacian(seg)
    filters = fit_ovo(lap, y, C20.BANDS8, GAMMA)
    parts, labels, owners = [], [], []
    offset = 0
    counts = {int(c): int(np.sum(y == c)) for c in range(4)}
    for subject, _seg, raw_y in blocks:
        n = len(raw_y)
        feat, yy, _meta = _subject_block(lap[offset:offset + n], raw_y, filters)
        parts.append(feat)
        labels.append(yy)
        owners.append(np.full(n, subject, np.int64))
        offset += n
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE, x=np.concatenate(parts, 0), y=np.concatenate(labels, 0),
        owners=np.concatenate(owners, 0), filters=np.asarray(filters, float),
        kept=np.asarray(kept, np.int64),
    )
    (OUT / "physionet60_ovo_dropped.json").write_text(
        json.dumps({"dropped": dropped, "class_counts": counts}, indent=2))
    log(f"external trials={len(y)} subjects={len(kept)} classes={counts}")
    return counts


def external_packed():
    if not CACHE.is_file():
        import fcntl
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        lock = (OUT / "physionet60_ovo.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not CACHE.is_file():
                build_external()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    z = np.load(CACHE)
    x = np.asarray(z["x"], np.float64)
    y = np.asarray(z["y"], np.int64)
    return {
        "train": x, "val": x[:8], "ytrain": y, "yval": y[:8],
        "filters": np.asarray(z["filters"], float),
        "kept": [int(v) for v in z["kept"]],
    }


def _certs(g):
    return E.certificate_now(g), E.symmetry_gap(g)


def _train(g, packed, subject, seed, U, log, readout):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    primary = None
    held_weights = None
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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if readout:
                decay_readout(g)
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        step = u + 1
        if step == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if step in CHECKS and len(slow) == step:
            te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": step, "kind": "instant", "acc": te["acc"], "kappa": te["kappa"],
                          "settle_rate": te["settle_rate"]})
            log(f"instant u={step} acc={te['acc']}")
            if step == PRIMARY_U:
                full, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
                pred = full.pop("pred")
                tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
                tr_sc.pop("pred", None)
                cert, gap = _certs(g)
                full["u"] = PRIMARY_U
                full["averaged"] = False
                primary = {"test": full, "pred": pred, "train_score": tr_sc,
                           "probes": _outlet_lda(g, packed), "certified": bool(cert.get("certified")),
                           "symmetry": gap, "cert": cert}
                held_weights = _parameters(g)
        if step % 100 == 0 or step == U:
            log(f"u={step} refused={refused} t={time.time() - t0:.0f}")
    end_cert, end_gap = _certs(g)
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(end_cert.get("certified")),
        "symmetry_end": end_gap, "primary": primary, "held_weights": held_weights,
    }


def _save(g, arm, subject, seed, tag, filters):
    path = OUT / "weights" / f"{arm}_A{int(subject):02d}_s{int(seed)}_{tag}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    eff, bias = _parameters(g)
    np.savez_compressed(path, eff=eff, bias=bias, csp_filters=np.asarray(filters, float))
    return path


def valid_score(rec):
    if rec.get("crashed"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if not rec.get("cert_end", {}).get("certified", False):
        return False
    if not rec.get("cert_primary", {}).get("certified", False):
        return False
    if rec.get("symmetry_end") != 0.0 or rec.get("symmetry_primary") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if int(test.get("u", -1)) != PRIMARY_U or test.get("settle_rate", 0) < 0.98:
        return False
    for key in ("train", "pretrain"):
        phase = rec.get(key)
        if phase is None:
            continue
        updates = max(int(phase.get("updates", 1)), 1)
        if phase.get("refused", 0) / updates > 0.02 or phase.get("crashed"):
            return False
    return True


def run_job(subject, arm, seed):
    import hashlib
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    g = prepare(subject, seed)
    if float(g["lr"].config.decay) != DECAY or int(g["ns"]) != N_SRC:
        raise RuntimeError("graph does not match the preregistration")
    eff0, bias0 = _parameters(g)
    rec_extra = {}
    if arm == ARM_OVO:
        data = D.load_t(subject)
        packed = pack_iv2a(data)
        xtr, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xtr)
        cert0, sym0 = _certs(g)
        rho0 = free_row_mass(g)
    elif arm == ARM_PRE:
        ext = external_packed()
        xext, _ = D._flat(ext, "train")
        if xext.shape[1] != N_SRC:
            raise RuntimeError(f"external width {xext.shape[1]}")
        sense_ext = D.condition_sensory(g, xext)
        cert0, sym0 = _certs(g)
        rho0 = free_row_mass(g)
        if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"external init failed rho={rho0} sym={sym0}")
        pretrain = _train_wta(g, ext, subject, seed, U_PRE, lambda m: log(f"pre {m}"))
        restore_outlet_and_sensory(g, eff0, bias0)
        packed = pack_iv2a(D.load_t(subject))
        xft, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xft)
        cert_ft, sym_ft = _certs(g)
        if not cert_ft.get("certified") or sym_ft != 0.0:
            raise RuntimeError("graph lost its certificate when the outlet was reset")
        rec_extra = {
            "pretrain": pretrain, "external_subjects": ext["kept"],
            "external_trials": int(len(ext["ytrain"])), "sense_external": sense_ext,
            "cert_finetune": cert_ft,
            "transferred": ["local_s", "bridge", "local_b", "small_bias", "big_bias"],
            "reinitialized": ["sense", "read", "wta", "outlet_bias"],
        }
        if pretrain["crashed"]:
            tr = dict(pretrain)
            tr["primary"] = None
            tr["held_weights"] = None
            tr["symmetry_end"] = E.symmetry_gap(g)
            held = None
            held_weights = None
            packed_filters = packed["filters"]
            rec_extra["pretrain_crashed"] = True
        else:
            tr = None
    else:
        raise ValueError(arm)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    if arm == ARM_OVO or rec_extra.get("pretrain_crashed") is not True:
        tr = _train(g, packed, subject, seed, U_RUN, log if arm == ARM_OVO else (lambda m: log(f"ft {m}")), True)
        held = tr.pop("primary")
        held_weights = tr.pop("held_weights")
    end_eff, end_bias = _parameters(g)
    wpath = _save(g, arm, subject, seed, f"U{U_RUN}", packed["filters"])
    if held_weights is not None:
        _write_parameters(g, held_weights[0], held_weights[1])
        wpath = _save(g, arm, subject, seed, f"U{PRIMARY_U}", packed["filters"])
        _write_parameters(g, end_eff, end_bias)
    rec = {
        "stage": "M41E", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U_RUN), "U_pre": int(U_PRE) if arm == ARM_PRE else 0,
        "primary_u": PRIMARY_U, "read_decay": READ_DECAY, "cortical_decay": DECAY,
        "alpha": float(g["alpha"]), "n_sources": int(g["ns"]), "pairs": [list(p) for p in PAIRS],
        "decay": float(g["lr"].config.decay), "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"] or held is None),
        "cert_end": {"certified": bool(tr["certified_end"])}, "symmetry_end": tr["symmetry_end"],
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    rec.update(rec_extra)
    if held is not None:
        rec["cert_primary"] = held["cert"]
        rec["symmetry_primary"] = held["symmetry"]
        rec.update({
            "test": held["test"], "train_score": held["train_score"], "pred": held["pred"],
            "y": packed["yval"].tolist(), "probes": held["probes"],
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{PRIMARY_U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") or not valid_score(rec) else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM41E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['primary_u']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{PRIMARY_U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _instant(rec, u):
    marks = [c for c in rec.get("train", {}).get("checkpoints", [])
             if int(c["u"]) == int(u) and c.get("kind") == "instant"]
    if not marks:
        return None
    return float(marks[-1]["acc"])


def _nine(arm, seed, which="primary", u=None):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec):
            return None
        if which == "primary":
            accs.append(float(rec["test"]["acc"]))
        else:
            acc = _instant(rec, u)
            if acc is None:
                return None
            accs.append(acc)
    return accs


def _means(arm, which="primary", u=None):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed, which, u)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired(arm):
    out = {"arm": arm, "primary_u": PRIMARY_U, "seeds": {}, "checkpoints": {},
           "crown": False, "above_0_720": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed, "primary")
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        acc = np.asarray(got, float)
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(acc.mean()),
            "versus_m37": sign_flip(acc - np.asarray(M37_SEEDS[seed], float)),
            "versus_m38": sign_flip(acc - np.asarray(M38_SEEDS[seed], float)),
        }
    means = _means(arm, "primary")
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = sign_flip(means - np.asarray(M37_MEAN, float))
    grand = float(means.mean())
    out["three_seed"] = {
        "ready": True, "per_subject": means.tolist(), "mean": grand,
        "versus_m37": versus, "versus_m38": sign_flip(means - np.asarray(M38_MEAN, float)),
    }
    out["crown"] = bool(grand > LINE and versus["p"] < CROWN_P)
    out["above_0_720"] = bool(grand > SECONDARY)
    for u in CHECKS:
        mu = _means(arm, "instant", u)
        if mu is None:
            out["checkpoints"][str(u)] = {"ready": False}
            continue
        out["checkpoints"][str(u)] = {
            "ready": True, "per_subject": mu.tolist(), "mean": float(mu.mean()),
            "versus_m37": sign_flip(mu - np.asarray(M37_MEAN, float)),
            "versus_m38": sign_flip(mu - np.asarray(M38_MEAN, float)),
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
