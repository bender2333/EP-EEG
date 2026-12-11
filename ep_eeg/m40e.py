"""M40E: Polyak tail averages and a stronger readout decay.

Arm 1 is the M38E even/odd graph trained from scratch. Arm 2 pretrains
that graph on PhysioNet subjects 1–60, then fine-tunes on BCI IV-2a.
This file does not load a BCI IV-2a E session.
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
from .m35e import GAMMA, NEIGHBORS, fit_extremal, laplacian
from .m36e import (
    RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass, sign_flip,
)
from .m37e import DECAY, pack as pack_phasic, split_sensory
from .m38e import (
    CLASS_NAMES, M37_MEAN, M37_SEEDS, RUNS, _epoch_run, _one_subject_features,
)

U_RUN = 1500
U_PRE = 1500
CHECKS = (500, 1000, 1500)
CROWN_P = 0.05
LINE = 0.7102623456790123
SECONDARY = 0.720
READ_DECAY = 1e-3
READ_EXTRA = (1.0 - READ_DECAY) / (1.0 - DECAY)
ARM_AVG = "m40e_evenodd_polyak750_readoutdecay_u1500"
ARM_PRE = "m40e_physionet60_evenodd_polyak500_readoutdecay_u1000"
ARMS = (ARM_AVG, ARM_PRE)
# Inclusive iterate windows. The count is hi - lo + 1.
WINDOW = {ARM_AVG: (750, 1500), ARM_PRE: (500, 1000)}
PRIMARY_U = {ARM_AVG: 1500, ARM_PRE: 1000}
N_SRC = 128
MIN_KEPT = 40
WTA_PATH = 6
OUT = D.ROOT / "receipts" / "M40E"
CACHE = OUT / "physionet60_features.npz"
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
    """Bring readout edges to a per-step factor of (1 - 1e-3). Cortical decay already ran."""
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


class TailMean:
    def __init__(self, lo, hi):
        self.lo, self.hi = int(lo), int(hi)
        self.n = 0
        self.eff = None
        self.bias = None

    def add(self, step, eff, bias):
        if step < self.lo or step > self.hi:
            return
        eff = np.asarray(eff, float)
        bias = np.asarray(bias, float)
        self.n += 1
        if self.n == 1:
            self.eff = eff.copy()
            self.bias = bias.copy()
        else:
            self.eff += (eff - self.eff) / self.n
            self.bias += (bias - self.bias) / self.n

    def mean(self):
        expect = self.hi - self.lo + 1
        if self.n != expect:
            raise RuntimeError(f"tail average saw {self.n} iterates, expected {expect}")
        return self.eff.copy(), self.bias.copy()


def _certs(g):
    cert = E.certificate_now(g)
    return cert, E.symmetry_gap(g)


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
        if len(y) < 8:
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
    filters = fit_extremal(lap, y, C20.BANDS8, reg=GAMMA)
    parts, labels, owners = [], [], []
    offset = 0
    counts = {int(c): int(np.sum(y == c)) for c in range(4)}
    for subject, _seg, raw_y in blocks:
        n = len(raw_y)
        feat, yy = _one_subject_features(lap[offset:offset + n], raw_y, filters)
        if feat.shape[-1] != N_SRC or len(NEIGHBORS) != 22:
            raise RuntimeError("external feature width")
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
    (OUT / "physionet60_dropped.json").write_text(json.dumps({"dropped": dropped, "class_counts": counts}, indent=2))
    log(f"external trials={len(y)} subjects={len(kept)} classes={counts}")
    return counts


def external_packed():
    if not CACHE.is_file():
        import fcntl
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        lock = (OUT / "physionet60.lock").open("a")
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
    }


def _train(g, packed, subject, seed, U, log, readout, tail, primary_at):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    primary = None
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
        eff, bias = _parameters(g)
        if tail is not None:
            tail.add(step, eff, bias)
        if step in CHECKS and len(slow) == step:
            te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": step, "kind": "instant", "acc": te["acc"], "kappa": te["kappa"],
                          "settle_rate": te["settle_rate"]})
            log(f"instant u={step} acc={te['acc']}")
        if tail is not None and step == int(primary_at) and len(slow) == step:
            cur = (eff, bias)
            avg_eff, avg_bias = tail.mean()
            _write_parameters(g, avg_eff, avg_bias)
            cert, gap = _certs(g)
            te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            pred = te.pop("pred")
            tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
            tr_sc.pop("pred", None)
            probes = _outlet_lda(g, packed)
            te["u"] = int(primary_at)
            te["averaged"] = True
            primary = {"test": te, "pred": pred, "train_score": tr_sc, "probes": probes,
                       "certified": bool(cert.get("certified")), "symmetry": gap,
                       "cert": cert, "n": int(tail.n)}
            _write_parameters(g, cur[0], cur[1])
            log(f"polyak u={step} acc={te['acc']} cert={cert.get('certified')} gap={gap}")
        if step % 100 == 0 or step == U:
            log(f"u={step} refused={refused} t={time.time() - t0:.0f}")
    end_cert, end_gap = _certs(g)
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(end_cert.get("certified")),
        "symmetry_end": end_gap, "primary": primary,
    }


def _iv2a(subject):
    return pack_phasic(D.load_t(subject), "m37e_m36e_wta_phasic_tonic_decay")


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
    avg = rec.get("cert_average") or {}
    if not avg.get("certified", False):
        return False
    if rec.get("symmetry_end") != 0.0 or rec.get("symmetry_average") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if not test.get("averaged") or test.get("settle_rate", 0) < 0.98:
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
    if float(g["lr"].config.decay) != DECAY or g["ns"] != N_SRC:
        raise RuntimeError("graph does not match the preregistration")
    eff0, bias0 = _parameters(g)
    lo, hi = WINDOW[arm]
    primary_u = PRIMARY_U[arm]
    rec_extra = {}
    pretrain = None
    if arm == ARM_AVG:
        packed = _iv2a(subject)
        xtr, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xtr)
    elif arm == ARM_PRE:
        ext = external_packed()
        xext, _ = D._flat(ext, "train")
        sense_ext = D.condition_sensory(g, xext)
        cert0, sym0 = _certs(g)
        rho0 = free_row_mass(g)
        if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"external init failed rho={rho0} sym={sym0}")
        pretrain = _train_wta(g, ext, subject, seed, U_PRE, lambda m: log(f"pre {m}"))
        restore_outlet_and_sensory(g, eff0, bias0)
        packed = _iv2a(subject)
        xft, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xft)
        cert_ft, sym_ft = _certs(g)
        if not cert_ft.get("certified") or sym_ft != 0.0:
            raise RuntimeError("graph lost its certificate when the outlet was reset")
        rec_extra = {
            "pretrain": pretrain, "external_subjects": ext["kept"],
            "external_trials": int(len(ext["ytrain"])),
            "sense_external": sense_ext, "cert_finetune": cert_ft,
            "class_names": list(CLASS_NAMES),
            "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
            "transferred": ["local_s", "bridge", "local_b", "small_bias", "big_bias"],
            "reinitialized": ["sense", "read", "wta", "outlet_bias"],
        }
        if pretrain["crashed"]:
            raise RuntimeError("pretraining crashed")
    else:
        raise ValueError(arm)
    if arm == ARM_AVG:
        cert0, sym0 = _certs(g)
        rho0 = free_row_mass(g)
        if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    tail = TailMean(lo, hi)
    tr = _train(g, packed, subject, seed, U_RUN, log, True, tail, primary_u)
    held = tr.pop("primary")
    wpath = _save(g, arm, subject, seed, "instant_final", packed["filters"])
    if held is not None:
        _write_parameters(g, *tail.mean())
        wpath = _save(g, arm, subject, seed, f"polyak_{lo}_{hi}", packed["filters"])
    rec = {
        "stage": "M40E", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U_RUN), "U_pre": int(U_PRE) if arm == ARM_PRE else 0,
        "primary_u": int(primary_u), "polyak_window": [lo, hi],
        "read_decay": READ_DECAY, "cortical_decay": DECAY, "read_extra": READ_EXTRA,
        "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"] or held is None),
        "cert_end": {"certified": bool(tr["certified_end"])},
        "symmetry_end": tr["symmetry_end"],
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    rec.update(rec_extra)
    if held is not None:
        rec["cert_average"] = held["cert"]
        rec["symmetry_average"] = held["symmetry"]
        rec["polyak_count"] = held["n"]
        rec.update({
            "test": held["test"], "train_score": held["train_score"], "pred": held["pred"],
            "y": packed["yval"].tolist(), "probes": held["probes"],
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes()
                + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{primary_u}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") or not valid_score(rec) else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM40E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} polyak U={rec['primary_u']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{PRIMARY_U[arm]}.json"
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
    out = {"arm": arm, "primary_u": PRIMARY_U[arm], "window": list(WINDOW[arm]),
           "seeds": {}, "checkpoints": {}, "crown": False, "above_0_720": False}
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
    versus38 = sign_flip(means - np.asarray(M38_MEAN, float))
    grand = float(means.mean())
    out["three_seed"] = {
        "ready": True, "per_subject": means.tolist(), "mean": grand,
        "versus_m37": versus, "versus_m38": versus38,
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
