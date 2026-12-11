"""M39E: tonic versus phasic small-lake split, and a larger PhysioNet pretrain.

This file does not load a BCI IV-2a E session. The external corpus is
PhysioNet EEGMMIDB imagined runs, subjects 1 through 60.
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
from .m35e import GAMMA, M32_MEAN, NEIGHBORS, fit_extremal, laplacian
from .m36e import (
    RHO_CAP, _jsonable, _outlet_lda, _relearner, _train_wta, apply_wta, free_row_mass, sign_flip,
)
from .m37e import DECAY, halves, pack as pack_phasic
from .m38e import (
    CLASS_NAMES, M37_MEAN, M37_SEEDS, RUNS, _epoch_run, _one_subject_features,
)

U_PRE = 1500
U_RUN = 1500
CHECKS = (500, 1000, 1500)
CROWN_P = 0.05
LINE = 0.7102623456790123
SECONDARY = 0.720
ARM_SPLIT = "m39e_tonic_phasic_split_u1500"
ARM_PRE = "m39e_physionet60_fresh_outlet_u1000"
ARMS = (ARM_SPLIT, ARM_PRE)
PRIMARY = {ARM_SPLIT: 1500, ARM_PRE: 1000}
N_SRC = 128
N_TONIC = 64
MIN_KEPT = 40
OUT = D.ROOT / "receipts" / "M39E"
CACHE = OUT / "physionet60_features.npz"
SUBJECTS = tuple(s for s in range(1, 61) if s != 88)
WTA_PATH = 6


def split_tonic_phasic(g, n_tonic=N_TONIC):
    """Tonic sources drive the first small-lake half. Phasic sources drive the second."""
    first, second = halves(g)
    if len(first) != 6 or len(second) != 6 or first & second:
        raise RuntimeError("small-lake halves are not a partition of 12")
    sense = g["path"] == D.PATHS["sense"]
    keep = np.ones(len(g["pre"]), bool)
    for i in np.flatnonzero(sense):
        src, dst = int(g["pre"][i]), int(g["post"][i])
        if src >= int(g["ns"]):
            raise RuntimeError("sensory edge does not leave a source")
        keep[i] = dst in (first if src < n_tonic else second)
    if int(keep.sum()) == len(keep):
        raise RuntimeError("tonic-phasic split deleted nothing")
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return _relearner(
        g["ns"], g["pre"][keep], g["post"][keep], eff[keep], g["path"][keep],
        g["small"], g["big"], np.asarray(g["out"], int), g["eta"], g["owners"],
    )


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(split_tonic_phasic(C21.build_sources(init, N_SRC)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["arm_m39"] = arm
    return g


def _parameters(g):
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    return eff, bias


def _write_parameters(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def restore_outlet_and_sensory(g, eff0, bias0):
    """Drop the external class readout. Keep the cortical synapses and their biases."""
    eff, bias = _parameters(g)
    path = np.asarray(g["path"])
    restore = (path == D.PATHS["read"]) | (path == D.PATHS["sense"]) | (path == WTA_PATH)
    if not np.any(path == D.PATHS["read"]) or not np.any(path == WTA_PATH):
        raise RuntimeError("outlet edges are missing")
    eff[restore] = np.asarray(eff0, float)[restore]
    out = np.asarray(g["out"], int)
    bias[out] = np.asarray(bias0, float)[out]
    _write_parameters(g, eff, bias)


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
    kept, dropped = [], []
    blocks = []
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
        log(f"S{subject:03d} trials={len(y)} classes={sorted(set(int(v) for v in y))}")
    if len(kept) < MIN_KEPT:
        raise RuntimeError(f"only {len(kept)} PhysioNet subjects loaded")
    seg = np.concatenate([b[1] for b in blocks], 0)
    y = np.concatenate([b[2] for b in blocks], 0)
    if len(NEIGHBORS) != 22 or seg.shape[1] != 22:
        raise RuntimeError("channel count is not 22")
    lap = laplacian(seg)
    filters = fit_extremal(lap, y, C20.BANDS8, reg=GAMMA)
    parts, labels, owners = [], [], []
    offset = 0
    counts = {int(c): int(np.sum(y == c)) for c in range(4)}
    for subject, _raw_seg, raw_y in blocks:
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
    (OUT / "physionet60_dropped.json").write_text(json.dumps({"dropped": dropped, "class_counts": counts}, indent=2))
    log(f"external trials={len(y)} subjects={kept} classes={counts}")
    return {"x": x, "y": y, "owners": owners, "filters": filters, "kept": kept, "dropped": dropped, "class_counts": counts}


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
        "owners": np.asarray(z["owners"], np.int64),
    }


def _train_marked(g, packed, subject, seed, U, log, full_at):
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
    full_at = set(int(v) for v in full_at)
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
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in full_at and len(slow) == u + 1:
            te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            pred = te.pop("pred")
            mark = {"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                    "confusion": te["confusion"], "acc_alpha0": te["acc_alpha0"]}
            if u + 1 == PRIMARY[ARM_PRE]:
                tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
                tr_sc.pop("pred", None)
                mark["probes"] = _outlet_lda(g, packed)
                mark["pred"] = pred
                mark["test"] = te
                mark["train_score"] = tr_sc
                mark["certified"] = bool(E.certificate_now(g).get("certified"))
                mark["symmetry"] = E.symmetry_gap(g)
                held_weights = _parameters(g)
                primary = mark
            marks.append({k: v for k, v in mark.items() if k not in ("probes", "pred", "test")})
            log(f"checkpoint u={u + 1} acc={te['acc']}")
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
        "primary": primary, "held_weights": held_weights,
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("arm") == ARM_PRE:
        if not rec.get("cert_finetune", {}).get("certified", False):
            return False
        if not rec.get("cert_primary", {}).get("certified", False):
            return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    if int(test.get("u", rec.get("primary_u", 0))) != int(rec.get("primary_u", -1)):
        return False
    for key in ("train", "pretrain"):
        phase = rec.get(key)
        if phase is None:
            continue
        updates = max(int(phase.get("updates", 1)), 1)
        if phase.get("refused", 0) / updates > 0.02 or phase.get("crashed"):
            return False
    return True


def _iv2a(subject):
    return pack_phasic(D.load_t(subject), "m37e_m36e_wta_phasic_tonic_decay")


def _save_weights(g, arm, subject, seed, tag, filters):
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_{tag}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    eff, bias = _parameters(g)
    np.savez_compressed(wpath, eff=eff, bias=bias, csp_filters=np.asarray(filters, float))
    return wpath


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") or not valid_score(rec) else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM39E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['primary_u']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def run_job(subject, arm, seed):
    import hashlib
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    primary_u = PRIMARY[arm]
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    g = prepare(subject, seed, arm)
    if float(g["lr"].config.decay) != DECAY or g["ns"] != N_SRC:
        raise RuntimeError("graph does not match the preregistration")
    eff0, bias0 = _parameters(g)
    pretrain = None
    rec_extra = {}
    if arm == ARM_SPLIT:
        packed = _iv2a(subject)
        xtr, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xtr)
    elif arm == ARM_PRE:
        ext = external_packed()
        xext, _ = D._flat(ext, "train")
        sense_ext = D.condition_sensory(g, xext)
        cert_ext = E.certificate_now(g)
        rho0 = free_row_mass(g)
        sym0 = E.symmetry_gap(g)
        if not cert_ext.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"external init failed rho={rho0} sym={sym0}")
        pretrain = _train_wta(g, ext, subject, seed, U_PRE, lambda m: log(f"pre {m}"))
        restore_outlet_and_sensory(g, eff0, bias0)
        packed = _iv2a(subject)
        xft, _ = D._flat(packed, "train")
        sense = D.condition_sensory(g, xft)
        cert_ft = E.certificate_now(g)
        if not cert_ft.get("certified") or E.symmetry_gap(g) != 0.0:
            raise RuntimeError("graph lost its certificate when the outlet was reset")
        rec_extra = {
            "pretrain": pretrain, "external_subjects": ext["kept"],
            "external_trials": int(len(ext["ytrain"])),
            "sense_external": sense_ext, "sense_finetune": sense,
            "cert_finetune": cert_ft, "class_names": list(CLASS_NAMES),
            "cert_init": cert_ext, "symmetry_init": sym0, "row_mass_init": rho0,
            "transferred": ["local_s", "bridge", "local_b", "small_bias", "big_bias"],
            "reinitialized": ["sense", "read", "wta", "outlet_bias"],
        }
    else:
        raise ValueError(arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != N_SRC:
        raise RuntimeError(f"drive width {xtr.shape[1]}")
    if arm == ARM_SPLIT:
        cert0 = E.certificate_now(g)
        sym0 = E.symmetry_gap(g)
        rho0 = free_row_mass(g)
        if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
            raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
        tr = _train_wta(g, packed, subject, seed, U_RUN, log)
        primary_pack = None
        if not tr["crashed"]:
            te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            probes = _outlet_lda(g, packed)
            pred = te.pop("pred")
            te["u"] = primary_u
            tr["checkpoints"] = list(tr["checkpoints"]) + [{
                "u": primary_u, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                "confusion": te["confusion"],
            }]
            primary_pack = (te, probes, pred)
        wpath = _save_weights(g, arm, subject, seed, f"U{primary_u}", packed["filters"])
        cert_end = bool(tr["certified_end"])
    else:
        cert0 = rec_extra["cert_init"]
        sym0 = rec_extra["symmetry_init"]
        rho0 = rec_extra["row_mass_init"]
        if pretrain["crashed"]:
            tr = pretrain
            primary_pack = None
            cert_end = False
            wpath = _save_weights(g, arm, subject, seed, f"U{primary_u}", packed["filters"])
        else:
            tr = _train_marked(g, packed, subject, seed, U_RUN, lambda m: log(f"ft {m}"), CHECKS)
            held = tr.pop("primary")
            held_weights = tr.pop("held_weights")
            end_eff, end_bias = _parameters(g)
            sym_end = E.symmetry_gap(g)
            cert_end = bool(tr["certified_end"]) and sym_end == 0.0
            _save_weights(g, arm, subject, seed, f"U{U_RUN}", packed["filters"])
            primary_pack = None
            if held is not None and held_weights is not None:
                te = held["test"]
                te["u"] = primary_u
                primary_pack = (te, held["probes"], held["pred"], held["train_score"])
                rec_extra["cert_primary"] = {"certified": bool(held["certified"])}
                rec_extra["symmetry_primary"] = held["symmetry"]
                _write_parameters(g, held_weights[0], held_weights[1])
                wpath = _save_weights(g, arm, subject, seed, f"U{primary_u}", packed["filters"])
                _write_parameters(g, end_eff, end_bias)
            else:
                wpath = _save_weights(g, arm, subject, seed, f"U{primary_u}", packed["filters"])
                cert_end = False
    rec = {
        "stage": "M39E", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U_RUN), "U_pre": int(U_PRE) if arm == ARM_PRE else 0,
        "primary_u": int(primary_u), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": cert_end, "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    rec.update(rec_extra)
    if primary_pack is not None:
        if len(primary_pack) == 4:
            te, probes, pred, tr_sc = primary_pack
        else:
            te, probes, pred = primary_pack
            tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
            tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": probes,
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    elif arm == ARM_PRE:
        rec["crashed"] = True
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{primary_u}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} primary_u={primary_u} -> {path}")
    _ledger(rec)
    return rec


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{PRIMARY[arm]}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _at(rec, u):
    if int(u) == int(rec.get("primary_u", -1)) and rec.get("test"):
        return float(rec["test"]["acc"])
    marks = [c for c in rec.get("train", {}).get("checkpoints", []) if int(c["u"]) == int(u)]
    if not marks:
        return None
    return float(marks[-1]["acc"])


def _nine(arm, seed, u=None):
    if u is None:
        u = PRIMARY[arm]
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


def _subject_means(arm, u=None):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed, u)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired(arm):
    primary = PRIMARY[arm]
    out = {"arm": arm, "primary_u": primary, "seeds": {}, "checkpoints": {}, "crown": False, "above_0_720": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed, primary)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float) - np.asarray(M37_SEEDS[seed], float)
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(np.mean(got)), "versus_m37": sign_flip(diff),
        }
    means = _subject_means(arm, primary)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = sign_flip(means - np.asarray(M37_MEAN, float))
    versus32 = sign_flip(means - np.asarray(M32_MEAN, float))
    grand = float(means.mean())
    out["three_seed"] = {
        "ready": True, "per_subject": means.tolist(), "mean": grand,
        "versus_m37": versus, "versus_m32": versus32,
    }
    out["crown"] = bool(grand > LINE and versus["p"] < CROWN_P)
    out["above_0_720"] = bool(grand > SECONDARY)
    for u in CHECKS:
        mu = _subject_means(arm, u)
        if mu is None:
            out["checkpoints"][str(u)] = {"ready": False}
            continue
        out["checkpoints"][str(u)] = {
            "ready": True, "per_subject": mu.tolist(), "mean": float(mu.mean()),
            "versus_m37": sign_flip(mu - np.asarray(M37_MEAN, float)),
            "versus_m32": sign_flip(mu - np.asarray(M32_MEAN, float)),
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
