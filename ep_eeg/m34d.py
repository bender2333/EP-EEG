"""M34D: decay 1e-4 on M35E's Laplacian arm, and the same decay plus a bridge scale.

T session only. The bridge scale multiplies both directions of every bridge
pair by 1.55, which is the factor that puts the big lake's initial free mass
at 0.95. A one-sided scale would open a symmetry gap. Sensory RMS stays 1.
"""
from __future__ import annotations
import argparse, hashlib, time
from dataclasses import replace

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21e as E
from . import m35e as M

DECAY = 1e-4
BRIDGE_GAIN = 1.55
FREE_CEIL = 0.95
U_ARM = 1500
ARM_DECAY = "m34d_decay_1e4_on_m35e"
ARM_BRIDGE = "m34d_big_lake_bridge_gain_plus_decay_on_m35e"
ARMS = (ARM_DECAY, ARM_BRIDGE)
OUT = D.ROOT / "receipts" / "M34D"
# Published three-seed means. The nine-vectors are in reports/M34D_prereg.md.
M35_GRAND = 0.683641975308642
M21_GRAND = 0.6782407407407408


def scale_bridge(g, gain=BRIDGE_GAIN):
    """Multiply both directions of every bridge synapse. Symmetry stays 0."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    mask = g["path"] == D.PATHS["bridge"]
    if int(mask.sum()) == 0:
        raise RuntimeError("the graph has no bridge")
    eff[mask] *= float(gain)
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    if E.symmetry_gap(g) != 0.0:
        raise RuntimeError("bridge scale opened a symmetry gap")
    return int(mask.sum())


def _activity(A, g):
    """A is (trials, subwindows, neurons)."""
    act = np.asarray(A, float)

    def pack(idx):
        a = act[:, :, np.asarray(idx, int).ravel()]
        return {"rms": float(np.sqrt(np.mean(a * a))), "max_abs": float(np.max(np.abs(a)))}

    stats = {"small": pack(g["small"]), "big": pack(g["big"]), "outlet": pack(g["out"])}
    stats["max_abs"] = float(max(stats[k]["max_abs"] for k in ("small", "big", "outlet")))
    stats["within_unit"] = bool(stats["max_abs"] < 1.0)
    return stats


def _with_outlet(feats, A, ok, g):
    out = dict(feats)
    out["outlet"] = D.trial_mean(A[:, :, g["out"]], ok)
    return out


def _train(g, packed, subject, seed, free_cap):
    orig = D.project

    def project(graph, free_cap=free_cap, sense_cap=D.SENSE_CAP):
        return orig(graph, free_cap=free_cap, sense_cap=sense_cap)

    D.project = project
    try:
        return C20.train_job(g, packed, subject, seed, U_ARM, log=lambda m: None)
    finally:
        D.project = orig


def run_job(subject, arm, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = M.pack(data, M.ARM_LAP)
    g = M.prepare(subject, seed, M.ARM_LAP)
    if not g["lr"].config.centered:
        raise RuntimeError("M35E learner is not centered")
    gain = 1.0
    free_cap = D.FREE_CAP
    if arm == ARM_BRIDGE:
        scale_bridge(g, BRIDGE_GAIN)
        gain = BRIDGE_GAIN
        free_cap = FREE_CEIL
    elif arm != ARM_DECAY:
        raise ValueError(arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr, v_rms=D.V_RMS)
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    if E.symmetry_gap(g) != 0.0:
        raise RuntimeError("symmetry gap opened before training")
    tr = _train(g, packed, subject, seed, free_cap)
    te, te_feats, te_A, te_ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, tr_A, tr_ok = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    te_feats = _with_outlet(te_feats, te_A, te_ok, g)
    tr_feats = _with_outlet(tr_feats, tr_A, tr_ok, g)
    activity = {"train": _activity(tr_A, g), "val": _activity(te_A, g)}
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float))
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M34D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U_ARM, "decay": float(g["lr"].config.decay), "centered": True,
        "bridge_gain": float(gain), "free_cap": float(free_cap),
        "v_rms_requested": 1.0, "base_arm": M.ARM_LAP,
        "cert_init": cert0, "sense_condition": sense, "activity": activity,
        "train": tr, "test": te, "train_score": tr_sc,
        "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
        "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g),
        "within_unit": bool(activity["train"]["within_unit"] and activity["val"]["within_unit"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes()
            + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
    }
    write_receipt(OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} sym={rec['symmetry_gap']} "
        f"brms={activity['val']['big']['rms']:.4f} bmax={activity['val']['big']['max_abs']:.4f}")
    return rec


def _existing(arm, subject, seed):
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json"
    return path if path.is_file() else None


def _run_missing(arm):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm or --all")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
