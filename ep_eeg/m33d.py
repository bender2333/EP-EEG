"""M33D: metabolic decay, or a sensory drive RMS of 3, on M21C's causal arm.

T session only. M21C already contrasts +beta with -beta. The first arm
therefore turns on cadence's per-update multiplicative decay of 1e-4.
The second arm asks condition_sensory for a training-set drive RMS of 3.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from dataclasses import replace

import numpy as np

from . import m20d as D
from . import m21c as C
from . import m21e as E
from . import m22e as F

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M33D"
DECAY = 1e-4
V_RMS = 3.0
ARM_DECAY = "m33d_centered_symmetric_ep_on_m21c"
ARM_GAIN = "m33d_nonlinear_cortical_gain3x_on_m21c"
ARMS = (ARM_DECAY, ARM_GAIN)
U_ARM = 1500


def layer_activity(g, sources):
    """RMS and max |s| on one batch of clamped drives. sources is (rows, n_sources)."""
    rows = np.asarray(sources, float)
    if rows.ndim != 2:
        rows = rows.reshape(-1, g["ns"])
    rows = rows[:64]
    eq = g["lr"].brain.equilibrate(
        D.drive_of(g, rows), budget=D.EVAL_STEPS, tolerance=D.EVAL_TOL, damping=3)
    act = np.asarray(eq.state.activation)

    def pack(idx):
        a = act[:, np.asarray(idx, int).ravel()]
        return {"rms": float(np.sqrt(np.mean(a * a))), "max_abs": float(np.max(np.abs(a)))}

    stats = {"small": pack(g["small"]), "big": pack(g["big"]), "outlet": pack(g["out"])}
    stats["max_abs"] = float(max(stats[k]["max_abs"] for k in ("small", "big", "outlet")))
    stats["within_unit"] = bool(stats["max_abs"] < 1.0)
    return stats


def run_job(subject, arm, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = C.pack(data, C.ARM_EMA)
    g = C.prepare(subject, seed)
    if not g["lr"].config.centered:
        raise RuntimeError("M21C learner is not centered; this arm's premise failed")
    xtr, _ = D._flat(packed, "train")
    if arm == ARM_DECAY:
        g["lr"].config = replace(g["lr"].config, decay=DECAY)
        sense = D.condition_sensory(g, xtr)
    elif arm == ARM_GAIN:
        sense = D.condition_sensory(g, xtr, v_rms=V_RMS)
    else:
        raise ValueError(arm)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    from . import m20c as C20
    tr = C20.train_job(g, packed, subject, seed, U_ARM, log=log)
    activity = {
        "train": layer_activity(g, xtr),
        "val": layer_activity(g, D._flat(packed, "val")[0]),
    }
    te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float))
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M33D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U_ARM, "decay": float(g["lr"].config.decay), "centered": True,
        "v_rms_requested": 1.0 if arm == ARM_DECAY else V_RMS,
        "cert_init": cert0, "sense_condition": sense, "activity": activity,
        "train": tr, "test": te, "train_score": tr_sc, "probes": probed,
        "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g),
        "within_unit": bool(activity["train"]["within_unit"] and activity["val"]["within_unit"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
    }
    folder = "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} sym={rec['symmetry_gap']} "
        f"srms={activity['val']['small']['rms']:.4f} smax={activity['val']['small']['max_abs']:.4f}")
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
