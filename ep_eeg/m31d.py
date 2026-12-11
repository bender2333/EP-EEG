"""M31D: consolidate the fixed four-band model, without a learnable W.

T session only. Both arms copy bsl_carry_logpower_4band_u1500 for the first
500 updates. One then freezes the sensory synapses. The other anneals the
learning rate on a cosine from there to update 1500.
"""
from __future__ import annotations
import argparse, hashlib, json, time, warnings
from dataclasses import replace

import numpy as np

from cadence.learning import LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m28e as M

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M31D"
M28E_SCREEN = 0.701388888888889
ACC_PROMOTE = M28E_SCREEN + 0.015
REPRO = {1: 0.5520833333333334, 3: 0.6770833333333334, 8: 0.6979166666666666}
ARM_FREEZE = "m31d_m28e_sensory_freeze_500"
ARM_COSINE = "m31d_m28e_cosine_consolidation_u1500"
ARMS = (ARM_FREEZE, ARM_COSINE)
U_ARM = 1500


def cosine_factor(t):
    """1-indexed update. Updates 1..500 stay at 1. Update 1500 is 0.1."""
    if int(t) <= 500:
        return 1.0
    x = (int(t) - 500) / 1000.0
    return float(0.1 + 0.45 * (1.0 + np.cos(np.pi * x)))


def promotes(mean_acc, certified=True, crashed=False, repro=True, symmetry=None):
    sym_ok = bool(symmetry) and all(s == 0.0 for s in symmetry)
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed and repro and sym_ok)


def _restore_sense(g):
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    mask = g["sense_mask"]
    drift = float(np.max(np.abs(eff[mask] - g["sense_frozen"][mask])))
    eff[mask] = g["sense_frozen"][mask]
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    return drift


def _snapshot_sense(g):
    g["sense_frozen"] = np.array(g["lr"].brain.efficacy, float, copy=True)
    g["sense_mask"] = g["path"] == D.PATHS["sense"]


def _set_eta(g, eta0, bias0, factor):
    g["lr"].config = replace(g["lr"].config, eta=float(eta0 * factor), eta_bias=float(bias0 * factor))


def train(g, packed, subject, seed, U, mode, log=print):
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    drifts, marks, slow = [], [], []
    eta0 = float(g["lr"].config.eta)
    bias0 = float(g["lr"].config.eta_bias)
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    for u in range(U):
        step_n = u + 1
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        if mode == "cosine" and step_n > 500:
            _set_eta(g, eta0, bias0, cosine_factor(step_n))
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if mode == "freeze" and step_n > 500 and "sense_frozen" in g:
                _restore_sense(g)
            if D.project(g):
                projected += 1
            if mode == "freeze" and step_n > 500 and "sense_frozen" in g:
                drifts.append(_restore_sense(g))
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if mode == "freeze" and step_n == 500 and "sense_frozen" not in g:
            _snapshot_sense(g)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > 8.0 or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if step_n in (500, 1000) and len(slow) == step_n:
            te, te_feats, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            tr_sc, tr_feats, _, _ = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
            probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
            marks.append({
                "u": step_n, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                "confusion": te["confusion"], "margin_mean": te["margin_mean"],
                "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
                "big": probed["big"]["acc_val"], "eta": float(g["lr"].config.eta),
            })
            log(f"checkpoint u={step_n} acc={te['acc']}")
        if step_n % 250 == 0 or step_n == U:
            log(f"u={step_n} refused={refused} eta={g['lr'].config.eta:.5f} "
                f"med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "checkpoints": marks,
        "sense_restore_max": None if not drifts else float(np.max(drifts)),
        "eta_final": float(g["lr"].config.eta),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _existing(arm, subject, seed):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json"
        if path.is_file():
            return path
    return None


def run_job(subject, arm, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = M.pack_for(data, M.ARM_4)
    g = M.prepare(subject, seed, M.ARM_4)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    mode = "freeze" if arm == ARM_FREEZE else "cosine"
    tr = train(g, packed, subject, seed, U_ARM, mode, log=log)
    te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    got = {row["u"]: row["acc"] for row in tr["checkpoints"]}
    repro_ok = True
    if int(seed) == 0 and int(subject) in REPRO:
        repro_ok = 500 in got and abs(got[500] - REPRO[int(subject)]) <= 1e-9
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.npz"
    D.save_weights(g, wpath)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M31D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U_ARM, "mode": mode, "repro_ok": bool(repro_ok),
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} repro={repro_ok} sym={rec['symmetry_gap']} "
        f"bigLDA={probed['big']['acc_val']:.4f}")
    return rec


def screen_rows():
    rows = {}
    for arm in ARMS:
        acc, certs, crashes, syms, repros, missing = [], [], [], [], [], []
        for s in D.SCREEN:
            path = _existing(arm, s, 0)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]) and bool(rec["cert_init"]["certified"]))
            crashes.append(bool(rec["train"]["crashed"]))
            syms.append(rec.get("symmetry_gap"))
            repros.append(bool(rec.get("repro_ok")))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {
            "acc": acc, "mean": mean, "certified": ok, "repro_ok": all(repros), "symmetry": syms,
            "promote": promotes(mean, ok, False, all(repros), syms),
        }
    return rows


def _run_missing(arm, subjects, seeds):
    for seed in seeds:
        for subject in subjects:
            if _existing(arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in ARMS:
            _run_missing(arm, D.SCREEN, [0])
        print(json.dumps(screen_rows(), indent=2), flush=True)
        return
    if a.confirm:
        rows = screen_rows()
        winners = [arm for arm, row in rows.items() if row.get("promote")]
        winners.sort(key=lambda arm: rows[arm]["mean"], reverse=True)
        if len(winners) > 1 and rows[winners[0]]["mean"] > rows[winners[1]]["mean"]:
            winners = winners[:1]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds)
        return
    ap.error("--screen or --confirm")


if __name__ == "__main__":
    main()
