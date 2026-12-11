"""M29D: keep W on the average-reference sphere during the critical period.

T session only. Both arms are the M28D log-power critical period. During the
first 500 updates a positive rescaling puts W back on the scale of the initial
average reference. The whole matrix shares one scale, or each row keeps its own.
"""
from __future__ import annotations
import argparse, hashlib, json, time

import numpy as np

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m28d as P

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M29D"
M27E_SCREEN = P.M27E_SCREEN
ACC_PROMOTE = P.ACC_PROMOTE
SLOPE_CHECK = P.SLOPE_CHECK
SPECS = {
    "m27e_critical_period_frob_w_u1500": "frob",
    "m27e_critical_period_row_norm_w_u1500": "row",
}
ARMS = tuple(SPECS)
_BASE_UPDATE = P.one_update


def promotes(mean_acc, certified=True, crashed=False, slopes=None, symmetry=None):
    return P.promotes(mean_acc, certified, crashed, slopes, symmetry)


def renorm(W, W0, mode):
    """Positive rescaling. The accepted direction is kept."""
    W = np.array(W, float, copy=True)
    W0 = np.asarray(W0, float)
    if mode == "frob":
        n = float(np.linalg.norm(W))
        n0 = float(np.linalg.norm(W0))
        if n <= 1e-18:
            return np.array(W0, copy=True)
        return W * (n0 / n)
    if mode != "row":
        raise ValueError(mode)
    n = np.linalg.norm(W, axis=1)
    n0 = np.linalg.norm(W0, axis=1)
    scale = np.ones(len(W))
    ok = n > 1e-18
    scale[ok] = n0[ok] / n[ok]
    W[ok] *= scale[ok, None]
    W[~ok] = W0[~ok]
    return W


def norm_report(W, W0):
    W = np.asarray(W, float)
    W0 = np.asarray(W0, float)
    rows = np.linalg.norm(W, axis=1) / np.linalg.norm(W0, axis=1)
    return {
        "frob_ratio": float(np.linalg.norm(W) / np.linalg.norm(W0)),
        "row_ratio_min": float(rows.min()),
        "row_ratio_max": float(rows.max()),
    }


def one_update(g, x_mu, x_beta, y, h, phase2, outlet_factor):
    if phase2:
        return _BASE_UPDATE(g, x_mu, x_beta, y, h, True, outlet_factor)
    src, jac_m, jac_b = P.features_of(g, x_mu, x_beta)
    free, nudged, opposite = P._phases(g, P._drive(g, src, h), y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    w_before = np.array(g["lr"].brain.efficacy, float)
    P._apply_contrast(g, edges, neurons)
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    delta = P.front_direction(g, jac_m, jac_b, free, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W"], g["velocity"] = P.rms_mom_step(delta, g["W"], g["velocity"])
    g["W"] = renorm(g["W"], g["W0"], g["norm_mode"])
    src2 = P.features_of(g, x_mu, x_beta)[0]
    return P.adapt_sense(g, src2, 1.0)


def train(g, mu, beta, y, subject, U, log=print, checkpoint=None):
    saved = P.one_update
    P.one_update = one_update
    try:
        return P.train(g, mu, beta, y, subject, U, outlet=False, log=log, checkpoint=checkpoint)
    finally:
        P.one_update = saved


def _existing(arm, subject, seed):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{P.U_ARM}.json"
        if path.is_file():
            return path
    return None


def run_job(subject, arm, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = L.build_mubeta(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["seed"] = int(seed)
    g["arm"] = arm
    g["norm_mode"] = SPECS[arm]
    g["W"] = P.car_matrix()
    g["W0"] = np.array(g["W"], float, copy=True)
    g["velocity"] = np.zeros_like(g["W"])
    tr_w = P._band_windows(data["train"]["seg"])
    va_w = P._band_windows(data["val"]["seg"])
    raw = P.raw_logpower(g["W"], tr_w["mu"], tr_w["beta"])
    g["mean"] = raw.mean(axis=0)
    g["std"] = raw.std(axis=0)
    g["std"] = np.where(g["std"] < 1e-12, 1.0, g["std"])
    feat_tr = (raw - g["mean"]) / g["std"]
    sense = D.condition_sensory(g, feat_tr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    csp0 = P._csp(data["train"]["seg"], y["train"], g["W0"])

    def _eval_sources(split_w):
        return P.flat_features(g, split_w["mu"], split_w["beta"]).reshape(
            len(split_w["mu"]), D.M.N_SUB, g["ns"])

    def checkpoint(u, g=g):
        te, te_feats, _, _ = E.evaluate_ordered(g, _eval_sources(va_w), y["val"], y["train"])
        tr_sc, tr_feats, _, _ = E.evaluate_ordered(g, _eval_sources(tr_w), y["train"], y["train"])
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
        return {
            "u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "margin_mean": te["margin_mean"],
            "front_rel": P._front_rel(g), "norm": norm_report(g["W"], g["W0"]),
            "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
            "big": probed["big"]["acc_val"],
        }

    tr = train(g, tr_w["mu"], tr_w["beta"], y["train"], subject, P.U_ARM, log=log, checkpoint=checkpoint)
    te, te_feats = F.evaluate(g, _eval_sources(va_w), y["val"], y["train"])
    tr_sc, tr_feats = F.evaluate(g, _eval_sources(tr_w), y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{P.U_ARM}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=np.array(g["W"]), W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    scales = tr.pop("gain_scales")
    sym = E.symmetry_gap(g)
    rec = {
        "stage": "M29D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": P.U_ARM, "eta": D.ETA, "alpha": float(g["alpha"]), "rms_target": 1.0,
        "norm_mode": g["norm_mode"], "freeze_at": P.FREEZE_AT,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": P._csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": P._front_rel(g), "norm": norm_report(g["W"], g["W0"]),
        "gain": P._gain_summary(scales), "small_slope": tr.get("small_slope"), "symmetry_gap": sym,
        "data_sha256": hashlib.sha256(np.ascontiguousarray(feat_tr).tobytes()
                                      + np.ascontiguousarray(P.flat_features(g, va_w["mu"], va_w["beta"])).tobytes()
                                      ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{P.U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"sym={sym} csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f} "
        f"frob={rec['norm']['frob_ratio']:.4f}")
    return rec


def screen_rows():
    rows = {}
    for arm in ARMS:
        acc, certs, crashes, slopes, syms, missing = [], [], [], [], [], []
        for s in D.SCREEN:
            path = _existing(arm, s, 0)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]) and bool(rec["cert_init"]["certified"]))
            crashes.append(bool(rec["train"]["crashed"]))
            slopes.append(rec.get("small_slope"))
            syms.append(rec.get("symmetry_gap"))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {
            "acc": acc, "mean": mean, "slopes": slopes, "symmetry": syms, "certified": ok,
            "promote": promotes(mean, ok, False, slopes, syms),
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
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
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
        winners = [arm for arm, row in screen_rows().items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds)
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen or --confirm")
    run_job(a.subject, a.arm, a.seed, log=print)


if __name__ == "__main__":
    main()
