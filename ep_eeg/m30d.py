"""M30D: freeze the learnable front earlier, and put it on the 4-band champion.

T session only. Arm 1 is the M28D critical period with the freeze moved from
500 to 250. Arm 2 puts the same unconstrained filter on M28E's four log-power
bands. Its freeze is 250 only when arm 1's three-subject mean is above 0.6875.
"""
from __future__ import annotations
import argparse, hashlib, json, time

import numpy as np

from cadence.learning import LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as B
from . import m28d as P

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M30D"
M28D_MEAN = 0.6875
M28E_SCREEN = 0.701388888888889
ARM1 = "m28d_cp_t250_u1500"
ARM2 = "m28e_4band_cp_u1500"
ARM1_LINE = 0.6886111111111112
ARM2_LINE = M28E_SCREEN + 0.015
MARKS = (250, 500, 1000, 1500)
U_ARM = 1500


def promotes(mean_acc, line, certified=True, crashed=False, slopes=None, symmetry=None):
    slope_ok = bool(slopes) and all(s is not None and float(s) > P.SLOPE_CHECK for s in slopes)
    sym_ok = bool(symmetry) and all(s == 0.0 for s in symmetry)
    return bool(mean_acc >= line - 1e-12 and certified and not crashed and slope_ok and sym_ok)


def arm2_freeze(records):
    """250 only when arm 1's finished mean is strictly above the M28D mean."""
    if len(records) != 3:
        return 500
    for rec in records:
        slope = rec.get("small_slope")
        if rec["train"].get("crashed") or not rec["train"].get("certified_end"):
            return 500
        if rec.get("symmetry_gap") != 0.0 or slope is None or float(slope) <= P.SLOPE_CHECK:
            return 500
    if float(np.mean([rec["test"]["acc"] for rec in records])) > M28D_MEAN:
        return 250
    return 500


def _windows(seg, bands):
    from eval.preprocess import subwindows
    out = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(np.asarray(seg, np.float64), lo, hi))
        out.append(np.ascontiguousarray(np.transpose(sw, (0, 1, 3, 2))))
    return out


def _flat(xs):
    return [x.reshape(-1, x.shape[-2], x.shape[-1]) if x.ndim == 4 else x for x in xs]


def _rows(xs, indices):
    idx = np.asarray(indices, int)
    return [x.reshape(-1, x.shape[-2], x.shape[-1])[idx] for x in xs]


def features_bands(g, xs):
    parts, jacs = [], []
    for i, x in enumerate(xs):
        sl = slice(i * D.NL, (i + 1) * D.NL)
        raw, jac = P.logpower_and_jac(g["W"], x, g["std"][sl])
        parts.append((raw - g["mean"][sl]) / g["std"][sl])
        jacs.append(jac)
    return np.concatenate(parts, 1), jacs


def direction_bands(g, jacs, free, nudged, opposite):
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    grad = np.zeros_like(g["W"])
    for i, jac in enumerate(jacs):
        sl = slice(i * D.NL, (i + 1) * D.NL)
        grad += np.einsum("bc,bcj->cj", dp[:, sl], jac)
    return grad / len(dp)


def one_update_bands(g, xs, y, h, phase2):
    src, jacs = features_bands(g, xs)
    free, nudged, opposite = P._phases(g, P._drive(g, src, h), y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    if phase2:
        edges, neurons = P.critical_delta(edges, neurons, g["path"], g["out"])
        P._apply_contrast(g, edges, neurons)
        return {"scales": None}
    w_before = np.array(g["lr"].brain.efficacy, float)
    P._apply_contrast(g, edges, neurons)
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    delta = direction_bands(g, jacs, free, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W"], g["velocity"] = P.rms_mom_step(delta, g["W"], g["velocity"])
    src2, _ = features_bands(g, xs)
    return P.adapt_sense(g, src2, 1.0)


def raw_bands(W, xs):
    parts = []
    for x in _flat(xs):
        v = np.einsum("cj,btj->btc", W, x)
        parts.append(np.log(L.EPS + np.mean(v * v, axis=1)))
    return np.concatenate(parts, 1)


def train_bands(g, xs, y, subject, U, freeze_at, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n_rows = xs[0].shape[0] * xs[0].shape[1]
    nb = max(1, n_rows // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, drifts, marks = [], [], []
    slow = []
    t0 = time.time()
    y_flat = np.repeat(np.asarray(y, int), xs[0].shape[1])
    take = np.random.default_rng(17017 + int(subject)).choice(n_rows, size=min(32, n_rows), replace=False)
    src0, _ = features_bands(g, _flat(xs))
    diag0 = D.diagnose(g, src0[take], y_flat[take])
    cache = np.zeros((n_rows, len(g["big"].ravel())))
    marks_at = set(MARKS)
    for u in range(U):
        phase2 = u >= freeze_at
        if u % nb == 0:
            feat, _ = features_bands(g, _flat(xs))
            fresh = F.refresh_cache(g, feat)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(n_rows)
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            info = one_update_bands(g, _rows(xs, sl), y_flat[sl], h, phase2)
            if D.project(g):
                projected += 1
            if phase2:
                drifts.append(P._restore_frozen(g))
            elif info["scales"] is not None:
                scales.append(info["scales"])
        except LearningPhaseError:
            refused += 1
            if D.project(g):
                projected += 1
            if phase2 and "sense_frozen" in g:
                P._restore_frozen(g)
        slow.append(time.time() - ts)
        if u + 1 == freeze_at and "W_frozen" not in g:
            P._freeze(g)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > P.CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if checkpoint is not None and (u + 1) in marks_at and len(slow) == u + 1:
            marks.append(checkpoint(u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1].get('acc')}")
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"Wrel={P._front_rel(g):.3f} t={time.time() - t0:.0f}")
    src1, _ = features_bands(g, _flat(xs))
    diag1 = D.diagnose(g, src1[take], y_flat[take]) if slow and len(slow) == U else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    rel_frozen = None
    if "W_frozen" in g:
        rel_frozen = float(np.linalg.norm(g["W"] - g["W_frozen"]) / (np.linalg.norm(g["W_frozen"]) + 1e-12))
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "diag_init": diag0, "diag_final": diag1,
        "small_slope": slope, "gain_scales": scales, "checkpoints": marks,
        "sense_restore_max": None if not drifts else float(np.max(drifts)),
        "front_rel_after_freeze": rel_frozen, "local_s_rel_after_freeze": P._local_s_rel(g),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _existing(arm, subject, seed):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json"
        if path.is_file():
            return path
    return None


def _checkpoint(g, va, tr, y):
    def sources(windows):
        if isinstance(windows, dict):
            feat = P.flat_features(g, windows["mu"], windows["beta"])
        else:
            feat, _ = features_bands(g, _flat(windows))
        return feat.reshape(len(y["val"]) if windows is va else len(y["train"]), D.M.N_SUB, g["ns"])

    te, te_feats, _, _ = E.evaluate_ordered(g, sources(va), y["val"], y["train"])
    tr_sc, tr_feats, _, _ = E.evaluate_ordered(g, sources(tr), y["train"], y["train"])
    te.pop("pred", None)
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    return te, probed


def _finish(g, arm, subject, seed, y, va, tr_w, feat_tr, sense, cert0, csp0, tr, t0, seal, log):
    if isinstance(va, dict):
        te_src = P.flat_features(g, va["mu"], va["beta"]).reshape(len(y["val"]), D.M.N_SUB, g["ns"])
        tr_src = P.flat_features(g, tr_w["mu"], tr_w["beta"]).reshape(len(y["train"]), D.M.N_SUB, g["ns"])
    else:
        te_src, _ = features_bands(g, _flat(va))
        tr_src, _ = features_bands(g, _flat(tr_w))
        te_src = te_src.reshape(len(y["val"]), D.M.N_SUB, g["ns"])
        tr_src = tr_src.reshape(len(y["train"]), D.M.N_SUB, g["ns"])
    te, te_feats = F.evaluate(g, te_src, y["val"], y["train"])
    tr_sc, tr_feats = F.evaluate(g, tr_src, y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=np.array(g["W"]), W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    scales = tr.pop("gain_scales")
    sym = E.symmetry_gap(g)
    rec = {
        "stage": "M30D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U_ARM, "eta": D.ETA, "alpha": float(g["alpha"]), "freeze_at": int(g["freeze_at"]),
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": g["csp_final"](g["W"]),
        "front_rel": P._front_rel(g), "gain": P._gain_summary(scales),
        "small_slope": tr.get("small_slope"), "symmetry_gap": sym,
        "data_sha256": hashlib.sha256(np.ascontiguousarray(feat_tr).tobytes()).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"sym={sym} csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f} freeze={g['freeze_at']}")
    return rec


def _prepare_common(subject, seed, arm, n_bands):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    init = 21000 + 100 * int(subject) + int(seed)
    g = B.build_bands(init, n_bands) if n_bands != 2 else L.build_mubeta(init, eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["seed"] = int(seed)
    g["arm"] = arm
    g["W"] = P.car_matrix()
    g["W0"] = np.array(g["W"], float, copy=True)
    g["velocity"] = np.zeros_like(g["W"])
    return g, data, t0, seal


def _fit_std(g, raw):
    g["mean"] = raw.mean(axis=0)
    g["std"] = raw.std(axis=0)
    g["std"] = np.where(g["std"] < 1e-12, 1.0, g["std"])
    return (raw - g["mean"]) / g["std"]


def run_arm1(subject, seed, log=print):
    g, data, t0, seal = _prepare_common(subject, seed, ARM1, 2)
    g["freeze_at"] = 250
    tr_w = P._band_windows(data["train"]["seg"])
    va_w = P._band_windows(data["val"]["seg"])
    raw = P.raw_logpower(g["W"], tr_w["mu"], tr_w["beta"])
    feat_tr = _fit_std(g, raw)
    sense = D.condition_sensory(g, feat_tr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    csp0 = P._csp(data["train"]["seg"], y["train"], g["W0"])
    g["csp_final"] = lambda W, seg=data["train"]["seg"], yy=y["train"]: P._csp(seg, yy, W)

    def checkpoint(u, g=g):
        te, probed = _checkpoint(g, va_w, tr_w, y)
        return {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                "confusion": te["confusion"], "margin_mean": te["margin_mean"], "front_rel": P._front_rel(g),
                "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
                "big": probed["big"]["acc_val"]}

    tr = P.train(g, tr_w["mu"], tr_w["beta"], y["train"], subject, U_ARM, outlet=False, log=log,
                 checkpoint=checkpoint, freeze_at=250, checkpoint_at=MARKS)
    return _finish(g, ARM1, subject, seed, y, va_w, tr_w, feat_tr, sense, cert0, csp0, tr, t0, seal, log)


def run_arm2(subject, seed, freeze_at, log=print):
    g, data, t0, seal = _prepare_common(subject, seed, ARM2, 4)
    g["freeze_at"] = int(freeze_at)
    tr_w = _windows(data["train"]["seg"], B.BANDS4)
    va_w = _windows(data["val"]["seg"], B.BANDS4)
    raw = raw_bands(g["W"], tr_w)
    feat_tr = _fit_std(g, raw)
    sense = D.condition_sensory(g, feat_tr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    csp0 = P._csp(data["train"]["seg"], y["train"], g["W0"])
    g["csp_final"] = lambda W, seg=data["train"]["seg"], yy=y["train"]: P._csp(seg, yy, W)

    def checkpoint(u, g=g):
        te, probed = _checkpoint(g, va_w, tr_w, y)
        return {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                "confusion": te["confusion"], "margin_mean": te["margin_mean"], "front_rel": P._front_rel(g),
                "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
                "big": probed["big"]["acc_val"]}

    tr = train_bands(g, tr_w, y["train"], subject, U_ARM, int(freeze_at), log=log, checkpoint=checkpoint)
    return _finish(g, ARM2, subject, seed, y, va_w, tr_w, feat_tr, sense, cert0, csp0, tr, t0, seal, log)


def _load_arm1_screen():
    rows = []
    for s in D.SCREEN:
        path = _existing(ARM1, s, 0)
        if path is None:
            return None
        rows.append(json.loads(path.read_text()))
    return rows


def screen_rows():
    out = {}
    for arm, line in ((ARM1, ARM1_LINE), (ARM2, ARM2_LINE)):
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
            out[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        out[arm] = {"acc": acc, "mean": mean, "slopes": slopes, "symmetry": syms, "certified": ok,
                    "promote": promotes(mean, line, ok, False, slopes, syms)}
    return out


def _run_arm1_missing():
    for s in D.SCREEN:
        if _existing(ARM1, s, 0):
            print("exists", ARM1, s, flush=True)
            continue
        run_arm1(s, 0, log=lambda m, s=s: print(f"[{ARM1} A{s:02d}] {m}", flush=True))


def _run_arm2(subjects, seeds, freeze_at):
    for seed in seeds:
        for subject in subjects:
            if _existing(ARM2, subject, seed):
                print("exists", ARM2, subject, seed, flush=True)
                continue
            run_arm2(subject, seed, freeze_at, log=lambda m, s=subject, seed=seed: print(
                f"[{ARM2} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        _run_arm1_missing()
        rows = _load_arm1_screen()
        freeze_at = arm2_freeze(rows or [])
        print(json.dumps({"arm1": screen_rows().get(ARM1), "arm2_freeze": freeze_at}, indent=2), flush=True)
        _run_arm2(D.SCREEN, [0], freeze_at)
        print(json.dumps(screen_rows(), indent=2), flush=True)
        return
    if a.confirm:
        winners = [arm for arm, row in screen_rows().items() if row.get("promote")]
        if ARM2 in winners:
            winners = [ARM2] + [arm for arm in winners if arm != ARM2]
        print("winners", winners, flush=True)
        freeze_at = arm2_freeze(_load_arm1_screen() or [])
        for arm in winners:
            if arm == ARM1:
                for seed in a.seeds:
                    for subject in range(1, 10):
                        if _existing(ARM1, subject, seed):
                            continue
                        run_arm1(subject, seed, log=lambda m, s=subject, seed=seed: print(
                            f"[{ARM1} A{s:02d} s{seed}] {m}", flush=True))
            else:
                _run_arm2(range(1, 10), a.seeds, freeze_at)
        return
    ap.error("--screen or --confirm")


if __name__ == "__main__":
    main()
