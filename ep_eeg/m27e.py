"""M27E: alpha 0, U=1500, or four log-power bands, on the M26E front.

The two-band arms use the same graph and features as bsl_carry_logpower_mubeta.
The four-band arm copies the same free synapses and duplicates the sensory map.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from .m24e import C_SEED

BASELINE = 0.6284722222222222
PROMOTE_AT = BASELINE + 0.025
U1500_AT = BASELINE + 0.015
CROWN_DIFF = 0.025
REPRO_U500 = {1: 0.5520833333333334, 3: 0.6458333333333334, 8: 0.6875}
BANDS4 = ((4.0, 8.0), (8.0, 12.0), (13.0, 20.0), (20.0, 30.0))
M26 = {
    0: [0.5520833333333334, 0.3958333333333333, 0.6458333333333334, 0.3854166666666667,
        0.3333333333333333, 0.3125, 0.5729166666666666, 0.6875, 0.65625],
    1: [0.6354166666666666, 0.4270833333333333, 0.71875, 0.53125, 0.3229166666666667,
        0.3333333333333333, 0.6041666666666666, 0.6770833333333334, 0.6145833333333334],
    2: [0.6041666666666666, 0.40625, 0.6875, 0.3854166666666667, 0.28125,
        0.4479166666666667, 0.5729166666666666, 0.6458333333333334, 0.6666666666666666],
}
ARM_A0 = "bsl_logpower_mubeta_alpha0_u500"
ARM_U1500 = "bsl_carry_logpower_mubeta_u1500"
ARM_4 = "bsl_carry_logpower_4band_u500"
ARMS = (ARM_A0, ARM_U1500, ARM_4)
OUT = D.ROOT / "receipts" / "M27E"
STEP_LIMIT_S = 8.0


def _u_of(arm):
    return 1500 if arm == ARM_U1500 else 500


def logpower_raw(seg, bands):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))
        car = sw - sw.mean(axis=2, keepdims=True)
        power = np.mean(car * car, axis=-1)
        parts.append(np.log(L.EPS + power))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def fit_standardize(train_rows, width):
    rows = np.asarray(train_rows, float)
    if rows.ndim != 2 or rows.shape[1] != width:
        raise ValueError("standardization width does not match the sources")
    mean = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def build_bands(init_seed, n_bands, eta=D.ETA):
    """Free synapses copied from spatial_hier. Each band gets a copy of the sensory map."""
    if n_bands < 1:
        raise ValueError(n_bands)
    src = D.build("spatial_hier", init_seed, eta=eta)
    shift = D.NL * (n_bands - 1)
    ns = D.NL * n_bands
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    pieces_pre = [pre[~sense] + shift]
    pieces_post = [post[~sense] + shift]
    pieces_eff = [eff[~sense]]
    pieces_path = [path[~sense]]
    for b in range(n_bands):
        pieces_pre.append(pre[sense] + b * D.NL)
        pieces_post.append(post[sense] + shift)
        pieces_eff.append(eff[sense])
        pieces_path.append(path[sense])
    pre_n = np.concatenate(pieces_pre)
    post_n = np.concatenate(pieces_post)
    eff_n = np.concatenate(pieces_eff)
    path_n = np.concatenate(pieces_path)
    small, big, out, n = D.layout(ns)
    if not np.array_equal(small, src["small"] + shift):
        raise RuntimeError("lake indices did not shift by the extra sources")
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff_n, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[ns:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    owners = np.concatenate([D.lake_of_channel() for _ in range(n_bands)])
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_bands(init, 4) if arm == ARM_4 else L.build_mubeta(init)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = 0.0 if arm == ARM_A0 else F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m27"] = arm
    return g


def pack_for(data, arm):
    bands = BANDS4 if arm == ARM_4 else (L.MU_BAND, L.BETA_BAND)
    if arm != ARM_4:
        packed = L.pack_log(data)
        return packed
    raw_tr = logpower_raw(data["train"]["seg"], bands)
    raw_va = logpower_raw(data["val"]["seg"], bands)
    mean, std = fit_standardize(raw_tr.reshape(-1, raw_tr.shape[-1]), raw_tr.shape[-1])
    return {
        "train": L.apply_standardize(raw_tr, mean, std),
        "val": L.apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {"mean": mean, "std": std, "eps": L.EPS, "bands": [list(b) for b in bands]},
    }


def _checkpoint(g, packed, subject, u):
    te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    row = {"u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]}
    if int(subject) == 1:
        row["confusion"] = te["confusion"]
    return row


def train_long(g, packed, subject, seed, U, log=print, checkpoints=(), checkpoint_fn=None):
    """Same updates as m22e.train, plus validation checkpoints that do not change weights."""
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projected = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
    marks = []
    t0 = time.time()
    xb, yb = D._batch(X, y, subject)
    try:
        diag0, ratio0 = E.ratio_against_unit(g, xb, yb)
    except Exception as exc:
        diag0, ratio0 = {"error": str(exc)}, None
    cache = np.zeros((len(X), len(g["big"].ravel())))
    want = set(int(v) for v in checkpoints)
    mark = _checkpoint if checkpoint_fn is None else checkpoint_fn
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
            if D.project(g):
                projected += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > STEP_LIMIT_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) in want or (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
        if (u + 1) in want and len(slow) == u + 1:
            marks.append(mark(g, packed, subject, u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1]['acc']}")
    diag1, ratio1 = (None, None)
    if slow and len(slow) == U:
        try:
            diag1, ratio1 = E.ratio_against_unit(g, xb, yb)
        except Exception as exc:
            diag1, ratio1 = {"error": str(exc)}, None
    return {
        "updates": 0 if not slow else int(len(slow)),
        "refused": refused, "projections": projected, "refreshes": refreshes,
        "refresh_failures": refresh_failures, "wall_s": time.time() - t0,
        "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "checkpoints": marks,
        "diag_init": diag0, "delta_ratio_init": ratio0, "diag_final": diag1, "delta_ratio": ratio1,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    # The three published targets are the seed-0 screen. Other seeds are not compared to them.
    if (rec["arm"] == ARM_U1500 and int(rec.get("seed", 0)) == 0
            and int(rec["subject"]) in REPRO_U500 and not rec.get("repro_ok", False)):
        return False
    return True


def run_job(subject, arm, seed, U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    if arm == ARM_U1500:
        tr = train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    else:
        tr = F.train(g, packed, subject, seed, U, log=log)
        tr["checkpoints"] = []
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    repro_ok = True
    if arm == ARM_U1500 and int(seed) == 0 and int(subject) in REPRO_U500:
        got = {row["u"]: row["acc"] for row in tr["checkpoints"]}
        repro_ok = 500 in got and abs(got[500] - REPRO_U500[int(subject)]) <= 1e-9
    rec = {
        "stage": "M27E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "standardize": standardize, "repro_ok": bool(repro_ok),
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        if arm == ARM_U1500:
            rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
                "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                **({"confusion": te["confusion"]} if int(subject) == 1 else {}),
            }]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} repro={repro_ok} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM27E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{_u_of(arm)}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def _promotes(arm, mean, certs, sym):
    if not (all(certs) and all(s == 0.0 for s in sym)):
        return False
    if arm == ARM_U1500:
        return bool(mean >= U1500_AT)
    return bool(mean >= PROMOTE_AT)


def screen_decision():
    report = {"baseline": BASELINE, "line": PROMOTE_AT, "u1500_line": U1500_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, certs, sym, details = [], [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed")),
                                "repro_ok": None if rec is None else rec.get("repro_ok"),
                                "symmetry_gap": None if rec is None else rec.get("symmetry_gap")})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            sym.append(rec["symmetry_gap"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "acc_alpha0": rec["test"].get("acc_alpha0"),
                            "source_lda": rec["probes"]["source"]["acc_val"],
                            "big_lda": rec["probes"]["big"]["acc_val"],
                            "certified": certs[-1], "symmetry_gap": sym[-1]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = _promotes(arm, mean, certs, sym)
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - BASELINE,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired(arm):
    from scipy.stats import wilcoxon
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        base = np.asarray(M26[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        got = np.asarray(got, float)

        def _pack(d):
            if np.allclose(d, 0):
                return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
            w = int((d > 1e-12).sum())
            loss = int((d < -1e-12).sum())
            return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
                    "p": float(wilcoxon(d, alternative="two-sided").pvalue)}

        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_m26": _pack(got - base), "versus_c": _pack(got - cvec)}
    seed0 = out["seeds"].get("0") or {}
    versus = seed0.get("versus_m26") or {}
    out["crown"] = bool(seed0.get("ready") and versus.get("mean", -1) >= CROWN_DIFF and versus.get("p", 1) < 0.05)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    sub.add_parser("decide")
    sub.add_parser("paired")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps({arm: paired(arm) for arm in ARMS}, indent=2))
        return
    kind = "screen" if a.cmd == "screen" else "confirm"
    seed = 0 if a.cmd == "screen" else a.seed
    U = _u_of(a.arm)
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, U, kind=kind)


if __name__ == "__main__":
    main()
