"""M36E: 64 CAR CSP sources beside 64 Laplacian CSP sources, and the M23G outlet.

This file does not load an E session.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import LAM, M21_MEAN, M21_SEEDS, M32_MEAN, M32_SEEDS, NEIGHBORS, fit_extremal, laplacian

U = 1500
GAMMA = 0.05
WTA_BUDGET = 0.30
HIDDEN_BUDGET = 0.10
READ_BUDGET = 0.50
RHO_CAP = 0.80
CROWN_P = 0.05
M35_GRAND = 0.683641975308642
BANDS8 = C20.BANDS8
ARM_DUAL = "m36e_dual_car_laplacian_shrinkage_csp_8band"
ARM_WTA = "m36e_8band_laplacian_shrinkage_csp_wta"
ARMS = (ARM_DUAL, ARM_WTA)
N_SRC = {ARM_DUAL: 128, ARM_WTA: 64}
OUT = D.ROOT / "receipts" / "M36E"
M35_SEEDS = [
    [0.7395833333333334, 0.5208333333333334, 0.8229166666666666, 0.625, 0.59375, 0.4375, 0.8645833333333334, 0.7916666666666666, 0.7395833333333334],
    [0.7395833333333334, 0.5520833333333334, 0.8229166666666666, 0.6041666666666666, 0.59375, 0.4270833333333333, 0.8645833333333334, 0.78125, 0.7395833333333334],
    [0.7604166666666666, 0.5104166666666666, 0.8229166666666666, 0.6145833333333334, 0.5833333333333334, 0.4375, 0.875, 0.8333333333333334, 0.7604166666666666],
]
M35_MEAN = [0.7465277777777778, 0.5277777777777778, 0.8229166666666666, 0.6145833333333334, 0.5902777777777778,
            0.43402777777777773, 0.8680555555555557, 0.8020833333333334, 0.7465277777777778]


def car(seg):
    """Subtract the 22-lead mean at each time."""
    seg = np.asarray(seg, np.float64)
    return seg - seg.mean(axis=1, keepdims=True)


def paley_read_signs():
    """Four balanced orthogonal columns of the order-12 Paley Hadamard."""
    q = 11
    residues = {pow(i, 2, q) for i in range(1, q)}

    def chi(x):
        x %= q
        if x == 0:
            return 0
        return 1.0 if x in residues else -1.0

    quad = np.array([[chi((j - i) % q) for j in range(q)] for i in range(q)], float)
    H = np.zeros((12, 12))
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = quad - np.eye(q)
    return H[:, 1:5]


def _scale_mask(eff, pre, post, mask, lip, n, budget):
    mass = np.bincount(post, np.abs(eff) * lip[pre] * mask, minlength=n)
    peak = float(mass.max()) if np.any(mask) else 0.0
    if peak <= 0.0:
        raise RuntimeError("pathway has no mass")
    out = eff.copy()
    out[mask] *= budget / peak
    return out


def _relearner(ns, pre, post, eff, path, small, big, out, eta, owners):
    n = int(max(pre.max(), post.max())) + 1
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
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
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": (pre >= ns) & (post >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def apply_wta(g, eta=D.ETA):
    """M23G outlet competition on a spatial_hier free graph."""
    pre = np.asarray(g["pre"]).copy()
    post = np.asarray(g["post"]).copy()
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    path = np.asarray(g["path"]).copy()
    lip = g["lip"]
    n = g["n"]
    local = path == D.PATHS["local_b"]
    eff[local] = np.abs(eff[local])
    eff = _scale_mask(eff, pre, post, local, lip, n, HIDDEN_BUDGET)
    read = path == D.PATHS["read"]
    signs = paley_read_signs()
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    if len(big) != signs.shape[0] or len(out) != signs.shape[1]:
        raise RuntimeError("Hadamard width does not match the big lake and the outlets")
    loc_b = {int(i): k for k, i in enumerate(big)}
    loc_o = {int(i): k for k, i in enumerate(out)}
    for i in np.flatnonzero(read):
        a, b = int(pre[i]), int(post[i])
        if a in loc_b and b in loc_o:
            sgn = signs[loc_b[a], loc_o[b]]
        elif b in loc_b and a in loc_o:
            sgn = signs[loc_b[b], loc_o[a]]
        else:
            raise RuntimeError("read edge is not between the big lake and an outlet")
        eff[i] = sgn * abs(eff[i])
    eff = _scale_mask(eff, pre, post, read, lip, n, READ_BUDGET)
    iu, ju = np.triu_indices(len(out), 1)
    extra_pre = np.concatenate([out[iu], out[ju]])
    extra_post = np.concatenate([out[ju], out[iu]])
    extra_eff = -np.ones(extra_pre.size)
    extra_path = np.full(extra_pre.size, 6, np.int64)
    pre = np.concatenate([pre, extra_pre])
    post = np.concatenate([post, extra_post])
    eff = np.concatenate([eff, extra_eff])
    path = np.concatenate([path, extra_path])
    built = _relearner(g["ns"], pre, post, eff, path, g["small"], g["big"], out, eta, g["owners"])
    wta = built["path"] == 6
    eff2 = _scale_mask(
        np.asarray(built["lr"].brain.efficacy, float), built["pre"], built["post"], wta,
        built["lip"], built["n"], WTA_BUDGET,
    )
    built["lr"].brain = built["lr"].brain.with_parameters(
        efficacy=eff2, bias=np.asarray(built["lr"].brain.bias, float)
    )
    return built


def free_row_mass(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre, post = g["pre"], g["post"]
    inc = np.bincount(post, np.abs(eff) * g["lip"][pre] * g["ff"], minlength=g["n"])
    inc[: g["ns"]] = 0.0
    return float(inc.max())


def pack(data, arm):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    if arm == ARM_DUAL:
        f_car = fit_extremal(car(seg_tr), ytr, BANDS8, reg=GAMMA)
        f_lap = fit_extremal(laplacian(seg_tr), ytr, BANDS8, reg=GAMMA)
        car_tr = C20.csp_logpower(car(seg_tr), f_car, BANDS8)
        car_va = C20.csp_logpower(car(seg_va), f_car, BANDS8)
        lap_tr = C20.csp_logpower(laplacian(seg_tr), f_lap, BANDS8)
        lap_va = C20.csp_logpower(laplacian(seg_va), f_lap, BANDS8)
        raw_tr = np.concatenate([car_tr, lap_tr], axis=-1)
        raw_va = np.concatenate([car_va, lap_va], axis=-1)
        filters = np.stack([f_car, f_lap], 0)
    elif arm == ARM_WTA:
        f_lap = fit_extremal(laplacian(seg_tr), ytr, BANDS8, reg=GAMMA)
        raw_tr = C20.csp_logpower(laplacian(seg_tr), f_lap, BANDS8)
        raw_va = C20.csp_logpower(laplacian(seg_va), f_lap, BANDS8)
        filters = f_lap
    else:
        raise ValueError(arm)
    if raw_tr.shape[-1] != N_SRC[arm]:
        raise RuntimeError(f"expected {N_SRC[arm]} sources, got {raw_tr.shape[-1]}")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in BANDS8]
    meta["reg"] = GAMMA
    meta["n_sources"] = int(N_SRC[arm])
    meta["laplacian"] = arm == ARM_WTA or arm == ARM_DUAL
    meta["car"] = arm == ARM_DUAL
    return {
        "train": ztr, "val": zva, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, N_SRC[arm])
    if arm == ARM_WTA:
        g = apply_wta(g)
    elif arm != ARM_DUAL:
        raise ValueError(arm)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m36"] = arm
    return g


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if rec.get("arm") == ARM_WTA and float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def _train_wta(g, packed, subject, seed, U, log):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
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
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000) and len(slow) == u + 1:
            te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
            log(f"checkpoint u={u + 1} acc={te['acc']}")
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _outlet_lda(g, packed):
    _, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    _, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    tr_means = D.trial_mean(Atr[:, :, g["out"]], oktr)
    means = D.trial_mean(A[:, :, g["out"]], ok)
    probes["outlet"] = D.lda_probe(tr_means, packed["ytrain"], means, packed["yval"])
    return probes


def run_job(subject, arm, seed, U=U, kind="confirm"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0:
        raise RuntimeError(f"init certificate or symmetry failed for {arm}")
    if arm == ARM_WTA and rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"initial free row mass {rho0} exceeds 0.80")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    if arm == ARM_WTA:
        tr = _train_wta(g, packed, subject, seed, U, log)
    else:
        tr = C20.train_job(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float), csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M36E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        probes = _outlet_lda(g, packed)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"],
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": probes,
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM36E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def sign_flip(d):
    d = np.asarray(d, float)
    obs = abs(float(d.sum()))
    n = int(d.size)
    count = 0
    total = 1 << n
    for mask in range(total):
        signed = 0.0
        for i in range(n):
            signed += d[i] if (mask >> i) & 1 else -d[i]
        if abs(signed) + 1e-12 >= obs:
            count += 1
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "sum": float(d.sum()), "p": count / total,
            "win": win, "tie": n - win - loss, "loss": loss}


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _subject_means(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def _versus(diff):
    table = {"m35": M35_MEAN, "m21": M21_MEAN, "m32": M32_MEAN}
    return {name: sign_flip(diff - np.asarray(vec)) for name, vec in table.items()}


def _seed_table(seed):
    return {"m35": M35_SEEDS[seed], "m21": M21_SEEDS[seed], "m32": M32_SEEDS[seed]}


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float)
        versus = {name: sign_flip(diff - np.asarray(vec)) for name, vec in _seed_table(seed).items()}
        out["seeds"][str(seed)] = {"acc": got, "mean": float(diff.mean()), "versus": versus}
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = _versus(means)
    grand = float(means.mean())
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": grand, "versus": versus}
    out["crown"] = bool(versus["m21"]["p"] < CROWN_P and grand > M35_GRAND)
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
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed)


if __name__ == "__main__":
    main()
