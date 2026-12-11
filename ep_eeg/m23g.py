"""M23G: M22G outlet competition on the M32E dual graph and the M20C CSP graph.

The readout operator is the body of M22G ``build_wta_laplacian``. CSP features
are M20C ``pack_csp`` / ``build_csp``. No session is read at import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20c as C
from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m27e as P
from . import m32e as R
from .m31e import ARM_DUAL as M31_DUAL, pack_for as pack31

WTA_BUDGET = 0.30
HIDDEN_BUDGET = 0.10
READ_BUDGET = 0.50
RHO_CAP = 0.80
U_DUAL = 500
U_CSP = 1500
ARM_DUAL = "m23g_wta_dual_car_laplacian_u500"
ARM_CSP = "m23g_wta_csp_8band_u1500"
ARMS = (ARM_DUAL, ARM_CSP)
OUT = D.ROOT / "receipts" / "M23G"

# Published nine-subject accuracies, A01..A09. Frozen in reports/M23G_prereg.md.
M32E = {
    0: [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5, 0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    1: [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333, 0.375, 0.78125, 0.78125, 0.7083333333333334],
    2: [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667, 0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334],
}
M20C = {
    0: [0.7395833333333334, 0.4895833333333333, 0.7604166666666666, 0.40625, 0.625, 0.3229166666666667, 0.875, 0.6979166666666666, 0.7604166666666666],
    1: [0.7291666666666666, 0.4895833333333333, 0.7708333333333334, 0.4166666666666667, 0.6354166666666666, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666],
    2: [0.7395833333333334, 0.4895833333333333, 0.75, 0.4375, 0.6458333333333334, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666],
}
M22G = {
    0: [0.7604166666666666, 0.5, 0.7708333333333334, 0.4791666666666667, 0.4479166666666667, 0.40625, 0.75, 0.7916666666666666, 0.7083333333333334],
    1: [0.75, 0.4791666666666667, 0.7916666666666666, 0.46875, 0.4479166666666667, 0.4583333333333333, 0.78125, 0.75, 0.6979166666666666],
    2: [0.8125, 0.4791666666666667, 0.78125, 0.5, 0.3958333333333333, 0.4270833333333333, 0.7604166666666666, 0.78125, 0.6979166666666666],
}
M31E = {i: list(R.M31_SEEDS[i]) for i in range(3)}
M28E = {i: list(R.M28_SEEDS[i]) for i in range(3)}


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
    """M22G ``build_wta_laplacian`` on a spatial_hier free graph of any source count."""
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
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def _block(g, rows, cols):
    rows = np.asarray(rows, int).ravel()
    cols = np.asarray(cols, int).ravel()
    loc_r = {int(i): k for k, i in enumerate(rows)}
    loc_c = {int(i): k for k, i in enumerate(cols)}
    Mtx = np.zeros((len(rows), len(cols)))
    eff = np.asarray(g["lr"].brain.efficacy, float)
    for p, q, w in zip(g["pre"], g["post"], eff):
        if int(p) in loc_r and int(q) in loc_c:
            Mtx[loc_r[int(p)], loc_c[int(q)]] = w
    return Mtx


def common_fraction(Mtx):
    ones = np.ones(Mtx.shape[0])
    total = float(np.sum(Mtx ** 2))
    if total == 0.0:
        return 0.0
    common = float(np.sum((Mtx.T @ ones) ** 2) / len(ones))
    return common / total


def class_margin(means, y):
    vals = []
    for i, m in enumerate(np.asarray(means, float)):
        others = [m[k] for k in range(4) if k != int(y[i])]
        vals.append(float(m[int(y[i])] - max(others)))
    return float(np.mean(vals)) if vals else float("nan")


def activity_mode_split(act):
    act = np.asarray(act, float)
    common = act.mean(axis=1)
    diff = np.sqrt(np.mean((act - common[:, None]) ** 2, axis=1))
    denom = np.mean(np.abs(common))
    ratio = float(np.mean(diff) / denom) if denom > 0.0 else float("inf")
    return {
        "common_abs_mean": float(np.mean(np.abs(common))),
        "diff_rms_mean": float(np.mean(diff)),
        "diff_over_common": ratio,
    }


def _u_of(arm):
    if arm == ARM_DUAL:
        return U_DUAL
    if arm == ARM_CSP:
        return U_CSP
    raise ValueError(arm)


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == ARM_DUAL:
        g = apply_wta(P.build_bands(init, 14))
    elif arm == ARM_CSP:
        g = apply_wta(C.build_csp(init))
    else:
        raise ValueError(arm)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m23"] = arm
    return g


def pack_for(data, arm):
    if arm == ARM_DUAL:
        return pack31(data, M31_DUAL)
    if arm == ARM_CSP:
        return C.pack_csp(data)
    raise ValueError(arm)


def train(g, packed, subject, seed, U, arm):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projections = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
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
        if u + 1 == 20 and (float(np.median(slow)) > P.STEP_LIMIT_S or refused > 10):
            break
        if (u + 1) % 100 == 0 or u + 1 == U:
            print(f"[{arm} A{subject:02d} s{seed}] u={u + 1} refused={refused} "
                  f"refresh_fail={refresh_failures} t={time.time() - t0:.0f}", flush=True)
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
    }


def _score(g, packed):
    sc, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    _, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    means = D.trial_mean(A[:, :, g["out"]], ok)
    tr_means = D.trial_mean(Atr[:, :, g["out"]], oktr)
    sc["class_margin"] = class_margin(means, packed["yval"])
    sc["activity_modes"] = activity_mode_split(means)
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(tr_means, packed["ytrain"], means, packed["yval"])
    return sc, probes


def run_job(subject, arm, seed):
    U = _u_of(arm)
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"{arm} failed init checks rho={rho0} sym={sym0} cert={cert0.get('certified')}")
    modes0 = common_fraction(_block(g, g["big"].ravel(), g["out"]))
    tr = train(g, packed, subject, seed, U, arm)
    rec = {
        "stage": "M23G", "arm": arm, "subject": int(subject), "seed": int(seed), "U": U,
        "ns": int(g["ns"]), "alpha": float(g["alpha"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "common_fraction_init": modes0, "train": tr, "e_seal": seal,
        "crashed": bool(tr["crashed"]),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
    }
    if not tr["crashed"]:
        sc, probes = _score(g, packed)
        pred = sc.pop("pred", None)
        rec.update({
            "test": sc, "pred": pred, "y": packed["yval"].tolist(), "probes": probes,
            "common_fraction_end": common_fraction(_block(g, g["big"].ravel(), g["out"])),
            "row_mass_end": free_row_mass(g),
            "certified_end": bool(E.certificate_now(g).get("certified")),
            "symmetry_end": E.symmetry_gap(g),
        })
        print(f"[{arm} A{subject:02d} s{seed}] acc={sc['acc']:.6f} "
              f"class_margin={sc['class_margin']:.6e}", flush=True)
    from ep_eeg.m13_common import env_info, now, write_receipt
    rec["env"] = env_info()
    path = OUT / f"{arm}_A{subject:02d}_s{seed}.json"
    write_receipt(path, {"finished": now(), **rec})
    return rec


def _path(arm, subject, seed):
    return OUT / f"{arm}_A{subject:02d}_s{seed}.json"


def load_job(arm, subject, seed):
    path = _path(arm, subject, seed)
    if path.exists():
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    return run_job(subject, arm, seed)


def paired(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(d.mean()),
            "wins": wins, "ties": int(len(d) - wins - losses), "losses": losses, "p": p}


def _nine(arm, seed):
    acc = []
    for subject in range(1, 10):
        rec = json.loads(_path(arm, subject, seed).read_text())
        if rec.get("crashed") or "test" not in rec or not rec.get("certified_end"):
            return None
        if rec.get("symmetry_end") != 0.0 or rec["test"].get("settle_rate", 0) < 0.98:
            return None
        acc.append(rec["test"]["acc"])
    return acc


def summarize(arm):
    seeds = {}
    mat = []
    for seed in (0, 1, 2):
        acc = _nine(arm, seed)
        if acc is None:
            seeds[str(seed)] = None
            continue
        mat.append(acc)
        seeds[str(seed)] = {
            "acc": acc,
            "vs_M32E": paired(acc, M32E[seed]),
            "vs_M20C": paired(acc, M20C[seed]),
            "vs_M22G": paired(acc, M22G[seed]),
            "vs_M31E": paired(acc, M31E[seed]),
            "vs_M28E": paired(acc, M28E[seed]),
        }
    out = {"arm": arm, "seeds": seeds}
    if len(mat) < 3:
        out["three_seed"] = {"ready": False}
        out["crown"] = False
        return out
    means = np.mean(mat, axis=0)
    versus = {
        "M32E": paired(means, np.mean(list(M32E.values()), axis=0)),
        "M20C": paired(means, np.mean(list(M20C.values()), axis=0)),
        "M22G": paired(means, np.mean(list(M22G.values()), axis=0)),
        "M31E": paired(means, np.mean(list(M31E.values()), axis=0)),
        "M28E": paired(means, np.mean(list(M28E.values()), axis=0)),
    }
    crown = bool(
        versus["M32E"]["mean_diff"] > 0 and versus["M32E"]["p"] < 0.05
        and versus["M20C"]["mean_diff"] > 0 and versus["M20C"]["p"] < 0.05
    )
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": float(means.mean()), "versus": versus}
    out["crown"] = crown
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--arm", required=True, choices=ARMS)
    j.add_argument("--subject", type=int, required=True)
    j.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(summarize(a.arm), indent=2))
        return
    load_job(a.arm, a.subject, a.seed)


if __name__ == "__main__":
    main()
