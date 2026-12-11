"""M41D: a 0.90 free-row-mass ceiling, and a doubled big lake at that ceiling.

T-val is runs 0-3 train and runs 4-5 validation. The E session is loaded
only by a transfer job, after a T-val mean has beaten M38E. Features stay
the M38E 128-source pack.
"""
from __future__ import annotations
import argparse, hashlib, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from dataclasses import replace

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m36e import (
    HIDDEN_BUDGET, READ_BUDGET, WTA_BUDGET, _jsonable, _relearner,
    _scale_mask, apply_wta, free_row_mass, paley_read_signs,
)
from .m37e import DECAY, split_sensory, pack as pack_phasic

U = 1500
CAP = 0.90
LINE = 0.7141203703703703
ARM_CAP = "m41d_free_row_mass_090_on_m38e"
ARM_WIDE = "m41d_mass_090_big_lake_2x_on_m38e"
ARMS = (ARM_CAP, ARM_WIDE)
N_BIG_PER_WIDE = 8
OUT = D.ROOT / "receipts" / "M41D"


def paley_columns(q, n_cols=4):
    """Balanced orthogonal columns of the Paley Hadamard of order q+1, skipping the first."""
    if q % 4 != 3:
        raise ValueError("Paley order q+1 needs a prime q congruent to 3 mod 4")
    residues = {pow(i, 2, q) for i in range(1, q)}

    def chi(x):
        x %= q
        if x == 0:
            return 0.0
        return 1.0 if x in residues else -1.0

    quad = np.array([[chi((j - i) % q) for j in range(q)] for i in range(q)], float)
    order = q + 1
    hadamard = np.zeros((order, order))
    hadamard[0, 0] = 1.0
    hadamard[0, 1:] = 1.0
    hadamard[1:, 0] = 1.0
    hadamard[1:, 1:] = quad - np.eye(q)
    cols = hadamard[:, 1:1 + n_cols]
    if cols.shape != (order, n_cols):
        raise RuntimeError(cols.shape)
    return cols


def _layout(n_sources, n_big_per):
    small0 = int(n_sources)
    big0 = small0 + D.N_LAKES * D.N_SMALL
    out0 = big0 + D.N_LAKES * int(n_big_per)
    n = out0 + D.N_OUT
    small = np.arange(small0, big0).reshape(D.N_LAKES, D.N_SMALL)
    big = np.arange(big0, out0).reshape(D.N_LAKES, int(n_big_per))
    out = np.arange(out0, n)
    return small, big, out, n


def _bridge_double(bucket, small, big, rng):
    """Each small neuron has two excitatory partners inside its own big lake."""
    if small.shape != (D.N_LAKES, D.N_SMALL) or big.shape != (D.N_LAKES, N_BIG_PER_WIDE):
        raise RuntimeError("the doubled bridge is defined on 4 small and 8 big neurons per lake")
    matched = set()
    for lake in range(D.N_LAKES):
        for k in range(D.N_SMALL):
            for partner in (k, k + D.N_SMALL):
                D._pair(bucket, int(small[lake, k]), int(big[lake, partner]), 1.0, "bridge")
                matched.add((int(small[lake, k]), int(big[lake, partner])))
    for src in small.ravel():
        for dst in big.ravel():
            if (int(src), int(dst)) in matched:
                continue
            sign = 1.0 if rng.random() < 0.5 else -1.0
            D._pair(bucket, int(src), int(dst), D.BRIDGE_OFF * sign, "bridge")


def _apply_signs(g, signs, eta=D.ETA):
    """Same outlet competition as apply_wta, with an explicit read-sign matrix."""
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
    big = g["big"].ravel()
    out = np.asarray(g["out"], int)
    if signs.shape != (len(big), len(out)):
        raise RuntimeError("read signs do not match the big lake and the outlets")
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
        eff[i] = sgn * abs(float(eff[i]))
    eff = _scale_mask(eff, pre, post, read, lip, n, READ_BUDGET)
    iu, ju = np.triu_indices(len(out), 1)
    extra_pre = np.concatenate([out[iu], out[ju]])
    extra_post = np.concatenate([out[ju], out[iu]])
    pre = np.concatenate([pre, extra_pre])
    post = np.concatenate([post, extra_post])
    eff = np.concatenate([eff, -np.ones(extra_pre.size)])
    path = np.concatenate([path, np.full(extra_pre.size, 6, np.int64)])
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


def build_wide(init_seed, n_src=128):
    """M38E budgets on a big lake of 8 neurons per lake. Depth stays one."""
    rng = np.random.default_rng(int(init_seed))
    small, big, out, n = _layout(n_src, N_BIG_PER_WIDE)
    bucket = {"pre": [], "post": [], "eff": [], "path": []}
    posts = small.ravel()
    for src in range(int(n_src)):
        D._push(bucket, np.full(len(posts), src), posts, rng.uniform(0.5, 1.5, size=len(posts)), "sense")
    for lake in range(D.N_LAKES):
        nodes = small[lake]
        for a in range(D.N_SMALL):
            for b in range(a + 1, D.N_SMALL):
                sign = 1.0 if rng.random() < 0.5 else -1.0
                D._pair(bucket, int(nodes[a]), int(nodes[b]), sign, "local_s")
    _bridge_double(bucket, small, big, rng)
    big_all = big.ravel()
    for a in range(len(big_all)):
        for b in range(a + 1, len(big_all)):
            sign = 1.0 if rng.random() < 0.5 else -1.0
            D._pair(bucket, int(big_all[a]), int(big_all[b]), sign, "local_b")
    D._bipartite(bucket, big_all, out, rng, "read")
    pre = np.concatenate(bucket["pre"])
    post = np.concatenate(bucket["post"])
    eff = np.concatenate(bucket["eff"])
    path = np.concatenate(bucket["path"])
    from cadence.learning import evenodd_neuron_model
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(int(n_src)), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    for name, budget in D.BUDGET.items():
        if name == "joint":
            continue
        eff = D._scale(eff, pre, post, path == D.PATHS[name], lip, n, budget)
    owners = np.full(int(n_src), -1, int)
    g = _relearner(int(n_src), pre, post, eff, path, small, big, out, D.ETA, owners)
    g = split_sensory(g)
    return _apply_signs(g, paley_columns(23, 4))


def _finish_graph(g):
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["free_cap"] = CAP
    return g


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == ARM_CAP:
        g = apply_wta(split_sensory(C21.build_sources(init, 128)))
    elif arm == ARM_WIDE:
        g = build_wide(init, 128)
    else:
        raise ValueError(arm)
    return _finish_graph(g)


def pack(data):
    return pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")


def _evaluate(g, sources, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    nsub = int(sources.shape[1])
    n = len(y)
    big = g["big"].ravel()
    width = len(big)
    A = np.zeros((n * nsub, g["n"]))
    OK = np.zeros(n * nsub, bool)
    alpha = float(g["alpha"])
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h = np.zeros((B, width))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = E.equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * nsub + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    ok = OK.reshape(n, nsub)
    out_act = A[:, g["out"]].reshape(n, nsub, D.N_OUT)
    pred, _ = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    pooled = D.trial_mean(out_act, ok)
    sc.update(D._margin_stats(pooled))
    sc["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()
    sc["pred"] = pred.tolist()
    feats = {
        "source": D.trial_mean(A[:, :g["ns"]].reshape(n, nsub, g["ns"]), ok),
        "small": D.trial_mean(A[:, g["small"].ravel()].reshape(n, nsub, -1), ok),
        "big": D.trial_mean(A[:, big].reshape(n, nsub, width), ok),
    }
    return sc, feats, A.reshape(n, nsub, g["n"]), ok


def _train(g, packed, subject, seed, log):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    cap = float(g["free_cap"])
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
            if D.project(g, free_cap=cap):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000) and len(slow) == u + 1:
            te, _, _, _ = _evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
        "free_cap": cap,
    }


def _probes(g, packed):
    te, feats, A, ok = _evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, Atr, oktr = _evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(
        D.trial_mean(Atr[:, :, g["out"]], oktr), packed["ytrain"],
        D.trial_mean(A[:, :, g["out"]], ok), packed["yval"])
    saved = g["alpha"]
    g["alpha"] = 0.0
    try:
        te0, _, _, _ = _evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    finally:
        g["alpha"] = saved
    te["acc_alpha0"] = te0["acc"]
    return te, tr_sc, probes


def run_job(subject, arm, seed, kind="confirm", data=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = D.load_t(subject)
    packed = data["packed"] if kind == "transfer" and "packed" in data else pack(data)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0} cert={cert0.get('certified')}")
    trained = _train(g, packed, subject, seed, log)
    cert1 = E.certificate_now(g)
    rho1 = free_row_mass(g)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M41D", "protocol": "Tval" if kind == "confirm" else "T_to_E",
        "subject": int(subject), "arm": arm, "seed": int(seed), "U": U,
        "n_sources": int(g["ns"]), "n_big": int(len(g["big"].ravel())),
        "n_small": int(len(g["small"].ravel())), "free_cap": CAP,
        "decay": float(g["lr"].config.decay),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": _jsonable(cert0), "cert_end": _jsonable(cert1),
        "row_mass_init": rho0, "row_mass_end": rho1, "symmetry_init": sym0,
        "sense_condition": sense, "train": trained,
        "symmetry_gap": E.symmetry_gap(g), "crashed": bool(trained["crashed"]),
        "certified_end": bool(cert1.get("certified")), "e_seal": seal, "env": env_info(),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not trained["crashed"]:
        te, tr_sc, probes = _probes(g, packed)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "probes": probes, "pred": pred,
            "y": np.asarray(packed["yval"]).tolist(),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        log(f"DONE {rec['protocol']} acc={te['acc']:.4f} rho={rho1:.4f}")
    folder = "confirm" if kind == "confirm" else "transfer"
    write_receipt(OUT / folder / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json", rec)
    return rec


def _existing(kind, arm, subject, seed):
    path = OUT / kind / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json"
    return path if path.is_file() else None


def _transfer_data(subject):
    from eval.holdout import load_e_session
    from eval import preprocess as P
    from ep_eeg.data import _runs_T
    os.environ["EPEEG_GATE"] = "1"
    runs_t = _runs_T(subject)
    runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
    pp = P.fit_preproc(runs_t)
    seg_t, y_t = P.epochs(runs_t, pp)
    seg_e, y_e = P.epochs(runs_e, pp)
    return {"train": {"seg": seg_t, "y": y_t}, "val": {"seg": seg_e, "y": y_e}}


def _run_missing(arm, kind="confirm"):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(kind, arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            data = _transfer_data(subject) if kind == "transfer" else None
            run_job(subject, arm, seed, kind=kind, data=data, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--transfer", choices=ARMS)
    a = ap.parse_args(argv)
    if a.transfer:
        _run_missing(a.transfer, kind="transfer")
        return
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm, --all, or --transfer")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
