"""M26E: a slower big-lake carry, or log-power mu and beta sources.

Both arms keep g = 1, U = 500, and the fresh causal cache. The tau-8 arm
changes only the scalar gain. The log-power arm copies the free synapses of
spatial_hier and replaces the clamped drive.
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
from .m24e import C_SEED, HALF

EPS = 1e-12
MU_BAND = (8.0, 12.0)
BETA_BAND = (13.0, 30.0)
ALPHA_TAU8 = float(np.exp(-1.0 / 8.0))
HALF_SCREEN = 0.53125
PROMOTE_AT = 0.55625
CROWN_DIFF = 0.025
U = 500
ARM_TAU8 = "bsl_carry_fresh_tau8"
ARM_LOG = "bsl_carry_logpower_mubeta"
ARMS = (ARM_TAU8, ARM_LOG)
OUT = D.ROOT / "receipts" / "M26E"


def logpower_raw(seg):
    """(n, 22, 750) -> (n, 11, 44) log power, mu then beta. Not standardized."""
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for lo, hi in (MU_BAND, BETA_BAND):
        sw = subwindows(D.bandpass(seg, lo, hi))
        car = sw - sw.mean(axis=2, keepdims=True)
        power = np.mean(car * car, axis=-1)
        parts.append(np.log(EPS + power))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def fit_standardize(train_rows):
    rows = np.asarray(train_rows, float)
    if rows.ndim != 2 or rows.shape[1] != D.NL * 2:
        raise ValueError("standardization needs (rows, 44) training features")
    mean = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def apply_standardize(feat, mean, std):
    return (np.asarray(feat, float) - mean) / std


def _edge_map(pre, post, eff):
    return {(int(a), int(b)): float(w) for a, b, w in zip(pre, post, eff)}


def build_mubeta(init_seed, eta=D.ETA):
    """Free synapses copied from spatial_hier. Sensory weights duplicated onto mu and beta."""
    src = D.build("spatial_hier", init_seed, eta=eta)
    shift = D.NL
    ns = D.NL * 2
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    if np.any((pre[sense] >= D.NL) | (post[sense] < D.NL)):
        raise RuntimeError("sensory edges are not clamped sources into the lakes")
    if np.any((pre[~sense] < D.NL) | (post[~sense] < D.NL)):
        raise RuntimeError("a free edge touches a source")
    pieces_pre = [pre[~sense] + shift, pre[sense], pre[sense] + D.NL]
    pieces_post = [post[~sense] + shift, post[sense] + shift, post[sense] + shift]
    pieces_eff = [eff[~sense], eff[sense], eff[sense]]
    pieces_path = [path[~sense], path[sense], path[sense]]
    pre_n = np.concatenate(pieces_pre)
    post_n = np.concatenate(pieces_post)
    eff_n = np.concatenate(pieces_eff)
    path_n = np.concatenate(pieces_path)
    small, big, out, n = D.layout(ns)
    if not (np.array_equal(small, src["small"] + shift) and np.array_equal(big, src["big"] + shift)
            and np.array_equal(out, src["out"] + shift)):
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
    owners = np.concatenate([D.lake_of_channel(), D.lake_of_channel()])
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl, "copied_from": "spatial_hier",
    }


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_mubeta(init) if arm == ARM_LOG else D.build("spatial_hier", init, eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = ALPHA_TAU8 if arm == ARM_TAU8 else F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m26"] = arm
    return g


def pack_log(data):
    raw_tr = logpower_raw(data["train"]["seg"])
    raw_va = logpower_raw(data["val"]["seg"])
    mean, std = fit_standardize(raw_tr.reshape(-1, D.NL * 2))
    return {
        "train": apply_standardize(raw_tr, mean, std),
        "val": apply_standardize(raw_va, mean, std),
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {"mean": mean, "std": std, "eps": EPS, "mu": list(MU_BAND), "beta": list(BETA_BAND)},
    }


def run_job(subject, arm, seed, U=U, kind="screen"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    if arm == ARM_LOG:
        packed = pack_log(data)
        standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    else:
        packed = D.pack(data, "spatial_hier")
        standardize = None
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = F.train(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    rec = {
        "stage": "M26E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "standardize": standardize,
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
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM26E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end") or not rec.get("cert_init", {}).get("certified", True):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def screen_decision():
    report = {"half": HALF_SCREEN, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, certs, details = [], [], []
        ready = True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if rec is None or not valid_score(rec) or "test" not in rec:
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed"))})
                break
            accs.append(rec["test"]["acc"])
            certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "lag1_gap": rec["test"].get("lag1_gap"), "acc_alpha0": rec["test"].get("acc_alpha0"),
                            "source_lda": rec["probes"]["source"]["acc_val"],
                            "big_lda": rec["probes"]["big"]["acc_val"], "certified": certs[-1]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= PROMOTE_AT and all(certs))
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - HALF_SCREEN,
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
        half = np.asarray(HALF[seed], float)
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
                                   "versus_half": _pack(got - half), "versus_c": _pack(got - cvec)}
    seed0 = out["seeds"].get("0") or {}
    versus = seed0.get("versus_half") or {}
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
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, kind=kind)


if __name__ == "__main__":
    main()
