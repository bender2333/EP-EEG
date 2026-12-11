"""M19B: pool-outlet coupling, a shallower graph, and row-mass inside the 0.8 cap.

T session only. The promotion rule is reports/M19B_prereg.md, pushed before these runs.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "M14_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m14 as M
from . import m15_common as C15
from .m14_probe import lda_scores
from .m16_spatial import broadband_csp
from .m18_fix import rms_step
from .m18_mech import _batch, measure_graph
from .m18_synth import subspace_energy

ROOT = M.ROOT
OUT = ROOT / "receipts" / "M19B"
WEIGHTS = OUT / "weights"
SCREEN_SUBJECTS = (1, 3, 8)
CANDIDATES = ("skip_rms", "nolake_rms", "strong_skip", "nolake_strong")
MODES = ("C",) + CANDIDATES
# Published grid, u=500, receipts/M14/grid, eta=0.3, seed 0. Replication check only.
PUBLISHED_C = {1: 0.4479166666666667, 3: 0.3229166666666667, 8: 0.59375}
BUDGETS = {
    "strong_skip": {"pool": 0.60, "read": 0.05, "lat": 0.05, "out": 0.20, "skip": 0.45},
    "nolake_strong": {"pool": 0.62},
}
GRAPH = {"C": "C", "skip_rms": "C_skip", "nolake_rms": "C_nolake",
         "strong_skip": "C_skip", "nolake_strong": "C_nolake"}
STEP = {"C": "ep", "strong_skip": "ep", "nolake_strong": "ep",
        "skip_rms": "rms_mom", "nolake_rms": "rms_mom"}


class _budgets:
    def __init__(self, overrides):
        self.overrides = overrides
        self.saved = None

    def __enter__(self):
        self.saved = dict(M.BUDGET_INIT)
        if self.overrides:
            M.BUDGET_INIT.update(self.overrides)
        return self

    def __exit__(self, *exc):
        M.BUDGET_INIT.clear()
        M.BUDGET_INIT.update(self.saved)


def build_mode(mode, subject, seed):
    if mode not in MODES:
        raise KeyError(mode)
    with _budgets(BUDGETS.get(mode)):
        g = M.build(GRAPH[mode], 14500 + 100 * subject + seed, eta=0.3)
    if STEP[mode] == "rms_mom":
        g["velocity"] = np.zeros(g["lr"].brain.connectome.synapses)
    g["m19_mode"] = mode
    return g


def _prod(values):
    if any(v is None for v in values):
        return None
    return float(np.prod(values))


def annotate_nudge(mech):
    gains = mech.get("hop_gain") or {}
    two = _prod([gains.get("outlet->pool"), gains.get("pool->front")])
    three = _prod([gains.get("outlet->column"), gains.get("column->pool"), gains.get("pool->front")])
    front = (mech.get("layers") or {}).get("front", {}).get("abs_delta")
    outlet = (mech.get("layers") or {}).get("outlet", {}).get("abs_delta")
    mech["product_two_hop"] = two
    mech["product_three_hop"] = three
    if two is not None:
        mech["backward_product"] = two
        mech["backward_path"] = "outlet->pool->front"
    elif three is not None:
        mech["backward_product"] = three
        mech["backward_path"] = "outlet->column->pool->front"
    else:
        mech["backward_product"] = None
        mech["backward_path"] = None
    mech["delta_front_over_outlet"] = None if not front or not outlet else float(front / outlet)
    return mech


def trial_pack(g, X, y, ytr):
    """One settle. Decision uses the frozen aggregator; pool features are the same qualified mean."""
    from eval.scoring import aggregate, fallback_class, score
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(X)
    A, ok = M.settle(g, X.reshape(n * M.N_SUB, -1))
    ok = ok.reshape(n, M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, M.N_SUB, 4)
    pred, rej = aggregate(out_act, ok, fallback_class(ytr))
    w = ok.astype(float)[..., None]
    cnt = w.sum(1)
    denom = np.maximum(cnt, 1.0)
    outlet_mean = (out_act * w).sum(1) / denom
    pools = None
    if g["pools"] is not None:
        idx = np.asarray(g["pools"], int)
        raw = A[:, idx].reshape(n, M.N_SUB, idx.size)
        pools = (raw * w).sum(1) / denom
    sc = score(y, pred, ok)
    return {"score": sc, "pred": np.asarray(pred, int), "rejected": np.asarray(rej, bool),
            "outlet_mean": outlet_mean, "pools": pools, "y": np.asarray(y, int)}


def outlet_stats(pack):
    y = pack["y"]
    pred = pack["pred"]
    mean = np.asarray(pack["outlet_mean"], float)
    rej = np.asarray(pack["rejected"], bool)
    keep = ~rej
    margins = []
    for i in np.flatnonzero(keep):
        t = int(y[i])
        rival = float(np.max(mean[i, np.arange(4) != t]))
        margins.append(float(mean[i, t] - rival))
    margins = np.asarray(margins, float)
    used = mean[keep]
    cm = np.zeros((4, 4), int)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    recall = []
    for c in range(4):
        msk = y == c
        recall.append(None if not np.any(msk) else float(np.mean(pred[msk] == c)))
    empty = used.size == 0
    return {"pred": pred.astype(int).tolist(), "y": y.astype(int).tolist(), "recall": recall,
            "confusion": cm.tolist(),
            "margin_mean": None if margins.size == 0 else float(margins.mean()),
            "margin_median": None if margins.size == 0 else float(np.median(margins)),
            "margin_positive_fraction": None if margins.size == 0 else float(np.mean(margins > 0)),
            "n_margin": int(margins.size), "rejected_trials": int(rej.sum()),
            "mean": None if empty else used.mean(0).tolist(),
            "std": None if empty else used.std(0).tolist(),
            "std_pooled": None if empty else float(used.std()), "std_ddof": 0}


def slim_cert(cert):
    keys = ("certified", "rate", "row_mass", "row_mass_free", "mass_limit", "adaptation", "dt", "lipschitz")
    return {k: cert.get(k) for k in keys}


def _xy(data):
    X = np.asarray(data["Xtr"])
    flat = X.reshape(-1, X.shape[-1])
    y = np.repeat(np.asarray(data["ytr"]), X.shape[1] if X.ndim == 3 else 1)
    return flat, y


def _warmup(g, X):
    """One untied settle so the first timed update is not a compiler pass. Not a parameter update."""
    g["lr"].brain.equilibrate(M.drive(g, X[:2]), budget=M.BUDGET, tolerance=M.TOL, damping=3)


def train_loop(g, data, mode, seed, U, log=print):
    from cadence.learning import LearningPhaseError
    X, y = _xy(data)
    batch = 128 if STEP[mode] == "rms_mom" else 64
    rng = np.random.default_rng(14000 + seed)
    nb = max(1, len(X) // batch)
    refused = 0
    slow = []
    curve = []
    W0 = M.front_matrix(g)
    _warmup(g, X)
    t0 = time.time()
    crashed = False
    ran = 0
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * batch:(u % nb + 1) * batch]
        ts = time.time()
        try:
            if STEP[mode] == "rms_mom":
                rms_step(g, X[sl], y[sl])
            else:
                M.ep_step(g, X[sl], y[sl])
                M.project(g)
        except LearningPhaseError:
            refused += 1
            if STEP[mode] != "rms_mom":
                M.project(g)
        slow.append(time.time() - ts)
        ran = u + 1
        if ran == 20:
            med = float(np.median(slow))
            if med > 15.0 or refused > 10:
                crashed = True
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if ran % 250 == 0 or ran == U:
            pack = trial_pack(g, data["Xte"], data["yte"], data["ytr"])
            rel = M.front_stats(g, W0)["rel_change"]
            row = {"u": ran, "acc": pack["score"]["acc"], "kappa": pack["score"]["kappa"],
                   "settle_rate": pack["score"]["settle_rate"],
                   "rejected_trials": pack["score"]["rejected_trials"], "refused": refused,
                   "front_rel": rel, "t": time.time() - t0}
            curve.append(row)
            log(f"u={ran} acc={row['acc']:.6f} k={row['kappa']:.6f} settle={row['settle_rate']:.3f} "
                f"rej={row['rejected_trials']} Wrel={rel:.6f} refused={refused} t={row['t']:.0f}")
    return {"updates": ran, "refused": refused, "crashed": crashed or ran < U,
            "median_step_s": None if not slow else float(np.median(slow)),
            "train_wall_s": time.time() - t0, "curve": curve, "W0": W0}


def csp_energy(W, seg, y):
    Wc = broadband_csp(np.asarray(seg), np.asarray(y))
    U = np.asarray(Wc[:4], float).T
    return subspace_energy(W, U), U


def control_view(rec):
    probe = rec.get("pool_probe") or {}
    end = rec.get("nudge_end") or {}
    outlet = rec.get("outlet") or {}
    return {"acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
            "pool_acc": probe.get("acc_val"), "margin_mean": outlet.get("margin_mean"),
            "csp_energy": rec.get("csp_energy"), "backward_product": end.get("backward_product"),
            "backward_path": end.get("backward_path"), "subject": rec.get("subject"),
            "U": rec.get("U"), "seed": rec.get("seed")}


def receipt_path(folder, mode, subject, seed, U):
    return OUT / folder / f"{mode}_U{U}_A{subject:02d}_s{seed}.json"


def weight_path(mode, subject, seed, U):
    return WEIGHTS / f"{mode}_U{U}_A{subject:02d}_s{seed}.npz"


def _eff_checksum(g):
    return np.asarray(g["lr"].brain.efficacy, float).copy()


def run_job(mode, subject, seed, U, folder, log=print):
    path = receipt_path(folder, mode, subject, seed, U)
    if path.is_file():
        log(f"exists {path.name}")
        return _read(path)
    seal = C15.seal_or_stop()
    t0 = time.time()
    data = C15.load_t(subject)
    g = build_mode(mode, subject, seed)
    cert0 = slim_cert(M.certificate(g))
    W0 = M.front_matrix(g)
    energy0, _Ucsp = csp_energy(W0, data["seg_tr"], data["ytr"])
    eff_before = _eff_checksum(g)
    nudge0 = annotate_nudge(measure_graph(g, *_batch(data, subject)))
    if not np.array_equal(eff_before, _eff_checksum(g)):
        raise RuntimeError("init nudge changed a synapse")
    trained = train_loop(g, data, mode, seed, U, log=log)
    W0 = trained.pop("W0")
    W = M.front_matrix(g)
    front = M.front_stats(g, W0)
    energy, _ = csp_energy(W, data["seg_tr"], data["ytr"])
    val = trial_pack(g, data["Xte"], data["yte"], data["ytr"])
    tr = trial_pack(g, data["Xtr"], data["ytr"], data["ytr"])
    outlet = outlet_stats(val)
    probe = None
    probe_error = None
    try:
        if val["pools"] is None or tr["pools"] is None:
            probe_error = "no pool neurons"
        else:
            probe = lda_scores(tr["pools"], data["ytr"], val["pools"], data["yte"])
    except Exception as exc:
        probe_error = str(exc)
        log(f"pool probe failed: {exc}")
    nudge1 = annotate_nudge(measure_graph(g, *_batch(data, subject)))
    wpath = weight_path(mode, subject, seed, U)
    M.save_weights(g, wpath)
    import subprocess
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rec = {"stage": "M19B", "prereg": "reports/M19B_prereg.md", "mode": mode, "graph": GRAPH[mode],
           "step": STEP[mode], "budgets": BUDGETS.get(mode), "subject": subject, "seed": seed, "U": U,
           "split": "val", "folder": folder, "updates": trained["updates"], "refused": trained["refused"],
           "crashed": bool(trained["crashed"]), "median_step_s": trained["median_step_s"],
           "train_wall_s": trained["train_wall_s"], "curve": trained["curve"],
           "test": val["score"], "train_score": tr["score"], "outlet": outlet,
           "pool_probe": probe, "pool_probe_error": probe_error,
           "csp_energy_init": energy0, "csp_energy": energy,
           "front_rel": front["rel_change"], "cos_car": front["cos_car"],
           "cert_init": cert0, "cert_end": slim_cert(M.certificate(g)),
           "init_scale": g["init_scale"], "nudge_init": nudge0, "nudge_end": nudge1,
           "weights": str(wpath.relative_to(ROOT)),
           "e_seal": seal, "commit": git("rev-parse", "HEAD"),
           "prereg_commit": git("log", "-1", "--format=%H", "--", "reports/M19B_prereg.md"),
           "wall_s": time.time() - t0,
           "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["control"] = None
    if mode == "C":
        rec["control"] = control_view(rec)
    else:
        cref = receipt_path(folder, "C", subject, seed, U)
        if cref.is_file():
            rec["control"] = control_view(_read(cref))
            rec["control_receipt"] = str(cref.relative_to(ROOT))
        else:
            rec["control_missing"] = str(cref.relative_to(ROOT))
    C15.write_json(path, rec)
    log(f"DONE {mode} A{subject:02d} acc={rec['test']['acc']:.6f} kappa={rec['test']['kappa']:.6f} "
        f"pool={None if probe is None else probe['acc_val']} crashed={rec['crashed']} -> {path}")
    return rec


def _read(path):
    import json
    return json.loads(Path(path).read_text())


def _mean(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, float)))


def subject_row(rec):
    probe = rec.get("pool_probe") or {}
    end = rec.get("nudge_end") or {}
    outlet = rec.get("outlet") or {}
    return {"mode": rec["mode"], "subject": rec["subject"], "acc": rec["test"]["acc"],
            "kappa": rec["test"]["kappa"], "settle_rate": rec["test"]["settle_rate"],
            "rejected_trials": rec["test"]["rejected_trials"], "refused": rec["refused"],
            "pool_acc": probe.get("acc_val"), "margin_mean": outlet.get("margin_mean"),
            "csp_energy": rec.get("csp_energy"), "csp_energy_init": rec.get("csp_energy_init"),
            "backward_product": end.get("backward_product"), "front_rel": rec.get("front_rel"),
            "median_step_s": rec.get("median_step_s"), "crashed": rec.get("crashed"),
            "delta_front_over_outlet": end.get("delta_front_over_outlet")}


def summarize(records):
    """records: mode -> subject -> receipt. Gate is the preregistered +0.03 on the mean."""
    by = {}
    for rec in records:
        by.setdefault(rec["mode"], {})[int(rec["subject"])] = rec
    if "C" not in by:
        raise RuntimeError("summary needs the same-U C control")
    c_rows = [subject_row(by["C"][s]) for s in sorted(by["C"])]
    c_mean = float(np.mean([r["acc"] for r in c_rows]))
    replication = []
    for row in c_rows:
        published = PUBLISHED_C.get(row["subject"])
        if published is None:
            continue
        diff = abs(row["acc"] - published)
        replication.append({"subject": row["subject"], "acc": row["acc"], "published": published,
                            "abs_diff": diff, "outside_0.02": bool(diff >= 0.02)})
    arms = []
    for mode in CANDIDATES:
        if mode not in by:
            continue
        rows = [subject_row(by[mode][s]) for s in sorted(by[mode])]
        arms.append({"mode": mode, "subjects": rows,
                     "mean_acc": _mean([r["acc"] for r in rows]),
                     "mean_kappa": _mean([r["kappa"] for r in rows]),
                     "mean_pool": _mean([r["pool_acc"] for r in rows]),
                     "mean_margin": _mean([r["margin_mean"] for r in rows]),
                     "mean_csp": _mean([r["csp_energy"] for r in rows]),
                     "mean_csp_init": _mean([r["csp_energy_init"] for r in rows]),
                     "mean_product": _mean([r["backward_product"] for r in rows]),
                     "mean_front_rel": _mean([r["front_rel"] for r in rows]),
                     "step_median_of_medians": _mean([r["median_step_s"] for r in rows]),
                     "max_median_step_s": None if not rows else float(np.max([r["median_step_s"] for r in rows])),
                     "any_crash": any(r["crashed"] for r in rows)})
    c_pool = _mean([r["pool_acc"] for r in c_rows])
    c_margin = _mean([r["margin_mean"] for r in c_rows])
    c_product = _mean([r["backward_product"] for r in c_rows])
    c_csp = _mean([r["csp_energy"] for r in c_rows])
    for arm in arms:
        diff = None if arm["mean_acc"] is None else float(arm["mean_acc"] - c_mean)
        arm["diff_acc"] = diff
        arm["passes_gate"] = bool(diff is not None and diff + 1e-12 >= 0.03 and not arm["any_crash"])
        arm["pool_minus_C"] = None if arm["mean_pool"] is None or c_pool is None else float(arm["mean_pool"] - c_pool)
        margin_ok = (arm["mean_margin"] is not None and c_margin is not None
                     and arm["mean_margin"] > 0 and arm["mean_margin"] > c_margin)
        prod_ok = (arm["mean_product"] is not None and c_product not in (None, 0)
                   and arm["mean_product"] >= 3.0 * c_product)
        csp_ok = (arm["mean_csp"] is not None and arm["mean_csp_init"] is not None
                  and arm["mean_csp"] >= arm["mean_csp_init"] + 0.05)
        arm["joint"] = {"acc": arm["passes_gate"], "margin": bool(margin_ok),
                        "product_x3": bool(prod_ok), "csp_plus_0.05": bool(csp_ok),
                        "holds": bool(arm["passes_gate"] and margin_ok and (prod_ok or csp_ok))}
    promoted = select_promoted(arms)
    return {"control": {"subjects": c_rows, "mean_acc": c_mean, "mean_kappa": _mean([r["kappa"] for r in c_rows]),
                        "mean_pool": c_pool, "mean_margin": c_margin, "mean_product": c_product,
                        "mean_csp": c_csp},
            "replication": replication,
            "reproduced_grid": not any(r["outside_0.02"] for r in replication) if replication else None,
            "arms": arms, "promoted": [a["mode"] for a in promoted]}


def select_promoted(arms, cap=2):
    """At most two arms. Within 0.02 accuracy, the larger backward product wins, then the written order."""
    order = list(CANDIDATES)
    pool = [a for a in arms if a.get("passes_gate")]
    chosen = []
    while pool and len(chosen) < cap:
        best = max(a["mean_acc"] for a in pool)
        tied = [a for a in pool if best - a["mean_acc"] < 0.02]
        def _rank(a):
            prod = a["mean_product"]
            return (float("inf") if prod is None else -float(prod), order.index(a["mode"]))
        tied.sort(key=_rank)
        chosen.append(tied[0])
        pool = [a for a in pool if a["mode"] != tied[0]["mode"]]
    return chosen


def _worker(spec):
    mode, subject, seed, U, folder = spec
    try:
        rec = run_job(mode, int(subject), int(seed), int(U), folder,
                      log=lambda m, mode=mode, subject=subject: print(f"[{mode} A{int(subject):02d}] {m}", flush=True))
        return {"mode": mode, "subject": int(subject), "acc": rec["test"]["acc"], "crashed": rec["crashed"],
                "error": None}
    except Exception:
        return {"mode": mode, "subject": int(subject), "acc": None, "crashed": True, "error": traceback.format_exc()}


def _run_jobs(jobs, slots):
    import multiprocessing as mp
    if not jobs:
        return []
    ctx = mp.get_context("spawn")
    slots = max(1, min(int(slots), len(jobs)))
    with ctx.Pool(slots) as pool:
        return pool.map(_worker, jobs)


def _load_folder(folder, modes, subjects, seed, U):
    recs = []
    missing = []
    for mode in modes:
        for subject in subjects:
            path = receipt_path(folder, mode, subject, seed, U)
            if not path.is_file():
                missing.append(str(path.relative_to(ROOT)))
            else:
                recs.append(_read(path))
    return recs, missing


def screen(slots=3, U=500, seed=0):
    subjects = list(SCREEN_SUBJECTS)
    print("block control", subjects, flush=True)
    control_jobs = [("C", s, seed, U, "screen") for s in subjects]
    control_out = _run_jobs(control_jobs, slots)
    print("control workers", control_out, flush=True)
    recs, missing = _load_folder("screen", ("C",), subjects, seed, U)
    if missing or any(r.get("error") for r in control_out):
        raise RuntimeError(f"control block failed missing={missing} workers={control_out}")
    print("block candidates", flush=True)
    jobs = [(mode, s, seed, U, "screen") for mode in CANDIDATES for s in subjects]
    cand_out = _run_jobs(jobs, slots)
    print("candidate workers", cand_out, flush=True)
    recs, missing = _load_folder("screen", MODES, subjects, seed, U)
    if missing:
        raise RuntimeError(f"screen missing {missing}")
    summary = summarize(recs)
    summary["folder"] = "screen"
    summary["U"] = U
    summary["seed"] = seed
    summary["subjects"] = subjects
    path = OUT / "screen_summary.json"
    C15.write_json(path, summary)
    print("promoted", summary["promoted"], "reproduced", summary["reproduced_grid"], "->", path, flush=True)
    return summary


def confirm(modes, slots=3, U=500, seed=0, folder="confirm"):
    """Nine subjects. Screen receipts for the same seed on subjects 1, 3 and 8 are reused."""
    need = []
    for mode in ["C", *modes]:
        for subject in range(1, 10):
            have = receipt_path(folder, mode, subject, seed, U).is_file()
            if subject in SCREEN_SUBJECTS and receipt_path("screen", mode, subject, seed, U).is_file():
                have = True
            if not have:
                need.append((mode, subject, seed, U, folder))
    print("confirm jobs", len(need), flush=True)
    out = _run_jobs(need, slots)
    print("confirm workers", out, flush=True)
    recs = []
    missing = []
    for mode in ["C", *modes]:
        for subject in range(1, 10):
            path = receipt_path(folder, mode, subject, seed, U)
            if not path.is_file():
                path = receipt_path("screen", mode, subject, seed, U)
            if not path.is_file():
                missing.append(mode + f" A{subject:02d}")
            else:
                recs.append(_read(path))
    if missing:
        raise RuntimeError(f"confirm missing {missing}")
    summary = summarize(recs)
    summary["folder"] = folder
    summary["U"] = U
    summary["seed"] = seed
    summary["subjects"] = list(range(1, 10))
    summary["modes"] = ["C", *modes]
    path = OUT / f"{folder}_summary.json"
    C15.write_json(path, summary)
    print("confirm means", {a["mode"]: a["mean_acc"] for a in summary["arms"]}, "C", summary["control"]["mean_acc"], flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--folder", default="screen")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--slots", type=int, default=3)
    a = ap.parse_args(argv)
    if a.screen:
        screen(slots=a.slots, U=a.U, seed=a.seed)
        return
    if a.confirm:
        modes = a.modes if a.modes else list(CANDIDATES)
        confirm(modes, slots=a.slots, U=a.U, seed=a.seed, folder=a.folder)
        return
    if a.mode is None or a.subject is None:
        ap.error("--mode and --subject are required unless --screen or --confirm is set")
    run_job(a.mode, a.subject, a.seed, a.U, a.folder,
            log=lambda m: print(f"[{a.mode} A{a.subject:02d}] {m}", flush=True))


if __name__ == "__main__":
    main()
