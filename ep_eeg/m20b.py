"""M20B: amplify only the tied front-end. Cross-subject pretraining is the fallback.

T session only. IV-2a run 4-5 of every subject stays out of training.
The rules are reports/M20B_prereg.md.
"""
from __future__ import annotations
import os
import time
import traceback

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "M14_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m14 as M
from . import m15_common as C15
from . import m19b as B
from .m15_align import tied_step
from .m18_fix import _phases, pathway_scale

OUT = B.ROOT / "receipts" / "M20B"
WEIGHTS = OUT / "weights"
TARGETS = {"front_3e4": 3e-4, "front_1e3": 1e-3}
SCREEN = (1, 3, 8)
STRONG3 = 0.6527777777777777
NINE = 0.4942129629629629
SCREEN_LINE = STRONG3 - 0.02
NINE_LINE = NINE - 0.02
CROSS_LINE = STRONG3 + 0.03
CROSS_NINE = NINE + 0.03


def front_only_step(g, X, y, target):
    """Scalar amplification of the tied front-end only. Other pathways stay at eta."""
    lr = g["lr"]
    free, nudged, opposite = _phases(lr, M.drive(g, X), y)
    edges, neurons = lr.contrast(free.state, nudged.state, opposite.state)
    delta = tied_step(lr, edges)
    eta = float(lr.config.eta)
    eff = np.abs(np.asarray(lr.brain.efficacy, float))
    mask = (g["path"] == M.PATHS["src"]) & np.asarray(g["pl"], bool)
    rel = float(np.median(np.abs(eta * delta[mask]) / (eff[mask] + 1e-8)))
    scale = pathway_scale(rel, target=target)
    base = np.array(lr.synapse_rate, float)
    rate = base.copy()
    rate[mask] *= scale
    lr.synapse_rate = rate
    try:
        lr.apply(eta * np.asarray(edges, float), float(lr.config.eta_bias) * np.asarray(neurons, float))
    finally:
        lr.synapse_rate = base
    M.project(g)
    return {"src_rel": rel, "src_scale": scale}


def admitted(pred, margin):
    classes = len(set(int(p) for p in pred))
    ok = classes >= 3 and margin is not None and margin > 0
    return ok, classes


def _loop(g, X, y, data_eval, seed, U, step, rng_seed, log):
    from cadence.learning import LearningPhaseError
    rng = np.random.default_rng(rng_seed)
    batch = 64
    nb = max(1, len(X) // batch)
    refused = 0
    slow = []
    scales = []
    curve = []
    W0 = M.front_matrix(g)
    B._warmup(g, X)
    t0 = time.time()
    crashed = False
    ran = 0
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * batch:(u % nb + 1) * batch]
        ts = time.time()
        try:
            info = step(g, X[sl], y[sl])
            if info:
                scales.append(info["src_scale"])
        except LearningPhaseError:
            refused += 1
            M.project(g)
        slow.append(time.time() - ts)
        ran = u + 1
        if ran == 20 and (float(np.median(slow)) > 15.0 or refused > 10):
            crashed = True
            log(f"crash-stop u=20 refused={refused}")
            break
        if ran % 250 == 0 or ran == U:
            pack = B.trial_pack(g, data_eval["Xte"], data_eval["yte"], data_eval["ytr"])
            rel = M.front_stats(g, W0)["rel_change"]
            curve.append({"u": ran, "acc": pack["score"]["acc"], "kappa": pack["score"]["kappa"],
                          "front_rel": rel, "refused": refused})
            log(f"u={ran} acc={pack['score']['acc']:.6f} k={pack['score']['kappa']:.6f} Wrel={rel:.6f} refused={refused}")
    return {"updates": ran, "refused": refused, "crashed": crashed or ran < U,
            "median_step_s": None if not slow else float(np.median(slow)),
            "train_wall_s": time.time() - t0, "curve": curve,
            "src_scale_median": None if not scales else float(np.median(scales)), "W0": W0}


def _finish(g, data, trained, protocol, mode, subject, seed, U, folder, t0, log):
    W0 = trained.pop("W0")
    W = M.front_matrix(g)
    front = M.front_stats(g, W0)
    energy0 = trained.pop("energy0")
    energy, _ = B.csp_energy(W, data["seg_tr"], data["ytr"])
    val = B.trial_pack(g, data["Xte"], data["yte"], data["ytr"])
    tr = B.trial_pack(g, data["Xtr"], data["ytr"], data["ytr"])
    outlet = B.outlet_stats(val)
    ok, n_cls = admitted(outlet["pred"], outlet["margin_mean"])
    probe = None
    probe_error = None
    try:
        probe = B.lda_scores(tr["pools"], data["ytr"], val["pools"], data["yte"])
    except Exception as exc:
        probe_error = str(exc)
        log(f"pool probe failed: {exc}")
    wpath = WEIGHTS / f"{mode}_U{U}_A{subject:02d}_s{seed}.npz"
    M.save_weights(g, wpath)
    import subprocess
    git = lambda *a: subprocess.run(["git", *a], cwd=B.ROOT, capture_output=True, text=True).stdout.strip()
    rec = {"stage": "M20B", "prereg": "reports/M20B_prereg.md", "protocol": protocol, "mode": mode,
           "subject": subject, "seed": seed, "U": U, "split": "val", "folder": folder,
           "graph": "C_skip", "budgets": B.BUDGETS["strong_skip"], "target_rel": TARGETS.get(mode),
           "updates": trained["updates"], "refused": trained["refused"], "crashed": bool(trained["crashed"]),
           "median_step_s": trained["median_step_s"], "train_wall_s": trained["train_wall_s"],
           "src_scale_median": trained["src_scale_median"], "curve": trained["curve"],
           "test": val["score"], "train_score": tr["score"], "outlet": outlet,
           "n_pred_classes": n_cls, "admitted": bool(ok),
           "pool_probe": probe, "pool_probe_error": probe_error,
           "csp_energy_init": energy0, "csp_energy": energy,
           "front_rel": front["rel_change"], "cos_car": front["cos_car"],
           "cert_end": B.slim_cert(M.certificate(g)),
           "weights": str(wpath.relative_to(B.ROOT)),
           "strong_skip_screen_mean": STRONG3, "strong_skip_nine_mean": NINE,
           "e_seal": C15.seal_or_stop(), "commit": git("rev-parse", "HEAD"),
           "prereg_commit": git("log", "-1", "--format=%H", "--", "reports/M20B_prereg.md"),
           "wall_s": time.time() - t0,
           "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = OUT / folder / f"{mode}_U{U}_A{subject:02d}_s{seed}.json"
    C15.write_json(path, rec)
    log(f"DONE {mode} A{subject:02d} acc={rec['test']['acc']:.6f} classes={n_cls} "
        f"margin={outlet['margin_mean']} csp={energy} admitted={ok} -> {path}")
    return rec


def run_front(mode, subject, seed, U, folder, log=print):
    path = OUT / folder / f"{mode}_U{U}_A{subject:02d}_s{seed}.json"
    if path.is_file():
        log(f"exists {path.name}")
        return B._read(path)
    C15.seal_or_stop()
    t0 = time.time()
    data = C15.load_t(subject)
    g = B.build_mode("strong_skip", subject, seed)
    W0 = M.front_matrix(g)
    energy0, _ = B.csp_energy(W0, data["seg_tr"], data["ytr"])
    target = TARGETS[mode]
    X, y = B._xy(data)
    trained = _loop(g, X, y, data, seed, U, lambda gg, xx, yy: front_only_step(gg, xx, yy, target),
                    14000 + seed, log)
    trained["energy0"] = energy0
    return _finish(g, data, trained, "within_subject", mode, subject, seed, U, folder, t0, log)


def run_cross(subject, seed, U, folder, log=print):
    mode = "cross_pretrain"
    path = OUT / folder / f"{mode}_U{U}_A{subject:02d}_s{seed}.json"
    if path.is_file():
        log(f"exists {path.name}")
        return B._read(path)
    C15.seal_or_stop()
    t0 = time.time()
    target = C15.load_t(subject)
    parts_x, parts_y = [], []
    for other in range(1, 10):
        if other == subject:
            continue
        d = C15.load_t(other)
        # Run 4-5 of the other subject are loaded by the T splitter and then dropped.
        X = np.asarray(d["Xtr"])
        parts_x.append(X.reshape(-1, X.shape[-1]))
        parts_y.append(np.repeat(np.asarray(d["ytr"]), X.shape[1]))
        del d
    g = B.build_mode("strong_skip", subject, seed)
    W0 = M.front_matrix(g)
    energy0, _ = B.csp_energy(W0, target["seg_tr"], target["ytr"])
    pooled_x = np.concatenate(parts_x)
    pooled_y = np.concatenate(parts_y)

    def plain(gg, xx, yy):
        M.ep_step(gg, xx, yy)
        M.project(gg)
        return None

    log(f"pretrain windows {len(pooled_x)} from the other eight T trains")
    pre = _loop(g, pooled_x, pooled_y, target, seed, U, plain, 24000 + seed, log)
    X, y = B._xy(target)
    fine = _loop(g, X, y, target, seed, U, plain, 14000 + seed, log)
    trained = {"updates": pre["updates"] + fine["updates"], "refused": pre["refused"] + fine["refused"],
               "crashed": pre["crashed"] or fine["crashed"],
               "median_step_s": fine["median_step_s"], "train_wall_s": pre["train_wall_s"] + fine["train_wall_s"],
               "curve": [{"phase": "pretrain", **r} for r in pre["curve"]] + [{"phase": "finetune", **r} for r in fine["curve"]],
               "src_scale_median": 1.0, "W0": pre["W0"], "energy0": energy0}
    rec = _finish(g, target, trained, "cross_subject_Ttrain", mode, subject, seed, U, folder, t0, log)
    rec["pretrain_subjects"] = [s for s in range(1, 10) if s != subject]
    rec["pretrain_updates"] = pre["updates"]
    rec["finetune_updates"] = fine["updates"]
    C15.write_json(path, rec)
    return rec


def _worker(spec):
    kind, mode, subject, seed, U, folder = spec
    log = lambda m, mode=mode, subject=subject: print(f"[{mode} A{int(subject):02d}] {m}", flush=True)
    try:
        if kind == "front":
            rec = run_front(mode, int(subject), int(seed), int(U), folder, log=log)
        else:
            rec = run_cross(int(subject), int(seed), int(U), folder, log=log)
        return {"mode": rec["mode"], "subject": rec["subject"], "acc": rec["test"]["acc"],
                "admitted": rec["admitted"], "csp": rec["csp_energy"], "csp0": rec["csp_energy_init"],
                "error": None}
    except Exception:
        return {"mode": mode, "subject": int(subject), "error": traceback.format_exc(), "acc": None}


def _run(jobs):
    import multiprocessing as mp
    if not jobs:
        return []
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        return pool.map(_worker, jobs)


def _rows(folder, mode, subjects, seed, U):
    out = []
    for s in subjects:
        p = OUT / folder / f"{mode}_U{U}_A{s:02d}_s{seed}.json"
        if p.is_file():
            out.append(B._read(p))
    return out


def screen_decision(records):
    """Promote at most one front target. CSP gain breaks a close accuracy tie."""
    ready = []
    for recs in records:
        if not recs or any(not r["admitted"] for r in recs):
            continue
        acc = float(np.mean([r["test"]["acc"] for r in recs]))
        csp = float(np.mean([r["csp_energy"] for r in recs]))
        csp0 = float(np.mean([r["csp_energy_init"] for r in recs]))
        passed = acc + 1e-12 >= SCREEN_LINE and csp + 1e-12 >= csp0 + 0.05
        ready.append({"mode": recs[0]["mode"], "mean_acc": acc, "mean_csp": csp, "mean_csp_init": csp0,
                      "csp_gain": csp - csp0, "passes": passed})
    winners = [r for r in ready if r["passes"]]
    winners.sort(key=lambda r: (-r["csp_gain"], -r["mean_acc"]))
    if len(winners) >= 2 and abs(winners[0]["csp_gain"] - winners[1]["csp_gain"]) < 0.01:
        winners.sort(key=lambda r: -r["mean_acc"])
    return ready, winners[:1]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(TARGETS) + ["cross_pretrain"])
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--folder", default="screen")
    ap.add_argument("--a01", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--cross", action="store_true")
    a = ap.parse_args(argv)
    if a.a01:
        jobs = [("front", mode, 1, 0, a.U, "a01") for mode in TARGETS]
        print(_run(jobs), flush=True)
        return
    if a.screen:
        modes = []
        for mode in TARGETS:
            src = OUT / "a01" / f"{mode}_U{a.U}_A01_s0.json"
            if not src.is_file():
                raise SystemExit(f"missing A01 receipt {src}")
            rec = B._read(src)
            print(mode, "admitted", rec["admitted"], "classes", rec["n_pred_classes"],
                  "margin", rec["outlet"]["margin_mean"], "acc", rec["test"]["acc"], flush=True)
            if rec["admitted"] and not rec["crashed"]:
                modes.append(mode)
                dest = OUT / "screen" / src.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.is_file():
                    dest.write_text(src.read_text())
        jobs = [("front", mode, s, 0, a.U, "screen") for mode in modes for s in (3, 8)]
        print("screen jobs", [(m, s) for _, m, s, *_ in jobs], flush=True)
        print(_run(jobs), flush=True)
        return
    if a.confirm:
        if a.mode is None:
            ap.error("--mode is required")
        subjects = [s for s in range(1, 10) if s not in SCREEN]
        jobs = [("front", a.mode, s, a.seed, a.U, a.folder) for s in subjects]
        print(_run(jobs), flush=True)
        return
    if a.cross:
        subjects = list(SCREEN) if a.subject is None else [a.subject]
        jobs = [("cross", "cross_pretrain", s, a.seed, a.U, a.folder) for s in subjects]
        print(_run(jobs), flush=True)
        return
    if a.mode is None or a.subject is None:
        ap.error("choose --a01, --screen, --confirm, --cross, or --mode and --subject")
    kind = "cross" if a.mode == "cross_pretrain" else "front"
    print(_worker((kind, a.mode, a.subject, a.seed, a.U, a.folder)), flush=True)


if __name__ == "__main__":
    main()
