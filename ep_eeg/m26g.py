"""M26G: WTA readout on the M25G split-lake graph, then LOSO pretraining.

Pretraining uses the other eight subjects' T sessions only. The target
subject's runs 4–5 are not used to fit, standardize, or update. No E session
is read at import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m25g as G
from . import m35e as E35

U_FT = 1500
DECAY = 1e-4
WTA_BUDGET = 0.30
HIDDEN_BUDGET = 0.10
READ_BUDGET = 0.50
RHO_CAP = 0.80
WTA_PATH = 6
ARM_WTA = "m26g_m25g_seg_wta_readout"
ARM_LOSO = "m26g_loso_pretrain_then_finetune"
ARMS = (ARM_WTA, ARM_LOSO)
OUT = D.ROOT / "receipts" / "M26G"
LINE = 0.7091049382716049
GOAL = 0.715
# M25G arm 2, A01..A09. Frozen in reports/M26G_prereg.md.
M25G = {
    0: [0.75, 0.5520833333333334, 0.8229166666666666, 0.6041666666666666, 0.7083333333333334,
        0.5, 0.8645833333333334, 0.7916666666666666, 0.8229166666666666],
    1: [0.7604166666666666, 0.4895833333333333, 0.8229166666666666, 0.5833333333333334,
        0.7083333333333334, 0.4479166666666667, 0.8854166666666666, 0.8125, 0.8020833333333334],
    2: [0.7916666666666666, 0.5208333333333334, 0.8125, 0.6145833333333334, 0.7083333333333334,
        0.4791666666666667, 0.8958333333333334, 0.8020833333333334, 0.7916666666666666],
}
M21C = {i: list(E35.M21_SEEDS[i]) for i in range(3)}


def paley_read_signs():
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


def apply_wta(g):
    """M22G readout: Hadamard signs at 0.50, hidden budget 0.10, outlet edges at -0.30."""
    pre = np.asarray(g["pre"]).copy()
    post = np.asarray(g["post"]).copy()
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    path = np.asarray(g["path"]).copy()
    lip, n = g["lip"], g["n"]
    local = path == D.PATHS["local_b"]
    eff[local] = np.abs(eff[local])
    eff = _scale_mask(eff, pre, post, local, lip, n, HIDDEN_BUDGET)
    read = path == D.PATHS["read"]
    signs = paley_read_signs()
    big = np.asarray(g["big"], int).ravel()
    out = np.asarray(g["out"], int)
    if len(big) != 12 or len(out) != 4:
        raise RuntimeError("Hadamard width does not match the lakes")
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
    path = np.concatenate([path, np.full(extra_pre.size, WTA_PATH, np.int64)])
    built = G._relearner(
        g["ns"], pre, post, eff, path, g["small"], g["big"], out, g["eta"],
    )
    wta = built["path"] == WTA_PATH
    eff2 = _scale_mask(
        np.asarray(built["lr"].brain.efficacy, float), built["pre"], built["post"], wta,
        built["lip"], built["n"], WTA_BUDGET,
    )
    built["lr"].brain = built["lr"].brain.with_parameters(
        efficacy=eff2, bias=np.asarray(built["lr"].brain.bias, float)
    )
    return built


def build(subject, seed):
    g = G.prepare(int(subject), int(seed), G.ARM_SEG)
    g = apply_wta(g)
    if not g["lr"].config.centered:
        raise RuntimeError("the learner is not centered")
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = C21.F.ALPHA_HALF
    g["arm_m26"] = "wta_seg"
    return g


def free_row_mass(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def others(subject):
    return [s for s in range(1, 10) if s != int(subject)]


def u_pre(n_pre_rows, n_ft_rows):
    if n_ft_rows <= 0:
        raise RuntimeError("fine-tune row count is zero")
    return int(round(U_FT * float(n_pre_rows) / float(n_ft_rows)))


def _pool_features(seg, y):
    """Fit CSP and the causal/phasic maps on this sequence alone."""
    seg = E35.laplacian(np.asarray(seg, np.float64))
    y = np.asarray(y, int)
    filters = E35.fit_extremal(seg, y, C20.BANDS8, reg=E35.GAMMA)
    raw = C20.csp_logpower(seg, filters, C20.BANDS8)
    empty = np.zeros((0, raw.shape[1], raw.shape[2]), np.float64)
    z, _, _ = C21.causal_adapt(raw, empty, E35.LAM)
    ptr, _, _, _ = G._train_standardize(G.phasic_of(z), G.phasic_of(z))
    return np.ascontiguousarray(np.concatenate([z, ptr], axis=-1))


def pretrain_pool(subject):
    blocks, labels = [], []
    used = others(subject)
    if int(subject) in used or len(used) != 8:
        raise RuntimeError("leave-one-subject-out set is wrong")
    for s in used:
        data = D.load_t(s)
        seg = np.concatenate([data["train"]["seg"], data["val"]["seg"]], axis=0)
        y = np.concatenate([np.asarray(data["train"]["y"], int), np.asarray(data["val"]["y"], int)])
        blocks.append(_pool_features(seg, y))
        labels.append(y)
    return np.concatenate(blocks, axis=0), np.concatenate(labels, axis=0), used


def copy_free(src, dst):
    """Copy free-free efficacies and free-neuron biases. Sensory edges stay on dst."""
    smap = {}
    seff = np.asarray(src["lr"].brain.efficacy, float)
    for p, q, w, path in zip(src["pre"], src["post"], seff, src["path"]):
        if int(path) != D.PATHS["sense"]:
            smap[(int(p), int(q))] = float(w)
    eff = np.asarray(dst["lr"].brain.efficacy, float).copy()
    n_free = 0
    for i, (p, q, path) in enumerate(zip(dst["pre"], dst["post"], dst["path"])):
        if int(path) == D.PATHS["sense"]:
            continue
        key = (int(p), int(q))
        if key not in smap:
            raise RuntimeError("fine-tune graph has a free edge the pretrain graph lacks")
        eff[i] = smap[key]
        n_free += 1
    if n_free != len(smap):
        raise RuntimeError("free-edge sets differ")
    bias = np.asarray(dst["lr"].brain.bias, float).copy()
    sb = np.asarray(src["lr"].brain.bias, float)
    bias[dst["ns"]:] = sb[src["ns"]:]
    dst["lr"].brain = dst["lr"].brain.with_parameters(efficacy=eff, bias=bias)
    return dst


def train(g, packed, U, shuffle_seed, log, tag):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(int(shuffle_seed))
    nb = max(1, len(X) // D.BATCH)
    refused = 0
    projections = 0
    refreshes = 0
    refresh_failures = 0
    slow = []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    perm = None
    step_log = 500 if U > U_FT else 100
    for u in range(U):
        if u % nb == 0:
            fresh = C21.F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            drive = E.carry_drive(g, X, sl, E._cache_previous(cache, sl))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            break
        if (u + 1) % step_log == 0 or u + 1 == U:
            log(f"{tag} u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med={float(np.median(slow)):.3f}s t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _score(g, packed):
    sc, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    _, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    means = D.trial_mean(A[:, :, g["out"]], ok)
    tr_means = D.trial_mean(Atr[:, :, g["out"]], oktr)
    sc["class_margin"] = G.class_margin(means, packed["yval"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(tr_means, packed["ytrain"], means, packed["yval"])
    return sc, probes


def _check_init(g):
    cert = E.certificate_now(g)
    sym = E.symmetry_gap(g)
    rho = free_row_mass(g)
    if not cert.get("certified") or sym != 0.0 or rho > RHO_CAP + 1e-8 or g["lr"].config.decay != DECAY:
        raise RuntimeError(f"init failed rho={rho} sym={sym} cert={cert.get('certified')} decay={g['lr'].config.decay}")
    return cert, sym, rho


def _finish_score(sc, tr):
    updates = max(int(tr["updates"]), 1)
    sc["refusal_rate"] = float(tr["refused"]) / updates
    sc.pop("pred", None)
    return sc


def run_wta(subject, seed):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = G.pack(data, G.ARM_SEG)
    g = build(subject, seed)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError("drive width does not match the graph")
    sense = D.condition_sensory(g, xtr)
    cert0, sym0, rho0 = _check_init(g)
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_WTA} A{s:02d} s{seed}] {m}", flush=True)
    tr = train(g, packed, U_FT, 24000 + 100 * int(subject) + int(seed), log, "ft")
    rec = _base_rec(ARM_WTA, subject, seed, g, seal, cert0, sym0, rho0, sense, tr, packed)
    if not tr["crashed"]:
        sc, probes = _score(g, packed)
        rec.update(_scored(g, sc, probes, tr))
        log(f"acc={sc['acc']:.6f} class_margin={sc['class_margin']:.6e}")
    rec["wall_s"] = time.time() - t0
    _write(rec)
    return rec


def run_loso(subject, seed):
    t0 = time.time()
    seal = D.seal_or_stop()
    target = D.load_t(subject)
    packed = G.pack(target, G.ARM_SEG)
    n_ft = int(np.asarray(packed["train"]).reshape(-1, packed["train"].shape[-1]).shape[0])
    pool_x, pool_y, used = pretrain_pool(subject)
    n_pre = int(pool_x.reshape(-1, pool_x.shape[-1]).shape[0])
    steps = u_pre(n_pre, n_ft)
    g = build(subject, seed)
    pre_packed = {"train": pool_x, "ytrain": pool_y}
    xpre, _ = D._flat(pre_packed, "train")
    D.condition_sensory(g, xpre)
    cert0, sym0, rho0 = _check_init(g)
    log = lambda m, s=subject, seed=seed: print(f"[{ARM_LOSO} A{s:02d} s{seed}] {m}", flush=True)
    log(f"pretrain subjects={used} U_pre={steps} rows={n_pre}")
    pre = train(g, pre_packed, steps, 34000 + 100 * int(subject) + int(seed), log, "pre")
    g2 = build(subject, seed)
    copy_free(g, g2)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g2, xtr)
    cert1, sym1, rho1 = _check_init(g2)
    zeroshot = None
    if not pre["crashed"]:
        zs, _, _, _ = E.evaluate_ordered(g2, packed["val"], packed["yval"], packed["ytrain"])
        zeroshot = {"acc": zs["acc"], "kappa": zs["kappa"], "settle_rate": zs["settle_rate"]}
        log(f"zeroshot acc={zs['acc']:.6f}")
    ft = {"crashed": True, "refused": 0, "updates": 0, "certified_end": False}
    if not pre["crashed"]:
        ft = train(g2, packed, U_FT, 24000 + 100 * int(subject) + int(seed), log, "ft")
    rec = _base_rec(ARM_LOSO, subject, seed, g2, seal, cert1, sym1, rho1, sense, ft, packed)
    rec.update({
        "pretrain_subjects": used, "U_pre": steps, "pretrain_rows": n_pre, "finetune_rows": n_ft,
        "pretrain": pre, "zeroshot": zeroshot, "row_mass_pre": rho0, "cert_pre": cert0, "symmetry_pre": sym0,
    })
    if not ft["crashed"]:
        sc, probes = _score(g2, packed)
        rec.update(_scored(g2, sc, probes, ft))
        log(f"acc={sc['acc']:.6f} class_margin={sc['class_margin']:.6e}")
    rec["wall_s"] = time.time() - t0
    _write(rec)
    return rec


def _base_rec(arm, subject, seed, g, seal, cert0, sym0, rho0, sense, tr, packed):
    return {
        "stage": "M26G", "arm": arm, "subject": int(subject), "seed": int(seed), "U": U_FT,
        "ns": int(g["ns"]), "alpha": float(g["alpha"]), "decay": float(g["lr"].config.decay),
        "centered": bool(g["lr"].config.centered),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "e_seal": seal,
        "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr.get("certified_end")),
        "symmetry_end": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
    }


def _scored(g, sc, probes, tr):
    return {
        "test": _finish_score(sc, tr), "probes": probes,
        "row_mass_end": free_row_mass(g),
        "certified_end": bool(E.certificate_now(g).get("certified")),
        "symmetry_end": E.symmetry_gap(g),
    }


def _write(rec):
    from ep_eeg.m13_common import env_info, now, write_receipt
    rec["env"] = env_info()
    rec["finished"] = now()
    path = OUT / f"{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}.json"
    write_receipt(path, rec)


def _path(arm, subject, seed):
    return OUT / f"{arm}_A{subject:02d}_s{seed}.json"


def load_job(arm, subject, seed):
    path = _path(arm, subject, seed)
    if path.exists():
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    if arm == ARM_WTA:
        return run_wta(subject, seed)
    if arm == ARM_LOSO:
        return run_loso(subject, seed)
    raise ValueError(arm)


def sign_test(a, b):
    from scipy.stats import binomtest
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    ties = int(len(d) - wins - losses)
    n = wins + losses
    p = 1.0 if n == 0 else float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
            "wins": wins, "ties": ties, "losses": losses, "p": p}


def wilcoxon_test(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_diff": float(d.mean()), "wins": wins, "ties": int(len(d) - wins - losses),
            "losses": losses, "p": p}


def _valid(rec):
    if rec.get("crashed") or "test" not in rec or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified"):
        return False
    if rec.get("symmetry_end") != 0.0 or rec.get("symmetry_init") != 0.0:
        return False
    if rec.get("decay") != DECAY or not rec.get("centered"):
        return False
    if rec.get("row_mass_init", 1.0) > RHO_CAP + 1e-8:
        return False
    test = rec["test"]
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec["train"].get("refused", 0) / updates > 0.02:
        return False
    if rec["arm"] == ARM_LOSO and int(rec["subject"]) in rec.get("pretrain_subjects", []):
        return False
    return True


def _nine(arm, seed):
    acc, ok = [], True
    for subject in range(1, 10):
        rec = json.loads(_path(arm, subject, seed).read_text())
        if not _valid(rec):
            ok = False
        acc.append(rec["test"]["acc"])
    return acc, ok


def summarize(arm):
    seeds = {}
    mat = []
    all_ok = True
    tables = {"M25G": M25G, "M21C": M21C}
    for seed in (0, 1, 2):
        acc, ok = _nine(arm, seed)
        all_ok = all_ok and ok
        mat.append(acc)
        row = {"acc": acc, "valid": ok}
        for name, vec in tables.items():
            row[f"vs_{name}"] = sign_test(acc, vec[seed])
            row[f"wilcoxon_{name}"] = wilcoxon_test(acc, vec[seed])
        seeds[str(seed)] = row
    means = np.mean(mat, axis=0)
    three = {"per_subject": means.tolist(), "mean": float(means.mean()), "past_0.715": bool(float(means.mean()) >= GOAL)}
    for name, vec in tables.items():
        base = np.mean(list(vec.values()), axis=0)
        three[f"vs_{name}"] = sign_test(means, base)
        three[f"wilcoxon_{name}"] = wilcoxon_test(means, base)
    crown = bool(
        all_ok and three["mean"] > LINE
        and three["vs_M25G"]["mean_diff"] > 0 and three["vs_M25G"]["p"] < 0.05
        and three["vs_M21C"]["mean_diff"] > 0 and three["vs_M21C"]["p"] < 0.05
    )
    return {"arm": arm, "seeds": seeds, "all_valid": all_ok, "three_seed": three, "crown": crown}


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
