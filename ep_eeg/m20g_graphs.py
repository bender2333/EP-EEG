"""M20G graphs. Chain is arm C. The others change only the free graph above the same window.

Budgets are Lipschitz row masses, max over receivers of sum_j |W[j->i]| L_j.
They are the preregistered constants in reports/M20G_prereg.md. Signs on the new
graphs are positive, so the structural absolute resolvent is the signed one.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model, time_shared_entry, tie_rates

from . import m14 as M

# Preregistered row-mass budgets. Do not retune after seeing T-session scores.
SMALL_FROM_FRONT = 0.45
SMALL_LAT = 0.12
BIG_FROM_SMALL = 0.40
BIG_LAT = 0.10
BIG_LAT_CRITICAL = 0.40
STAR_FROM_FRONT = 0.55
STAR_LAT = 0.20
RHO_CAP = 0.80
BINS = 4

ARCHES = ("chain", "critical_slack", "star", "big_small", "big_critical")


@dataclass
class _Bag:
    pre: list
    post: list
    eff: list
    ff: list
    grp: list
    pl: list
    path: list

    @classmethod
    def empty(cls):
        return cls([], [], [], [], [], [], [])

    def _push(self, pre, post, eff, ff, grp, pl, path):
        pre = np.asarray(pre, np.int64).ravel()
        post = np.asarray(post, np.int64).ravel()
        eff = np.asarray(eff, float).ravel()
        n = pre.size
        self.pre.append(pre)
        self.post.append(post)
        self.eff.append(eff)
        self.ff.append(np.full(n, ff, bool))
        self.grp.append(np.full(n, grp, np.int64) if np.ndim(grp) == 0 else np.asarray(grp, np.int64).ravel())
        self.pl.append(np.full(n, pl, bool))
        self.path.append(np.full(n, path, np.int64))

    def oneway(self, pre, post, eff, grp):
        self._push(pre, post, eff, False, grp, True, 0)

    def recip(self, a_idx, b_idx, w, path):
        pm, qm = np.meshgrid(np.asarray(a_idx, np.int64), np.asarray(b_idx, np.int64), indexing="ij")
        w = np.asarray(w, float).ravel()
        self._push(pm.ravel(), qm.ravel(), w, True, -1, True, path)
        self._push(qm.ravel(), pm.ravel(), w, True, -1, True, path)

    def pairs(self, ids, path):
        ids = np.asarray(ids, np.int64)
        iu, ju = np.triu_indices(len(ids), 1)
        w = np.ones(len(iu))
        self._push(ids[iu], ids[ju], w, True, -1, True, path)
        self._push(ids[ju], ids[iu], w, True, -1, True, path)


def _scale(post, pre, eff, lip, mask, budget):
    mass = np.bincount(post, weights=np.abs(eff) * lip[pre] * mask, minlength=int(max(post.max(), pre.max())) + 1)
    peak = float(mass.max()) if mass.size else 0.0
    if peak <= 0.0:
        raise ValueError("pathway has no mass to scale")
    out = eff.copy()
    out[mask] *= budget / peak
    return out, peak, float(budget / peak)


def _finish(bag, n, ns, odd, even, out, filters, entry, arch, eta, budgets):
    pre = np.concatenate(bag.pre)
    post = np.concatenate(bag.post)
    eff = np.concatenate(bag.eff)
    ff = np.concatenate(bag.ff)
    grp = np.concatenate(bag.grp)
    pl = np.concatenate(bag.pl)
    path = np.concatenate(bag.path)
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, ff, grp, pl, path = eff[order], ff[order], grp[order], pl[order], path[order]
    model = evenodd_neuron_model(odd, even, linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    scales = {}
    for name, budget in budgets.items():
        mask = path == name
        if not np.any(mask):
            raise RuntimeError(f"missing pathway {name}")
        eff, peak, factor = _scale(conn.post, conn.pre, eff, lip, mask, budget)
        scales[name] = {"budget": float(budget), "mass_before": peak, "factor": factor}
    free = np.zeros(n, bool)
    free[ns:] = True
    incoming = np.bincount(conn.post, weights=np.abs(eff) * lip[conn.pre] * ff, minlength=n)
    peak = float(incoming[free].max())
    if peak > RHO_CAP + 1e-9:
        raise RuntimeError(f"{arch} free row mass {peak} exceeds {RHO_CAP}")
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=M.DENSE_LIMIT)
    lc = LearnerConfig(
        beta=M.BETA, eta=eta, eta_bias=eta / 10, centered=True, free_steps=M.BUDGET, nudged_steps=M.BUDGET,
        tolerance=M.TOL, nudge="cross_entropy", temperature=M.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = free.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(
            brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True,
            tie_groups=grp, synapse_rate=tie_rates(grp),
        )
    return {
        "lr": lr, "conn": conn, "model": model, "ff": ff, "pl": pl, "grp": grp, "lip": lip,
        "ns": ns, "n": n, "out": np.asarray(out, int), "entry": entry, "cols": np.array([], int),
        "pools": None, "arm": arch, "front": "car", "p": M.P, "tie": None, "eta": float(eta),
        "path": path, "init_scale": {"pathway": scales, "row_mass": peak, "cap": RHO_CAP},
        "filters": np.asarray(filters, int), "arch": arch,
        "n_params": int(len(np.unique(grp[(grp >= 0) & pl])) + ((grp < 0) & pl).sum() // 2 + int(pn.sum())),
    }


def _car():
    return M.G_FRONT * (np.eye(M.NL) - 1.0 / M.NL)


def build_star(eta=0.3):
    """22 odd filters, driven by the time mean, reciprocal with the 4 outlets."""
    ns = M.P * M.NL
    filters = np.arange(ns, ns + M.NL)
    out = np.arange(ns + M.NL, ns + M.NL + 4)
    n = int(out[-1]) + 1
    W0 = _car()
    bag = _Bag.empty()
    pre, post, grp = [], [], []
    for p in range(M.P):
        for c in range(M.NL):
            src = p * M.NL + c
            for k in range(M.NL):
                pre.append(src)
                post.append(int(filters[k]))
                grp.append(k * M.NL + c)
    eff = (W0.ravel()[np.asarray(grp)] / M.P)
    bag.oneway(pre, post, eff, grp)
    bag.recip(filters, out, np.ones((M.NL, 4)), 5)
    bag.pairs(out, 6)
    odd = np.ones(n)
    even = np.zeros(n)
    return _finish(bag, n, ns, odd, even, out, filters, filters[:, None], "star", eta,
                   {5: STAR_FROM_FRONT, 6: STAR_LAT})


def _big(arch, big_lat, eta):
    """Arm C front (per-time squares) -> 22 x 4 small lakes -> big lake of 8, outlets included."""
    ns = M.P * M.NL
    if M.P % BINS != 0:
        raise RuntimeError("P must divide into equal time bins")
    width = M.P // BINS
    p0, q0, tie, entry = time_shared_entry(M.NL, M.P, M.NL)
    W0 = _car()
    bag = _Bag.empty()
    bag.oneway(p0, q0, W0.ravel()[tie], tie)
    front0 = ns
    n_front = M.NL * M.P
    small0 = front0 + n_front
    n_small = M.NL * BINS
    big0 = small0 + n_small
    n_big = 8
    out = np.arange(big0 + 4, big0 + n_big)  # last 4 of the big lake
    hidden = np.arange(big0, big0 + 4)
    big = np.concatenate([hidden, out])
    n = big0 + n_big
    small = np.arange(small0, small0 + n_small).reshape(M.NL, BINS)
    for c in range(M.NL):
        for b in range(BINS):
            times = np.arange(b * width, (b + 1) * width)
            bag.recip(entry[c, times], small[c, b:b + 1], np.ones(width), 1)
        bag.pairs(small[c], 2)
    bag.recip(small.ravel(), big, np.ones((n_small, n_big)), 3)
    bag.pairs(big, 4)
    odd = np.ones(n)
    even = np.zeros(n)
    odd[front0:front0 + n_front] = M.SQ_ODD
    even[front0:front0 + n_front] = 1.0
    even[small0:small0 + n_small] = 1.0
    even[hidden] = 1.0
    filters = entry.ravel()
    return _finish(
        bag, n, ns, odd, even, out, filters, entry, arch, eta,
        {1: SMALL_FROM_FRONT, 2: SMALL_LAT, 3: BIG_FROM_SMALL, 4: big_lat},
    )


def build_big_small(eta=0.3):
    return _big("big_small", BIG_LAT, eta)


def build_big_critical(eta=0.3):
    return _big("big_critical", BIG_LAT_CRITICAL, eta)


def _row_mass(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    c = g["conn"]
    free = np.zeros(g["n"], bool)
    free[g["ns"]:] = True
    incoming = np.bincount(c.post, weights=np.abs(eff) * g["lip"][c.pre] * g["ff"], minlength=g["n"])
    return incoming, float(incoming[free].max())


def build_chain(subject, seed=0, eta=0.3):
    g = M.build("C", 14500 + 100 * subject + seed, eta=eta)
    g["filters"] = np.asarray(g["entry"]).ravel()
    g["arch"] = "chain"
    return g


def build_critical_slack(subject, seed=0, eta=0.3):
    """Arm C with lateral edges scaled by the largest factor that keeps row mass ≤ 0.8.

    Inter-layer edges stay at the arm C values. The factor is 1 when the cap is
    already met, and the graph is then the chain.
    """
    g = build_chain(subject, seed, eta)
    base = np.asarray(g["lr"].brain.efficacy, float).copy()
    lat = g["path"] == M.PATHS["lat"]
    if not np.any(lat):
        raise RuntimeError("arm C has no lateral edges")

    def peak_at(factor):
        weights = base.copy()
        weights[lat] *= factor
        g["lr"].brain = g["lr"].brain.with_parameters(efficacy=weights, bias=np.zeros(g["n"]))
        return _row_mass(g)[1]

    if peak_at(1.0) > RHO_CAP + 1e-9:
        raise RuntimeError("arm C init already exceeds the 0.8 cap")
    lo, hi = 1.0, 1.0
    for step in range(1, 13):
        hi = float(2 ** step)
        if peak_at(hi) > RHO_CAP:
            break
        lo = hi
    else:
        hi = lo
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if peak_at(mid) <= RHO_CAP:
            lo = mid
        else:
            hi = mid
    g["arch"] = "critical_slack"
    g["init_scale"] = {"lateral_factor": float(lo), "row_mass": peak_at(lo), "cap": RHO_CAP}
    return g


def build(arch, subject, seed=0, eta=0.3):
    if arch == "chain":
        return build_chain(subject, seed, eta)
    if arch == "critical_slack":
        return build_critical_slack(subject, seed, eta)
    if arch == "star":
        return build_star(eta)
    if arch == "big_small":
        return build_big_small(eta)
    if arch == "big_critical":
        return build_big_critical(eta)
    raise KeyError(arch)
