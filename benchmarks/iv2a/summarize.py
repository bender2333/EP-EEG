"""Report independent measured fits, refusing to aggregate incomplete grids."""
import argparse
import itertools
import json
import re
import statistics
from pathlib import Path


MODELS = ("ATCNet", "TCFormer")


def read_receipts(directory, mode, reuse_matched_tcformer=False):
    rows = {}
    modes = (mode, "archived") if reuse_matched_tcformer else (mode,)
    for requested in modes:
        for m in MODELS:
            if requested != mode and m != "TCFormer":
                continue
            for p in directory.glob(f"{requested}-{m}-A??-s?.json"):
                match = re.fullmatch(fr"{requested}-{m}-A([0-9]{{2}})-s([0-9]).json", p.name)
                if match is None:
                    continue
                s, seed = map(int, match.groups())
                d = json.loads(p.read_text())
                assert (d["variant"], d["model"], d["subject"], d["seed"]) == (requested, m, s, seed), p
                assert d["epochs"] == 1000 and not d["preprocessing"]["interaug"], p
                assert d["train_split"] == "T runs 0,1,2,3,4,5" and d["test_split"] == "E runs 0,1,2,3,4,5", p
                if mode == "matched":
                    assert d["preprocessing"]["start"] == 0, p
                k = (m, s, seed)
                if k in rows and requested == mode:
                    raise ValueError(f"Duplicate row: {k}")
                rows.setdefault(k, d)
    return rows


def signflip_p(delta):
    observed = abs(sum(delta))
    return sum(
        abs(sum(a * s for a, s in zip(delta, signs))) >= observed - 1e-12
        for signs in itertools.product((-1, 1), repeat=len(delta))
    ) / (2 ** len(delta))


def summarize(directory, mode, reuse):
    rows = read_receipts(directory, mode, reuse)
    out = {"mode": mode, "models": {}, "completed_subject_seed_jobs": 0}
    required = set(itertools.product(range(1, 10), range(5)))
    subjects = {}
    for name in MODELS:
        done = {(s, seed) for m, s, seed in rows if m == name}
        out["completed_subject_seed_jobs"] += len(done & required)
        m = {"complete": required <= done, "done": len(required & done), "required": len(required),
             "missing_subject_seed": sorted(required - done)}
        out["models"][name] = m
        if not m["complete"]:
            continue
        per_subject = {}
        for s in range(1, 10):
            d = [rows[name, s, seed] for seed in range(5)]
            assert len({r["train_data_sha256"] for r in d}) == len({r["test_data_sha256"] for r in d}) == 1
            per_subject[s] = {metric: statistics.mean(row[metric] for row in d) for metric in ("accuracy", "cohen_kappa")}
        subjects[name] = per_subject
        m.update(per_subject=per_subject,
                 resumed_jobs=sum(bool(rows[name, s, seed].get("resumed_from_intermediate_checkpoint")) for s, seed in required),
                 macro={k: statistics.mean(d[k] for d in per_subject.values()) for k in ("accuracy", "cohen_kappa")})
    if len(subjects) == 2:
        delta = [subjects["TCFormer"][s]["accuracy"] - subjects["ATCNet"][s]["accuracy"] for s in range(1, 10)]
        out["paired_accuracy_TCFormer_minus_ATCNet"] = {
            "mean": statistics.mean(delta), "signflip_two_sided_p": signflip_p(delta)}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--mode", choices=("archived", "matched"), default="archived")
    p.add_argument("--reuse-archived-tcformer", action="store_true",
                   help="For matched mode only; archived TCFormer already uses exactly the matched window.")
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    if a.reuse_archived_tcformer and a.mode != "matched":
        p.error("--reuse-archived-tcformer needs --mode matched")
    summary = summarize(a.directory, a.mode, a.reuse_archived_tcformer)
    print(json.dumps(summary, indent=2))
    if a.require_complete and summary["completed_subject_seed_jobs"] != 90:
        raise SystemExit(2)
