"""Reconstruct the real-data IV-2a unaugmented benchmark, with E isolated from fitting."""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


UPSTREAM = "701a361640708ef1cc07cf22660d47edc6d9bf3c"
EXPECTED_PARAMS = {"TCFormer": 77820, "ATCNet": 113732}
EEG = (
    "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz"
).split()
LABELS = {"feet": 0, "left_hand": 1, "right_hand": 2, "tongue": 3}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(f)


def stream_hash(f):
    digest = hashlib.sha256()
    for data in iter(lambda: f.read(2**20), b""):
        digest.update(data)
    return digest.hexdigest()


def git_sha(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def archived_config(upstream, model, seed):
    import yaml

    paths = (upstream / "results" / model / "2a" / "aug-False").glob(
        f"{model}_bcic2a_seed-{seed}_*/config.yaml"
    )
    hits = [(p, yaml.safe_load(p.read_bytes())) for p in sorted(paths)]
    hits = [(p, cfg) for p, cfg in hits if cfg["dataset_name"] == "bcic2a" and not cfg["preprocessing"]["interaug"]]
    if len(hits) != 1:
        raise ValueError(f"Expected one archived config: {hits}")
    return hits[0]


def load_session(path, preproc, select_runs=range(6)):
    import numpy as np
    from braindecode.datasets import BaseConcatDataset, BaseDataset
    from braindecode.datasets.moabb import _annotations_from_moabb_stim_channel
    from braindecode.preprocessing import Preprocessor, create_windows_from_events, preprocess, scale
    from moabb.datasets import BNCI2014001
    from moabb.datasets.bnci import _convert_mi

    if not path.is_file():
        raise FileNotFoundError(f"Official BCI IV-2a MAT file not found: {path}")
    raws, _ = _convert_mi(str(path), EEG + ["EOG1", "EOG2", "EOG3"], ["eeg"] * 22 + ["eog"] * 3)
    if len(raws) != 6:
        raise ValueError(f"{path.name}: expected six motor imagery runs, got {len(raws)}")
    selected = list(select_runs)
    ds = []
    for idx in selected:
        raw = raws[idx]
        if not len(raw.annotations):
            raw.set_annotations(_annotations_from_moabb_stim_channel(raw, BNCI2014001()))
        ds.append(BaseDataset(raw, {"run": idx, "session": path.stem[-1]}))
    ds = BaseConcatDataset(ds)
    transforms = [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False, verbose="WARNING"),
        Preprocessor(scale, factor=1e6, apply_on_array=True),
        Preprocessor("resample", sfreq=preproc["sfreq"], verbose="WARNING"),
    ]
    if preproc["low_cut"] is not None or preproc["high_cut"] is not None:
        transforms.append(Preprocessor("filter", l_freq=preproc["low_cut"], h_freq=preproc["high_cut"]))
    preprocess(ds, transforms)
    sfreq = preproc["sfreq"]
    windows = create_windows_from_events(
        ds, trial_start_offset_samples=int(preproc["start"] * sfreq),
        trial_stop_offset_samples=int(preproc["stop"] * sfreq), preload=False, mapping=LABELS,
    )
    x = np.concatenate([run.windows.load_data()._data for run in windows.datasets], axis=0)
    y = np.concatenate([run.y for run in windows.datasets], axis=0)
    if x.shape[:2] != (48 * len(selected), 22) or not np.all(np.bincount(y, minlength=4) == 12 * len(selected)):
        raise ValueError(f"Unexpected shape/classes for {path.name}: {x.shape}, {np.bincount(y)}")
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite EEG samples in {path.name}")
    return x, y


def tensors(x, y):
    import torch
    from torch.utils.data import TensorDataset
    return TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))


def loader(x, y, batch_size, train):
    from torch.utils.data import DataLoader
    return DataLoader(tensors(x, y), batch_size=batch_size, shuffle=train, num_workers=0)


def fit_scaler(x):
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(x.transpose(0, 2, 1).reshape(-1, x.shape[1]))


def scale_x(scaler, x):
    n, c, t = x.shape
    return scaler.transform(x.transpose(0, 2, 1).reshape(-1, c)).reshape(n, t, c).transpose(0, 2, 1)


def run(args):
    import mne
    import torch
    from pytorch_lightning import Callback, Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint

    upstream = args.upstream.resolve(strict=True)
    if git_sha(upstream) != UPSTREAM:
        raise ValueError(f"Expected official upstream checkout at {UPSTREAM}")
    sys.path.insert(0, str(upstream))
    from utils.get_model_cls import get_model_cls
    from utils.seed import seed_everything

    torch.set_num_threads(args.threads)
    mne.set_log_level("WARNING")
    archived, config = archived_config(upstream, args.model, args.seed)
    pp = copy.deepcopy(config["preprocessing"])
    if args.mode == "matched":
        pp["start"] = 0.0
    if pp["interaug"] is not False or pp["z_scale"] is not True:
        raise ValueError("Require archived no-augmentation, train-only standardized setting")
    params = copy.deepcopy(config["model_kwargs"])
    params["n_channels"], params["n_classes"] = 22, 4
    epochs = 3 if args.mode == "smoke" else config["max_epochs"]
    if args.mode == "smoke":
        params["warmup_epochs"] = 1
    label = f"{args.mode}-{args.model}-A{args.subject:02d}-s{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / f"{label}.json"
    if result_path.exists():
        raise FileExistsError(f"Existing evaluation receipt; not reopening evaluation: {result_path}")
    tpath = args.data / f"A{args.subject:02d}T.mat"
    epath = tpath if args.mode == "smoke" else args.data / f"A{args.subject:02d}E.mat"
    train_runs = range(4) if args.mode == "smoke" else range(6)
    test_runs = range(4, 6) if args.mode == "smoke" else range(6)
    seed_everything(args.seed)
    x, y = load_session(tpath, pp, train_runs)
    scaler = fit_scaler(x)
    loader_train = loader(scale_x(scaler, x), y, pp["batch_size"], train=True)
    model = get_model_cls(args.model)(**params, max_epochs=epochs)
    n_parameters = sum(p.numel() for p in model.parameters())
    print(f"{label}: input {x.shape}; epochs {epochs}; params {n_parameters}; T only loaded", flush=True)
    if n_parameters != EXPECTED_PARAMS[args.model]:
        raise RuntimeError(f"Model size differs from the archived benchmark: {n_parameters}")
    class Progress(Callback):
        def on_train_epoch_end(self, trainer, model):
            epoch = trainer.current_epoch + 1
            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                print(f"{label}: epoch {epoch}/{epochs}, this process {time.monotonic()-started:.1f}s", flush=True)

    recovery = args.output / f"{label}.recovery"
    callbacks = [Progress()]
    if args.mode != "smoke":
        callbacks.append(ModelCheckpoint(
            dirpath=recovery, save_last=True, save_top_k=0, every_n_epochs=100,
            save_on_train_epoch_end=True,
        ))
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=epochs, logger=False, enable_checkpointing=(args.mode != "smoke"),
        callbacks=callbacks, enable_model_summary=False,
        limit_val_batches=0, num_sanity_val_steps=0, enable_progress_bar=False,
    )
    started = time.monotonic()
    resume_from = recovery / "last.ckpt"
    resumed = args.resume and resume_from.is_file()
    trainer.fit(model, train_dataloaders=loader_train, ckpt_path=str(resume_from) if resumed else None)
    fit_sec = time.monotonic() - started
    checkpoint = args.output / f"{label}.ckpt"
    trainer.save_checkpoint(checkpoint)
    print(f"{label}: frozen checkpoint, fit duration {fit_sec:.2f}s; opening evaluation session", flush=True)
    test_x, test_y = load_session(epath, pp, test_runs)
    measured = trainer.test(model, dataloaders=loader(scale_x(scaler, test_x), test_y, pp["batch_size"], train=False))[0]
    receipt = {
        "model": args.model, "variant": args.mode, "subject": args.subject, "seed": args.seed,
        "official_upstream_commit": UPSTREAM, "archived_config": str(archived.relative_to(upstream)),
        "config_file_sha256": sha256(archived), "research_commit": git_sha(Path(__file__).resolve().parents[2]),
        "torch": str(torch.__version__), "device": str(trainer.strategy.root_device), "threads": args.threads,
        "preprocessing": pp, "model_kwargs": params, "parameters": n_parameters, "epochs": epochs,
        "resumed_from_intermediate_checkpoint": resumed,
        "train_shape": list(x.shape), "test_shape": list(test_x.shape), "fit_seconds": fit_sec,
        "train_split": "T runs " + ",".join(map(str, train_runs)),
        "test_split": epath.stem[-1] + " runs " + ",".join(map(str, test_runs)),
        "train_data_sha256": sha256(tpath), "test_data_sha256": sha256(epath),
        "accuracy": measured["test_acc"], "cohen_kappa": measured["test_kappa"], "loss": measured["test_loss"],
        "row_normalized_confusion_pct": model.test_confmat.tolist(), "checkpoint_sha256": sha256(checkpoint),
    }
    tmp = result_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(tmp, result_path)
    print(json.dumps({k: receipt[k] for k in ("model", "variant", "subject", "seed", "fit_seconds", "accuracy", "cohen_kappa")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=EXPECTED_PARAMS, required=True)
    p.add_argument("--subject", type=int, choices=range(1, 10), required=True)
    p.add_argument("--seed", type=int, choices=range(5), required=True)
    p.add_argument("--mode", choices=("smoke", "archived", "matched"), default="smoke")
    p.add_argument("--resume", action="store_true", help="Recover an incomplete fit; report that RNG replay is not guaranteed")
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
